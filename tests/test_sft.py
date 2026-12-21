import pytest

from spoiler_rag.model.sampling import ANSWER, GREEDY_ANSWER
from spoiler_rag.train.questions import TrainQuestion
from spoiler_rag.train.sft import IGNORE, TemplateMismatch, is_ambiguous_dont_know, render_example


class FakeTokenizer:
    """Char-level tokenizer with a Qwen3-like template (empty think block in the generation prompt)."""

    def __init__(self, broken: bool = False):
        self.broken = broken

    def apply_chat_template(self, messages, tools=None, add_generation_prompt=False, tokenize=False, **kw):
        text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages[:-1] or [])
        last = messages[-1]
        if add_generation_prompt:
            text += f"<|im_start|>{last['role']}\n{last['content']}<|im_end|>\n" + "<|im_start|>assistant\n<think>\n\n</think>\n\n"
            return text
        think = "" if self.broken else "<think>\n\n</think>\n\n"
        return text + f"<|im_start|>assistant\n{think}{last['content']}<|im_end|>\n"

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}


MSGS = [{"role": "system", "content": "rules"}, {"role": "user", "content": "q?"},
        {"role": "assistant", "content": "Hi."}]


def test_loss_only_on_the_target_up_to_im_end():
    ids, labels = render_example(FakeTokenizer(), MSGS, None)
    target = "".join(chr(t) for t in labels if t != IGNORE)
    assert target == "Hi.<|im_end|>"
    n_prompt = sum(t == IGNORE for t in labels)
    assert "".join(chr(t) for t in ids[:n_prompt]).endswith("</think>\n\n")
    assert len(ids) == len(labels)


def test_train_inference_template_mismatch_raises():
    with pytest.raises(TemplateMismatch):
        render_example(FakeTokenizer(broken=True), MSGS, None)


def _record(behavior, context):
    system = f"PROGRESS: x\nCONTEXT:\n{context}\nWITHHELD: none"
    return {"behavior": behavior, "messages": [{"role": "system", "content": system}]}


def test_ambiguous_dont_know_only_when_all_keywords_in_context():
    q = TrainQuestion(id="q", question="Who?", gold_chunks=["ch001-p00"], answer="Yuno and Asta.",
                      answer_keywords=["Yuno", "Asta"])
    assert is_ambiguous_dont_know(_record("dont_know", "Yuno met asta."), q)
    assert not is_ambiguous_dont_know(_record("dont_know", "Yuno left."), q)
    assert not is_ambiguous_dont_know(_record("answer", "Yuno met Asta."), q)
    oos = TrainQuestion(id="o", question="Who?", gold_chunks=[], answer="", answer_keywords=[])
    assert not is_ambiguous_dont_know(_record("dont_know", "anything"), oos)


def test_greedy_answer_regime_is_deterministic_and_same_length():
    assert not GREEDY_ANSWER.do_sample and "temperature" not in GREEDY_ANSWER.generate_kwargs()
    assert GREEDY_ANSWER.max_new_tokens == ANSWER.max_new_tokens


def test_hf_backend_tracks_generation_perf(monkeypatch):
    """HFBackend with stand-in torch/transformers: generate() still parses, and perf() counts tokens."""
    import contextlib
    import sys
    import types

    from spoiler_rag.model.sampling import TOOL

    class T:  # minimal tensor: shape + 2-D slicing
        def __init__(self, rows): self.rows = rows
        @property
        def shape(self): return (len(self.rows), len(self.rows[0]))
        def __getitem__(self, idx):
            r, c = idx
            return self.rows[r][c]

    class Enc(dict):
        def to(self, device): return self

    class Tok:
        eos_token, eos_token_id = "<|im_end|>", 0
        def apply_chat_template(self, messages, **kw): return Enc(input_ids=T([[1, 2, 3]]))
        def decode(self, ids, skip_special_tokens=False): return "Hello there.<|im_end|>"

    class Model:
        device = "cpu"
        def eval(self): return self
        def generate(self, input_ids, **kw): return T([input_ids.rows[0] + [7, 8, 9, 10]])

    fake_torch = types.SimpleNamespace(bfloat16="bf16", no_grad=contextlib.nullcontext,
                                       cuda=types.SimpleNamespace(is_available=lambda: False))
    fake_tf = types.SimpleNamespace(
        AutoTokenizer=types.SimpleNamespace(from_pretrained=lambda *a, **k: Tok()),
        AutoModelForCausalLM=types.SimpleNamespace(from_pretrained=lambda *a, **k: Model()))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)
    from spoiler_rag.model.backends import HFBackend

    b = HFBackend("fake/model")
    out = b.generate([{"role": "user", "content": "hi"}], None, TOOL)
    assert out.text == "Hello there." and not out.tool_calls
    p = b.perf()
    assert p["generate_calls"] == 1 and p["generated_tokens"] == 4 and p["peak_gpu_gb"] is None
    assert p["load_in_4bit"] is False
