"""Wikitext helpers: pull sections out of raw wikitext and reduce them to fan-written prose.

Licensing rules (decision_steps.md §7.1) enforced here:
  - images and files are dropped ([[File:..]], [[Image:..]], galleries);
  - templates are dropped (this includes quote templates and the {{Ref}} citations,
    which are parsed for their episode numbers *before* being removed);
  - verbatim dialogue is dropped: any sentence containing a quoted span of
    `min_quote_words` or more words is removed, since the show's lines can't be relicensed.
"""

from __future__ import annotations

import re

_HEADING = re.compile(r"^(=+)\s*(.*?)\s*\1\s*$", re.MULTILINE)
_REF_TEMPLATE = re.compile(r"\{\{\s*Ref\s*\|([^{}]*)\}\}", re.IGNORECASE)
_INNER_TEMPLATE = re.compile(r"\{\{[^{}]*\}\}")
_TABLE = re.compile(r"\{\|.*?\|\}", re.DOTALL)
_REF_TAG = re.compile(r"<ref[^>/]*/>|<ref[^>]*>.*?</ref>", re.DOTALL | re.IGNORECASE)
_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_GALLERY = re.compile(r"<gallery[^>]*>.*?</gallery>", re.DOTALL | re.IGNORECASE)
_HTML_TAG = re.compile(r"</?[a-zA-Z][^>]*>")
_FILE_LINK = re.compile(r"\[\[(?:File|Image):", re.IGNORECASE)
_LINK = re.compile(r"\[\[([^\[\]|]*)(?:\|([^\[\]]*))?\]\]")
_EXT_LINK = re.compile(r"\[https?://[^\s\]]+(?:\s+([^\]]*))?\]")
_QUOTED = re.compile(r"[\"“]([^\"”]+)[\"”]")
_SENTENCE_SPLIT = re.compile(r"(?:(?<=[.!?])|(?<=[.!?][\"”]))\s+(?=[A-Z\"“\[])")


def extract_section(wikitext: str, name: str) -> str | None:
    """Body of the first `== name ==` section (any level), up to the next heading of the same or higher level."""
    headings = list(_HEADING.finditer(wikitext))
    for i, h in enumerate(headings):
        if h.group(2).strip().lower() != name.lower():
            continue
        level = len(h.group(1))
        end = len(wikitext)
        for nxt in headings[i + 1 :]:
            if len(nxt.group(1)) <= level:
                end = nxt.start()
                break
        return wikitext[h.end() : end].strip("\n")
    return None


def infobox_field(wikitext: str, field: str) -> str | None:
    """Value of `|field= value` on a single line (empty string if present but blank)."""
    m = re.search(rf"^\|\s*{re.escape(field)}\s*=[ \t]*(.*)$", wikitext, re.MULTILINE)
    return m.group(1).strip() if m else None


def parse_refs(text: str) -> list[dict[str, str]]:
    """Parse `{{Ref|ch=45|p=1-2|ep=33}}` citations into dicts of their named params."""
    refs = []
    for m in _REF_TEMPLATE.finditer(text):
        params = {}
        for part in m.group(1).split("|"):
            if "=" in part:
                k, v = part.split("=", 1)
                params[k.strip().lower()] = v.strip()
        refs.append(params)
    return refs


def ref_episodes(text: str) -> list[int]:
    """All episode numbers cited by {{Ref|..|ep=..}} in `text` (handles 'ep=33, 34' and 'ep=33-34')."""
    eps: list[int] = []
    for ref in parse_refs(text):
        eps.extend(int(n) for n in re.findall(r"\d+", ref.get("ep", "")))
    return eps


def _drop_templates(text: str) -> str:
    # Remove innermost templates repeatedly so nested ones ({{A|{{B}}}}) disappear fully.
    prev = None
    while prev != text:
        prev = text
        text = _INNER_TEMPLATE.sub("", text)
    return text


def _drop_file_links(text: str) -> str:
    # [[File:x.png|thumb|caption with [[links]]]] can nest, so match brackets by hand.
    out, i = [], 0
    while True:
        m = _FILE_LINK.search(text, i)
        if not m:
            out.append(text[i:])
            return "".join(out)
        out.append(text[i : m.start()])
        depth, j = 0, m.start()
        while j < len(text):
            if text.startswith("[[", j):
                depth += 1
                j += 2
            elif text.startswith("]]", j):
                depth -= 1
                j += 2
                if depth == 0:
                    break
            else:
                j += 1
        i = j


def strip_dialogue(text: str, min_quote_words: int = 4) -> str:
    """Remove sentences that quote `min_quote_words`+ words verbatim (likely show dialogue)."""
    kept = []
    for sentence in _SENTENCE_SPLIT.split(text):
        if any(len(q.split()) >= min_quote_words for q in _QUOTED.findall(sentence)):
            continue
        kept.append(sentence)
    return " ".join(kept).strip()


def to_plain_text(wikitext: str, min_quote_words: int = 4) -> str:
    """Convert a wikitext fragment to plain prose following the licensing rules above."""
    text = _COMMENT.sub("", wikitext)
    text = _GALLERY.sub("", text)
    text = _REF_TAG.sub("", text)
    text = _TABLE.sub("", text)
    text = _drop_templates(text)
    text = _drop_file_links(text)
    text = _LINK.sub(lambda m: m.group(2) if m.group(2) is not None else m.group(1), text)
    text = _EXT_LINK.sub(lambda m: m.group(1) or "", text)
    text = text.replace("'''", "").replace("''", "")
    text = _HTML_TAG.sub(" ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\s+([.,;:!?])", r"\1", text)
    return strip_dialogue(text.strip(), min_quote_words)


def split_paragraphs(section: str) -> list[str]:
    """Raw prose paragraphs of a section (blank-line separated; lists, tables, headings skipped)."""
    paragraphs = []
    for block in re.split(r"\n\s*\n", section):
        block = _drop_file_links(block).strip()  # an image line can precede prose in one block
        if not block or block[0] in "*#:;=|!{":
            continue
        paragraphs.append(block)
    return paragraphs
