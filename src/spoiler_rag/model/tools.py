"""The update_progress tool (decision_steps §8), in the JSON-schema format that Hugging Face chat
templates accept via `tokenizer.apply_chat_template(..., tools=[UPDATE_PROGRESS_TOOL])`.

Training examples and the server must use this exact object (template consistency, §8).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

TOOL_NAME = "update_progress"

UPDATE_PROGRESS_TOOL = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Record that the user has finished an anime episode or manga chapter. Call this only "
            "right after the user confirms they finished the exact episode or chapter you asked about."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "episode": {"type": ["integer", "null"], "description": "Anime episode the user finished, or null."},
                "chapter": {"type": ["integer", "null"], "description": "Manga chapter the user finished, or null."},
                "finished": {"type": "boolean", "description": "True only if the user said they finished it."},
            },
            "required": ["finished"],
        },
    },
}

TOOLS = [UPDATE_PROGRESS_TOOL]


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict = field(default_factory=dict)

    def to_message(self) -> dict:
        """Assistant message carrying this call, in the HF chat-template format."""
        return {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"type": "function", "function": {"name": self.name, "arguments": self.arguments}}],
        }


def tool_result_message(payload: dict) -> dict:
    return {"role": "tool", "name": TOOL_NAME, "content": json.dumps(payload)}
