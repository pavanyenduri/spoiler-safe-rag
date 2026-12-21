"""Which wiki pages are held out of training (D32), read from annotations/splits.json.

A chunk id is "<page>-p<n>", with page "ch<chapter>" or "ep<episode>" (data/corpus.py).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

_PAGE = re.compile(r"^(ch|ep)(\d+)-p\d+$")


def page_of(chunk_id: str) -> tuple[str, int]:
    m = _PAGE.match(chunk_id)
    if not m:
        raise ValueError(f"not a chunk id: {chunk_id!r}")
    return m.group(1), int(m.group(2))


@dataclass(frozen=True)
class Holdout:
    pages: dict[tuple[str, int], str]  # (kind, number) -> split name

    @classmethod
    def load(cls, path: str | Path = "annotations/splits.json") -> "Holdout":
        raw = json.loads(Path(path).read_text())
        pages = {}
        for split in ("validation", "test"):
            for kind, key in (("ch", "chapters"), ("ep", "episodes")):
                for n in raw[split][key]:
                    if (kind, n) in pages:
                        raise ValueError(f"{kind}{n} is in both {pages[(kind, n)]} and {split}")
                    pages[(kind, n)] = split
        return cls(pages)

    def split_of(self, chunk_id: str) -> str | None:
        """'validation' / 'test' if the chunk's page is held out, else None (usable for training)."""
        return self.pages.get(page_of(chunk_id))

    def is_held_out(self, chunk_id: str) -> bool:
        return self.split_of(chunk_id) is not None
