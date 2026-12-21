"""Minimal, polite MediaWiki API client (no HTML scraping, decision_steps.md §7.1).

- Batches up to 50 titles per request (the API maximum for revision content).
- Waits `min_interval` seconds between requests and sends `maxlag` so the wiki can shed load.
- Retries 429/5xx and maxlag errors with exponential backoff.
- Records the revision id of every page, for the dataset's reproducibility (§7.2).
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from typing import Callable

Transport = Callable[[str], dict]

DEFAULT_USER_AGENT = "spoiler-safe-rag/0.1 (educational course project; MediaWiki API client)"


@dataclass(frozen=True)
class WikiPage:
    title: str
    pageid: int
    revid: int
    wikitext: str
    url: str

    @property
    def source_page(self) -> str:
        """Permanent link to the exact revision used (URL + revision id)."""
        return f"{self.url}?oldid={self.revid}"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "WikiPage":
        return cls(**{k: d[k] for k in ("title", "pageid", "revid", "wikitext", "url")})


class MediaWikiClient:
    def __init__(
        self,
        api_url: str,
        user_agent: str = DEFAULT_USER_AGENT,
        min_interval: float = 1.0,
        max_retries: int = 4,
        transport: Transport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.api_url = api_url
        self.wiki_base = api_url.rsplit("/api.php", 1)[0] + "/wiki/"
        self.user_agent = user_agent
        self.min_interval = min_interval
        self.max_retries = max_retries
        self._transport = transport or self._http_get
        self._sleep = sleep
        self._last_request = 0.0

    def _http_get(self, url: str) -> dict:
        req = urllib.request.Request(url, headers={"User-Agent": self.user_agent})
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.load(resp)

    def _get(self, params: dict) -> dict:
        params = {"format": "json", "formatversion": "2", "maxlag": "5", **params}
        url = self.api_url + "?" + urllib.parse.urlencode(params)
        for attempt in range(self.max_retries + 1):
            wait = self.min_interval - (time.monotonic() - self._last_request)
            if wait > 0:
                self._sleep(wait)
            self._last_request = time.monotonic()
            try:
                data = self._transport(url)
            except urllib.error.HTTPError as e:
                if e.code not in (429, 500, 502, 503, 504) or attempt == self.max_retries:
                    raise
                self._sleep(2**attempt * self.min_interval)
                continue
            if data.get("error", {}).get("code") == "maxlag" and attempt < self.max_retries:
                self._sleep(2**attempt * self.min_interval)
                continue
            if "error" in data:
                raise RuntimeError(f"MediaWiki API error: {data['error']}")
            return data
        raise RuntimeError("unreachable")

    def page_url(self, title: str) -> str:
        return self.wiki_base + urllib.parse.quote(title.replace(" ", "_"))

    def license_info(self) -> dict:
        """The wiki's declared content license (verify CC BY-SA before collecting)."""
        data = self._get({"action": "query", "meta": "siteinfo", "siprop": "rightsinfo|general"})
        q = data["query"]
        return {"sitename": q["general"]["sitename"], **q["rightsinfo"]}

    def fetch_pages(self, titles: list[str], batch_size: int = 50) -> dict[str, WikiPage]:
        """Fetch the current revision of each title. Missing pages are omitted."""
        pages: dict[str, WikiPage] = {}
        for i in range(0, len(titles), batch_size):
            batch = titles[i : i + batch_size]
            data = self._get({
                "action": "query",
                "prop": "revisions",
                "rvprop": "content|ids",
                "rvslots": "main",
                "titles": "|".join(batch),
            })
            for p in data["query"].get("pages", []):
                if p.get("missing") or "revisions" not in p:
                    continue
                rev = p["revisions"][0]
                pages[p["title"]] = WikiPage(
                    title=p["title"],
                    pageid=p["pageid"],
                    revid=rev["revid"],
                    wikitext=rev["slots"]["main"]["content"],
                    url=self.page_url(p["title"]),
                )
        return pages
