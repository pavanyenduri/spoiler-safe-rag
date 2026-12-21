"""Collect chapter and episode pages from the wiki via the MediaWiki API (Step 2).

Writes (all gitignored except the episode map):
  data/raw/chapters/<NNN>.json, data/raw/episodes/<NNN>.json   one WikiPage each
  data/raw/snapshot.json                                        date, license, revision ids
  annotations/episode_map.csv                                   committed (D24)

Usage:
  python scripts/collect_wiki.py --chapters 1-149 --episodes 1-96
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

from spoiler_rag.data.episode_map import EpisodeRow, parse_chapter_field, write_csv
from spoiler_rag.data.wiki_client import MediaWikiClient
from spoiler_rag.data.wikitext import infobox_field

API_URL = "https://blackclover.fandom.com/api.php"


def parse_range(spec: str) -> list[int]:
    lo, hi = spec.split("-")
    return list(range(int(lo), int(hi) + 1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chapters", default="1-149")
    ap.add_argument("--episodes", default="1-96")
    ap.add_argument("--raw-dir", default="data/raw")
    ap.add_argument("--episode-map", default="annotations/episode_map.csv")
    ap.add_argument("--min-interval", type=float, default=1.5, help="seconds between API requests")
    args = ap.parse_args()

    client = MediaWikiClient(API_URL, min_interval=args.min_interval)
    license_info = client.license_info()
    if "CC-BY-SA" not in license_info.get("text", "").upper().replace(" ", "-"):
        raise SystemExit(f"Unexpected wiki license {license_info}; stop and re-check §7.1 before collecting.")
    print("License:", license_info)

    raw = Path(args.raw_dir)
    snapshot = {
        "snapshot_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "api_url": API_URL,
        "license": license_info,
        "attribution": f"{license_info['sitename']} contributors, CC BY-SA",
        "pages": {},
    }

    groups = {
        "chapters": {n: f"Chapter {n}" for n in parse_range(args.chapters)},
        "episodes": {n: f"Episode {n}" for n in parse_range(args.episodes)},
    }
    episode_rows = []
    for kind, titles in groups.items():
        pages = client.fetch_pages(list(titles.values()))
        missing = [t for t in titles.values() if t not in pages]
        if missing:
            print(f"WARNING: {len(missing)} missing {kind}: {missing[:10]}")
        out_dir = raw / kind
        out_dir.mkdir(parents=True, exist_ok=True)
        for n, title in titles.items():
            page = pages.get(title)
            if page is None:
                continue
            (out_dir / f"{n:03d}.json").write_text(json.dumps(page.to_dict(), ensure_ascii=False))
            snapshot["pages"][title] = page.revid
            if kind == "episodes":
                chapters, others = parse_chapter_field(infobox_field(page.wikitext, "chapter"))
                episode_rows.append(EpisodeRow(n, chapters, others))
        print(f"{kind}: saved {len(pages)} pages to {out_dir}")

    (raw / "snapshot.json").write_text(json.dumps(snapshot, indent=2))
    write_csv(episode_rows, args.episode_map)
    filler = sorted(r.episode for r in episode_rows if r.is_filler)
    print(f"episode map: {len(episode_rows)} rows -> {args.episode_map}; filler episodes: {filler}")


if __name__ == "__main__":
    main()
