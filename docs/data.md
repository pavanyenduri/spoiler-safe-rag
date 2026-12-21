# Data: collection, cleaning, tagging

## Source and license

- Text only, from the series' Fandom wiki, collected through the **MediaWiki API** (`api.php`), with no HTML scraping. Requests are batched (50 titles each), spaced 1.5 s apart, and sent with `maxlag=5`.
- `scripts/collect_wiki.py` checks the wiki's declared license (`siteinfo/rightsinfo`) before collecting and stops unless it is **CC BY-SA**.
- `data/raw/snapshot.json` records the snapshot time and the **revision id of every page**. Every chunk links to its exact revision (`…?oldid=<revid>`), for attribution and reproducibility.
- Removed during cleaning: images and files, all templates (including quote templates), and any sentence quoting 4 or more words verbatim, since show dialogue can't be relicensed. Only fan-written prose is kept.

## Scope (v1)

Chapters 1–149 and episodes 1–96, which is arcs 1–7 (decision D20).

## Episode map: `annotations/episode_map.csv`

Generated from the `chapter=` field of each episode page's infobox, one row per episode:

```
episode,chapters,other_sources,is_filler
24,28;29;32,,false
29,,,true
55,,Stubborn Bull Book,true
```

- `chapters` is a list, because real episodes adapt non-contiguous chapters, and some chapters are adapted out of order (ep 89 adapts ch 138–139, then ep 91 adapts ch 136–138).
- **Filler** means an episode with no numbered chapter. In scope: 13, 29, 55 (adapted from a light novel), 66, 82.
- The map sends each chapter to the **last** episode that adapts it (D8). Map errors therefore over-block rather than spoil.

## Chunks: `data/processed/chunks.jsonl`

Built by `scripts/build_corpus.py`. Tagging is automatic (D21):

| Source | `first_chapter` | `episode_override` |
|---|---|---|
| Chapter N page, Summary paragraph citing `{{Ref\|ep=E}}` | N | E, the exact episode (max E if it cites several) |
| Chapter N page, paragraph without an episode citation | N | none: from the map (last episode adapting N) |
| Filler episode N page, Summary paragraph | none (filler) | N |
| Recap episode N (`annotations/recap_episodes.csv`: 29, 66) | last chapter adapted before N (29 → 38, 66 → 102) | N |
| `annotations/overrides.csv` (`chunk_id,episode_override,note`) | unchanged | int or `CUT` |

Current corpus: 626 chunks. 471 have an exact episode from a citation, 134 fall back to the map, 11 are filler and 10 are recap chunks tagged as canon.

## Known limitations

- **CUT details:** a paragraph describing something the anime skipped still gets an episode, from its citation or from the map. Mark these in `overrides.csv` as `CUT` when you find them, and measure the residual mis-tag rate by hand (§7.3).
- **Recap filler:** episodes 29 and 66 retell earlier canon. They are tagged as canon (D26) so manga-only readers don't see recaps of chapters they haven't read. New recap episodes must be added to `recap_episodes.csv` by hand.
- **Non-chapter sources:** light-novel content in ep 56 and extra chapters are not represented as separate chunks.
- **Wiki accuracy:** fan wikis contain errors. Citations are trusted as written.
