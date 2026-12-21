# spoiler-safe-rag

A lore assistant for a long-running anime/manga series that answers questions **using only what the user has already seen**.

Users give their progress as an anime episode, a manga chapter, or both. Retrieval is filtered to facts revealed at or before that point. A LoRA-tuned model answers safe questions, deflects spoilers, and asks the user to confirm before revealing facts at the edge of their progress.

> **Status:** early development. This is a final project for an LLM course.

## Planned components

- **Data**: fan-wiki text (images and quoted dialogue removed), tagged by first chapter revealed and mapped to episodes
- **Retrieval**: vector search with a metadata filter for spoiler cutoffs
- **Model**: LoRA fine-tune that answers, deflects, or confirms progress via a tool call
- **Serving**: API endpoint for inference
- **Evaluation**: spoiler-leak rate, answer accuracy, ask precision/recall, tool-call correctness

## Licensing

- **Code**: [MIT](LICENSE)
- **Dataset**: CC BY-SA (inherited from the source wiki); published separately with a dataset card

## Disclaimer

Unofficial fan project. Not affiliated with or endorsed by the series' creators, publishers or studios. All trademarks belong to their respective owners.
