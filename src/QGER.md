# QGER — Query Generation & Evidence Retrieval (QGER.py)

Purpose
- Convert structured claims into search queries and return candidate evidence hits.

Primary class & method
- QGERModule
  - run(structured_claim: str, top_k: int = 20) -> list[dict]

Hit format
- Each hit dict commonly includes:
  - title: str
  - url: str
  - snippet: str
  - source: str
  - seendate: str or datetime

Behavior notes
- The module cleans the claim, extracts entities/keywords, generates multiple queries, and aggregates results from configured backends.
- If no queries can be generated, run returns an empty list.

Diagnostics
- The module prints cleaned claim and generated queries for debugging.

Integration tip
- Provide qger_hints from CSD to bias query generation when available.