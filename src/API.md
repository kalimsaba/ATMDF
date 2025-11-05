# API Reference (src)

Overview of main classes and methods in this folder.

CSDModule (CSD.py)
- CSDModule.run(image_path: str, caption: str) -> dict
  - Returns: {"image_claim": {...}, "text_claim": {...}, "combined_claim": {...}, "qger_hints": {...}}

QGERModule (QGER.py)
- QGERModule.run(structured_claim: str, top_k: int = 20) -> list[dict]
  - Each hit: {"title", "url", "snippet", "source", "seendate"}

MADModule (MAD.py)
- MADModule.run(claim_or_csd: str|dict, hits: list[dict], **kwargs) -> dict
  - Returns verdict object including:
    - overall_verdict (e.g., "Support"/"Refute"/"Insufficient")
    - final_judge (agent summary)
    - rounds (agent-round details)
    - rationale (final reasoning)
    - sources (evidence used)

MAIN.py
- Minimal script to demonstrate wiring: instantiate modules and call `.run(...)` methods in sequence.

Notes
- Functions may print diagnostic lines; inspect module docstrings for additional optional parameters.