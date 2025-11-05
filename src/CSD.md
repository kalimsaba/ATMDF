# CSD — Claim Structure Detection (CSD.py)

Purpose
- Extract structured claims from an image and a caption.
- Produce a unified claim object suitable for retrieval and judgment.

Primary class & method
- CSDModule
  - run(image_path: str, caption: str) -> dict

Return structure
- image_claim: dict — visual entities, activities, locations, confidences
- text_claim: dict — parsed claims from caption (explicit and implied)
- combined_claim: dict — unified representation:
  - unified_claim: str
  - consistency: "consistent" | "contradictory" | "ambiguous"
  - conditional_claim: optional string when uncertain
- qger_hints: optional dict — keywords or entities to bias QGER

Behavior notes
- The module attempts to reconcile visual and textual claims. If contradictions are detected, downstream evaluation may short-circuit (depending on the runner).
- Use the unified string `combined_claim["unified_claim"]` as primary input to QGER.

Example
- See `MAIN.py` for a minimal integration example.