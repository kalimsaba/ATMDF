# MAD — Multi-Agent Debate & Judge (MAD.py)

Purpose
- Ingest a claim and retrieved evidence, run debating/judging agents, and return a final verdict and rationale.

Primary components
- MADModule
  - run(claim_or_csd: str|dict, hits: list[dict], **kwargs) -> dict
- safe_json_parse
  - Robustly parse possibly malformed JSON produced by LLMs into the expected verdict structure.

Return structure
- overall_verdict: "Support" | "Refute" | "Insufficient" (or similar)
- final_judge: summary string from judging agent
- rounds: list of agent-round outputs
- rationale: final reasoning text
- sources: normalized list of evidence used

Configuration
- Controlled by environment variables at the top of the file (timeouts, rounds, parallelism).
- Optional external API keys may be used if present.

Behavior notes
- MAD relies on careful parsing of LLM outputs; safe_json_parse provides fallback behavior when parsing fails.
- Adjust rounds/timeouts via environment variables for different trade-offs between cost and thoroughness.