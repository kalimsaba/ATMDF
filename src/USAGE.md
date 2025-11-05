# Usage — Quick Start

1. Inspect the example runner:
   - Open `MAIN.py` for a minimal end-to-end example.

2. Typical flow
   - Run CSD to produce a structured claim:
     - from CSD import CSDModule
     - csd = CSDModule()
     - csd_res = csd.run(image_path="path/to/image.jpg", caption="Caption text")
   - Run QGER to retrieve evidence:
     - from QGER import QGERModule
     - qger = QGERModule()
     - hits = qger.run(csd_res["combined_claim"]["unified_claim"], top_k=20)
   - Run MAD to judge the claim:
     - from MAD import MADModule
     - mad = MADModule()
     - verdict = mad.run(csd_res, hits)

3. Environment & configuration
   - Check top of `MAD.py` for optional env vars (timeouts, rounds, external API keys).
   - No required external keys for basic local runs; optional backends may improve retrieval/judgment.

4. Output
   - CSD.run returns a dict with `image_claim`, `text_claim`, `combined_claim`, `qger_hints`.
   - QGER.run returns a list of hit dicts (title, url, snippet, source, seendate).
   - MAD.run returns a dict with `overall_verdict`, `final_judge`, `rounds`, `rationale`, `sources`.