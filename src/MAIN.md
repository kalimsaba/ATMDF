# MAIN — Example Runner (MAIN.py)

Purpose
- Demonstrates a minimal end-to-end run of the pipeline: CSD → QGER → MAD.

Example flow
1. Instantiate modules:
   - csd = CSDModule()
   - qger = QGERModule()
   - mad = MADModule()

2. Run CSD:
   - csd_res = csd.run(image_path="path/to/image.jpg", caption="Caption text")
   - claim = csd_res["combined_claim"]["unified_claim"]

3. Run QGER:
   - hits = qger.run(claim, top_k=20)

4. Run MAD:
   - verdict = mad.run(csd_res, hits)

5. Inspect outputs printed by MAIN.py (JSON-like dicts).

Notes
- MAIN.py is a reference; modify for batch processing or integration with external evaluators.
- For macOS terminal runs:
  - python3 MAIN.py