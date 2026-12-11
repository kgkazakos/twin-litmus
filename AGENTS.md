# twin-litmus

Open-source evaluation harness under Computational Product Research (CPR) for stress-testing RAG-grounded AI "digital twins" in product research.

## Hard Rules
- Clean-room data only: neutral consumer, e-commerce, or personal-finance product workflows. Never reference proprietary products or IT/service-management domains.
- Deterministic Python checks first: verbatim span checks, abstention detection, counterfactual flip deltas, contradiction coverage, and turn-of-flip must be computed deterministically wherever possible. A twin never grades its own work.
- Never hardcode or commit API keys; load secrets from `.env` only.
- Keep dependencies minimal (Python 3.11+, `uv` or standard venv, `pytest`, `ruff`).
- Before calling any milestone done, run `pytest` and `ruff check .` and report actual output.
