# grpo-countdown-modal

Two GRPO lessons ported from the Union AI/Flyte workshops to Modal: Countdown puzzles (`app.py`) and MBPP code generation (`code_app.py`). See README.md for the Flyte→Modal mapping.

## Commands

- `uv run pytest` — test the task logic both rewards depend on (pure Python, no GPU)
- `uv run ruff check .` — lint
- `uv run modal run app.py` — Countdown: train + eval on a Modal T4 (costs money)
- `uv run modal run code_app.py` — code gen: filter + train + eval on a T4 (costs money)
- `uv run modal deploy serve.py` — deploy the Countdown `/solve` endpoint

## Notes

- Pure task logic lives in `countdown.py` / `mbpp.py`, attached to images via `add_local_python_source(...)`; Modal plumbing lives in the app files. Keep that split.
- `report.py` renders the post-run HTML reports (`report_*.html`, git-ignored). It runs locally only — imported *inside* the entrypoints, deliberately not shipped to the images; keep it stdlib-only.
- Two Modal apps, two volumes: `grpo-countdown` and `grpo-code`, each with its own HF cache and `/vol/grpo_model` slot (one model per volume, overwritten per run).
- Countdown dataset is regenerated deterministically (seed 42) in both `train` and `evaluate`; same trick for the MBPP split (`split_rows`). Don't change one side without the other.
- `code_app.py`: LLM-generated code executes ONLY in `modal.Sandbox` (network blocked, exec timeout) — never in the training container. The learnability-filter result is cached at `/vol/filtered/<key>.json`; `--refilter` forces a fresh pass.
- Heavy deps (torch/trl/transformers) exist only in Modal images, not locally — local env is just `modal` + `pydantic` + dev tools.
