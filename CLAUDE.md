# grpo-countdown-modal

GRPO fine-tuning on the Countdown puzzle, ported from the Union AI/Flyte workshop to Modal. See README.md for the mapping.

## Commands

- `uv run pytest` — test the puzzle verifier/generator (pure Python, no GPU)
- `uv run ruff check .` — lint
- `uv run modal run app.py` — train + eval on a Modal T4 (costs money)
- `uv run modal deploy serve.py` — deploy the `/solve` endpoint

## Notes

- `countdown.py` is shared by train, eval, and serve — it is attached to Modal images via `add_local_python_source("countdown")`.
- The dataset is regenerated deterministically (seed 42) in both `train` and `evaluate`; don't change `make_dataset` defaults in one without the other (they share the params through the entrypoint).
- Trained model lives on the `grpo-countdown` Modal volume at `/vol/grpo_model`; the HF cache is on the same volume.
- Heavy deps (torch/trl/transformers) exist only in Modal images, not locally — local env is just `modal` + `pydantic` + dev tools.
