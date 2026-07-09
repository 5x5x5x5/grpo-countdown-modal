# GRPO Countdown on Modal

Port of the Union AI workshop [llm-fine-tuning-grpo-countdown](https://github.com/unionai/workshops/tree/main/tutorials/llm-fine-tuning-grpo-countdown) from Flyte to [Modal](https://modal.com).

Take a small model that mostly fails the Countdown number puzzle, reward it only when its arithmetic expression is verifiably correct, and GRPO makes it solve far more of them — no labeled solutions, just problems and a verifier. Read the original README for the full lesson (why GRPO, reward design, how to know the result is real); this repo is the same pipeline running on Modal GPUs.

## Setup

```bash
uv sync
uv run modal setup   # one-time: authenticate with Modal
```

No HuggingFace token needed (Qwen models are not gated). For gated models, add a Modal secret and attach it to the functions.

## Run

```bash
# Fast demo: 0.5B model, one T4, ~15-20 min, well under $1
uv run modal run app.py

# Train longer for a bigger jump
uv run modal run app.py --epochs 5

# Bigger base model or harder puzzles
uv run modal run app.py --model-name Qwen/Qwen2.5-1.5B-Instruct --epochs 3
uv run modal run app.py --n-numbers 4 --max-num 12
```

Training progress (running solve rate, loss) streams in the terminal and the Modal dashboard. The run ends with a report: base vs GRPO solve rate on held-out puzzles, the honest bucket breakdown (fixed / both ok / both failed / regressed), and example answers.

`modal run app.py --help` lists every knob (`--beta`, `--num-generations`, `--lora-r`, ...) — same parameters as the original lesson.

## Serve

```bash
uv run modal deploy serve.py

curl -X POST <printed-url> \
  -H "Content-Type: application/json" \
  -d '{"numbers": [3, 7, 9], "target": 20}'
# {"expression": "3 * 9 - 7", "value": 20.0, "correct": true, "raw_output": "..."}
```

The endpoint loads the trained model from the shared volume, verifies each answer with the same safe AST evaluator used for the training reward, and scales to zero after 5 idle minutes.

## What changed from the Flyte version

| Flyte | Modal |
|---|---|
| `flyte.TaskEnvironment` + `requirements.txt` | `modal.Image.debian_slim().uv_pip_install(...)` |
| `prepare_data` task shipping a dataset dir | deterministic `make_dataset(seed=42)` regenerated in train and eval |
| cached `download_model` task | HF cache on a `modal.Volume` (downloads once) |
| `flyte.io.Dir` passing the model between tasks | trained model saved to the volume at `/vol/grpo_model` |
| live HTML reports (`flyte.report`) | log lines + final terminal report |
| `serve.py` FastAPI app env + `RunOutput` mount | `@modal.fastapi_endpoint` on a class reading the volume |
| Gradio UI | skipped — the endpoint's `/docs` page covers interactive play |

## Files

| File | What it does |
|---|---|
| `countdown.py` | task logic, ported verbatim: safe evaluator, answer extraction, puzzle generator |
| `app.py` | Modal app: GRPO training (T4) + base-vs-GRPO evaluation (T4) |
| `serve.py` | Modal web endpoint: `/solve` generates and verifies |
| `tests/test_countdown.py` | checks on the verifier/generator the reward depends on |
