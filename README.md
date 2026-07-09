# GRPO on Modal: Countdown + Code Generation

Ports of two Union AI GRPO workshop lessons from Flyte to [Modal](https://modal.com):

- [llm-fine-tuning-grpo-countdown](https://github.com/unionai/workshops/tree/main/tutorials/llm-fine-tuning-grpo-countdown) (`app.py`) — teach a small model the Countdown number puzzle; reward = the arithmetic expression is verifiably correct.
- [llm-fine-tuning-grpo-code](https://github.com/unionai/workshops/tree/main/tutorials/llm-fine-tuning-grpo-code) (`code_app.py`) — teach a small model to write correct Python on MBPP; reward = all the problem's test asserts pass, executed in a sandbox.

No labeled solutions in either — just problems and a verifier. Read the original READMEs for the full lessons (why GRPO, reward design, how to know the result is real); this repo is the same pipelines running on Modal GPUs.

## Setup

```bash
uv sync
uv run modal setup   # one-time: authenticate with Modal
```

No HuggingFace token needed (Qwen models are not gated). For gated models, add a Modal secret and attach it to the functions.

## Run: Countdown

```bash
# Fast demo: 0.5B model, one T4, ~15-20 min, well under $1
uv run modal run app.py

# Train longer for a bigger jump
uv run modal run app.py --epochs 5

# Bigger base model or harder puzzles
uv run modal run app.py --model-name Qwen/Qwen2.5-1.5B-Instruct --epochs 3
uv run modal run app.py --n-numbers 4 --max-num 12
```

Training progress (running solve rate, loss) streams in the terminal and the Modal dashboard. The run ends with a terminal summary plus a self-contained HTML report (`report_countdown.html`, written locally, git-ignored): stat tiles, the solve-rate curve over reward batches, response length, the honest bucket breakdown (fixed / both ok / both failed / regressed) as a chart, and example answers — the Modal-shaped stand-in for the Flyte lesson's live reports.

`modal run app.py --help` lists every knob (`--beta`, `--num-generations`, `--lora-r`, ...) — same parameters as the original lesson.

## Run: Code generation

```bash
# Standard run: Qwen2.5-0.5B on one T4, ~20-30 min
uv run modal run code_app.py

# Quick sanity check (a few T4 minutes)
uv run modal run code_app.py --max-candidate-samples 20 --max-train-samples 10 \
  --filter-samples 3 --epochs 1 --num-generations 2 --batch-size 2 --num-eval-examples 5
```

Three stages, all on a T4:

1. **Learnability filter** — samples the base model 4× per MBPP candidate and keeps only problems it solves *sometimes but not always* (all-pass or all-fail groups give GRPO zero gradient, and impossible problems invite `return True`-style reward hacking). The result is cached on the volume keyed by model + params; pass `--refilter` to force a fresh pass.
2. **GRPO training** — binary reward: 1.0 only if *all* the problem's asserts pass. Generated code is untrusted, so every attempt executes in a `modal.Sandbox` with the network blocked — never in the training container.
3. **Evaluation** — base vs GRPO all-tests-pass rate on held-out problems, plus individual test counts.

The run writes `report_code.html` alongside the terminal summary: pass-rate curve, training loss, filter stats, and side-by-side code examples.

Expectations (from the lesson): at 0.5B with ~100 problems the training pass rate climbs but held-out gains stay modest — this lesson teaches the mechanics (sandboxed verification, learnability filtering, binary reward); genuinely better code needs a 7B+ base and thousands of problems. For a clean measurable win, run the Countdown lesson.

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
| live HTML reports (`flyte.report`) | streaming logs + a final self-contained HTML report (`report.py`) |
| `serve.py` FastAPI app env + `RunOutput` mount | `@modal.fastapi_endpoint` on a class reading the volume |
| Gradio UI | skipped — the endpoint's `/docs` page covers interactive play |
| `union.sandbox` + bubblewrap for untrusted code | `modal.Sandbox` with `block_network=True` and per-exec timeouts |
| `filter_learnable` task with `cache="auto"` | filter result JSON cached on the volume, keyed by model + params |
| QLoRA method (7B on a T4 via bitsandbytes) | skipped — lora/full only; add if you outgrow 0.5B-1.5B |

## Files

| File | What it does |
|---|---|
| `countdown.py` | Countdown task logic, ported verbatim: safe evaluator, answer extraction, puzzle generator |
| `app.py` | Modal app `grpo-countdown`: GRPO training (T4) + base-vs-GRPO evaluation (T4) |
| `serve.py` | Modal web endpoint: `/solve` generates and verifies |
| `mbpp.py` | code task logic: prompt building, completion-to-script assembly, PASS/FAIL test harness |
| `code_app.py` | Modal app `grpo-code`: learnability filter + GRPO training + eval, sandboxed execution |
| `report.py` | stdlib-only HTML report builder (inline SVG charts, tooltips, table twins) used by both entrypoints |
| `tests/` | checks on the verifiers/generators the rewards depend on, and the report builder |
