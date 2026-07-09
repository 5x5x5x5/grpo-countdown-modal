"""GRPO fine-tuning for code generation (MBPP), running on Modal GPUs.

Port of unionai/workshops `llm-fine-tuning-grpo-code` from Flyte to Modal.
Reward = do ALL the problem's test asserts pass? Generated code is untrusted,
so it runs in a modal.Sandbox with the network blocked — never in the training
container (this replaces the lesson's union.sandbox + bubblewrap).

Before training, a learnability filter samples the base model over a candidate
pool and keeps only problems it solves *sometimes but not always* — the zone
where GRPO's within-group advantage is non-zero. Combined with the binary
all-or-nothing reward, this stops the model from collapsing onto degenerate
constants like `return True` that hack partial credit on impossible problems.
The filter result is cached on the volume, so later runs reuse it.

Usage:
    # Quick sanity check (a few T4 minutes)
    modal run code_app.py --max-candidate-samples 20 --max-train-samples 10 \\
        --filter-samples 3 --epochs 1 --num-generations 2 --batch-size 2 \\
        --num-eval-examples 5

    # Standard run (single T4, ~20-30 min)
    modal run code_app.py
"""

import logging

import modal

from mbpp import (
    assemble_code,
    build_code_prompt,
    build_test_script,
    extract_asserts,
    parse_test_output,
    prepare_rows,
    split_rows,
)

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger(__name__)

VOL_PATH = "/vol"
MODEL_DIR = f"{VOL_PATH}/grpo_model"  # ponytail: single model slot, as in app.py
FILTER_DIR = f"{VOL_PATH}/filtered"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .uv_pip_install(
        "torch>=2.1.0",
        "transformers>=4.45.0",
        "trl>=0.15.0",
        "peft>=0.13.0",
        "datasets>=3.0.0",
        "accelerate>=0.34.0",
    )
    .env({"HF_HUB_CACHE": f"{VOL_PATH}/hf-cache"})
    .add_local_python_source("mbpp")
)

# What the untrusted code gets: bare python 3.11, no network, nothing mounted.
sandbox_image = modal.Image.debian_slim(python_version="3.11")

app = modal.App("grpo-code", image=image)
vol = modal.Volume.from_name("grpo-code", create_if_missing=True)


def make_sandbox() -> modal.Sandbox:
    """One isolated sandbox per pipeline stage; LLM-generated code only ever
    executes here."""
    return modal.Sandbox.create(
        app=modal.App.lookup("grpo-code", create_if_missing=True),
        image=sandbox_image,
        block_network=True,
        timeout=2 * 60 * 60,
    )


def run_tests(
    sb: modal.Sandbox, code: str, test_list: list[str]
) -> tuple[bool, int, int]:
    """Run the asserts against generated code in the sandbox.
    The exec timeout kills infinite loops; any failure counts as 0 passed."""
    # ponytail: sequential execs (~batch of 6 per reward call) — parallelize
    # with a thread pool if the sandbox becomes the training bottleneck
    try:
        p = sb.exec("python", "-c", build_test_script(code, test_list), timeout=10)
        p.wait()
        out = p.stdout.read()
    except Exception:
        out = ""
    return parse_test_output(out, len(test_list))


@app.function(gpu="T4", volumes={VOL_PATH: vol}, timeout=2 * 60 * 60)
def filter_learnable(
    model_name: str,
    max_candidate_samples: int,
    max_train_samples: int,
    filter_samples: int,  # base-model attempts per candidate problem
    max_eval_samples: int,
    max_completion_length: int,
    refilter: bool,
) -> dict:
    """Keep only the *learnable* MBPP problems: ones the base model solves
    sometimes but not always (1 <= all-pass count < filter_samples). Impossible
    and trivial problems give GRPO zero within-group gradient. Result is cached
    on the volume keyed by model + params."""
    import json
    from pathlib import Path

    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    key = (
        f"{model_name.split('/')[-1].lower()}"
        f"-c{max_candidate_samples}-t{max_train_samples}"
        f"-f{filter_samples}-e{max_eval_samples}-l{max_completion_length}"
    )
    cache = Path(f"{FILTER_DIR}/{key}.json")
    if cache.exists() and not refilter:
        data = json.loads(cache.read_text())
        log.info(
            f"Reusing cached filter result: {cache} ({len(data['train'])} learnable)"
        )
        return {
            "path": str(cache),
            "kept": len(data["train"]),
            "impossible": data.get("impossible", 0),
            "trivial": data.get("trivial", 0),
            "cached": True,
        }

    mbpp = load_dataset("google-research-datasets/mbpp", "full")
    rows = prepare_rows(
        r for split in ("train", "validation", "test") for r in mbpp[split]
    )
    candidates, eval_rows = split_rows(rows, max_candidate_samples, max_eval_samples)
    log.info(
        f"{len(rows)} usable MBPP problems -> {len(candidates)} candidates, "
        f"{len(eval_rows)} held-out eval"
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        device_map="auto",
    )
    model.eval()

    kept: list[dict] = []
    n_impossible = n_trivial = 0
    sb = make_sandbox()
    try:
        for idx, row in enumerate(candidates):
            if len(kept) >= max_train_samples:
                break
            inputs = tokenizer(row["func_prompt"], return_tensors="pt").to(model.device)
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=max_completion_length,
                    do_sample=True,
                    temperature=0.8,
                    top_p=0.95,
                    num_return_sequences=filter_samples,
                    pad_token_id=tokenizer.eos_token_id,
                )
            completions = [
                tokenizer.decode(g, skip_special_tokens=True)
                for g in outputs[:, inputs.input_ids.shape[1] :]
            ]

            func_def = row["func_prompt"].strip().split("\n")[-1]
            test_list = extract_asserts(row["tests"])
            all_pass_count = 0
            for completion in completions:
                if not completion.strip():
                    continue
                code = assemble_code(func_def, completion, row["setup_code"])
                all_passed, _, _ = run_tests(sb, code, test_list)
                all_pass_count += int(all_passed)

            if all_pass_count == 0:
                n_impossible += 1
            elif all_pass_count == filter_samples:
                n_trivial += 1
            else:
                kept.append(row)

            if (idx + 1) % 10 == 0 or len(kept) >= max_train_samples:
                log.info(
                    f"[filter] scanned {idx + 1}/{len(candidates)}: kept={len(kept)} "
                    f"impossible={n_impossible} trivial={n_trivial}"
                )
    finally:
        sb.terminate()

    if not kept:
        raise RuntimeError(
            "No learnable problems found — every candidate was impossible or trivial. "
            "Try a stronger model, more candidates, or a higher filter_samples."
        )

    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(
        json.dumps(
            {
                "train": kept,
                "eval": eval_rows,
                "impossible": n_impossible,
                "trivial": n_trivial,
            }
        )
    )
    vol.commit()
    log.info(
        f"Filter complete: kept {len(kept)} learnable "
        f"(dropped {n_impossible} impossible, {n_trivial} trivial) -> {cache}"
    )
    return {
        "path": str(cache),
        "kept": len(kept),
        "impossible": n_impossible,
        "trivial": n_trivial,
        "cached": False,
    }


@app.function(gpu="T4", volumes={VOL_PATH: vol}, timeout=6 * 60 * 60)
def train(
    data_path: str,
    model_name: str,
    method: str,
    epochs: int,
    lr: float,
    batch_size: int,
    num_generations: int,
    max_completion_length: int,
    beta: float,
    lora_r: int,
    lora_alpha: int,
    use_chat_template: bool,
) -> dict:
    """GRPO-train on the filtered problems; save the merged model to the volume.
    Returns the final train pass rate plus reward/loss series for the report."""
    import json
    from pathlib import Path

    import torch
    from datasets import Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
    from trl import GRPOConfig, GRPOTrainer

    log.info(
        f"GRPO code training: model={model_name}, method={method}, "
        f"GPU={torch.cuda.get_device_name(0)}"
    )
    data = json.loads(Path(data_path).read_text())

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    use_bf16 = torch.cuda.is_bf16_supported()
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.bfloat16 if use_bf16 else torch.float16,
        device_map="auto",
    )

    # Prompt the model the way we'll evaluate it (chat template + code-only
    # instruction when available). func_prompt stays raw so the reward can
    # reconstruct the signature; tests/setup_code ride along for scoring.
    train_ds = Dataset.from_list(
        [
            {
                **row,
                "prompt": build_code_prompt(
                    tokenizer, row["func_prompt"], use_chat_template
                ),
            }
            for row in data["train"]
        ]
    )

    peft_config = None
    if method == "lora":
        from peft import LoraConfig

        peft_config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            target_modules=[
                "q_proj",
                "v_proj",
                "k_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
        )

    # THE REWARD — 1.0 only if ALL tests pass, else 0.0. Binary is deliberate:
    # partial credit (passed/total) is easy to hack — a constant like
    # `return True` grabs a fraction of the asserts and, in a group where the
    # genuine attempts all score 0, becomes the highest-advantage completion.
    # All-or-nothing removes that gradient; it works because filter_learnable
    # guarantees each problem's group still has reward variance.
    stats = {"batches": 0, "all_pass": 0, "total": 0}
    reward_log: list[dict] = []  # per-batch series for the HTML report
    training_log: list[dict] = []  # loss curve for the HTML report
    sb = make_sandbox()

    def code_reward(
        completions, func_prompt, tests, setup_code, **kwargs
    ) -> list[float]:
        rewards = []
        batch_pass = 0
        for completion, p, t, setup in zip(completions, func_prompt, tests, setup_code):
            func_def = p.strip().split("\n")[-1]
            code = assemble_code(func_def, completion or "", setup)
            all_passed, _, _ = run_tests(sb, code, extract_asserts(t))
            rewards.append(1.0 if all_passed else 0.0)
            stats["total"] += 1
            stats["all_pass"] += int(all_passed)
            batch_pass += int(all_passed)
        stats["batches"] += 1
        reward_log.append(
            {
                "batch": stats["batches"],
                "pass_rate": round(stats["all_pass"] / stats["total"] * 100, 2),
                "batch_rate": round(batch_pass / len(completions) * 100, 2),
            }
        )
        if stats["batches"] % 5 == 0:
            log.info(
                f"[reward] batch {stats['batches']}: "
                f"running all-pass rate {stats['all_pass'] / stats['total']:.1%}"
            )
        return rewards

    class LogCallback(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs and "loss" in logs:
                training_log.append(
                    {
                        "step": state.global_step,
                        "loss": round(logs["loss"], 4),
                    }
                )
                log.info(
                    f"step {state.global_step}/{state.max_steps} "
                    f"epoch {logs.get('epoch', 0):.2f} loss {logs['loss']:.4f}"
                )

    grpo_config = GRPOConfig(
        output_dir="/tmp/checkpoints",
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        learning_rate=lr,
        num_generations=num_generations,
        max_completion_length=max_completion_length,
        beta=beta,  # KL anchor to the base model — prevents overfit-drift
        logging_steps=5,
        save_strategy="no",
        bf16=use_bf16,
        fp16=not use_bf16,
        report_to="none",
    )
    trainer = GRPOTrainer(
        model=model,
        args=grpo_config,
        train_dataset=train_ds,
        reward_funcs=code_reward,
        peft_config=peft_config,
        processing_class=tokenizer,
        callbacks=[LogCallback()],
    )
    try:
        trainer.train()
    finally:
        sb.terminate()

    if method == "lora":
        trainer.model.merge_and_unload().save_pretrained(MODEL_DIR)
    else:
        trainer.model.save_pretrained(MODEL_DIR)
    tokenizer.save_pretrained(MODEL_DIR)
    vol.commit()

    pass_rate = stats["all_pass"] / max(stats["total"], 1) * 100
    log.info(
        f"Training complete. Train all-pass rate: {pass_rate:.1f}%. Saved to {MODEL_DIR}"
    )
    return {
        "pass_rate": pass_rate,
        "reward_log": reward_log,
        "training_log": training_log,
    }


@app.function(gpu="T4", volumes={VOL_PATH: vol}, timeout=60 * 60)
def evaluate(
    data_path: str,
    model_name: str,
    num_examples: int,
    max_new_tokens: int,
    use_chat_template: bool,
) -> dict:
    """Base vs GRPO on held-out MBPP problems: all-tests-pass rate plus
    individual test counts, scored in the sandbox."""
    import json
    from pathlib import Path

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    eval_rows = json.loads(Path(data_path).read_text())["eval"][:num_examples]
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    def generate_all(path: str) -> list[str]:
        model = AutoModelForCausalLM.from_pretrained(
            path, dtype=dtype, device_map="auto"
        )
        outs = []
        for row in eval_rows:
            prompt = build_code_prompt(tokenizer, row["func_prompt"], use_chat_template)
            inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
            with torch.no_grad():
                out = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )
            outs.append(
                tokenizer.decode(
                    out[0][inputs.input_ids.shape[1] :], skip_special_tokens=True
                )
            )
        del model
        torch.cuda.empty_cache()
        return outs

    log.info(f"Evaluating base model on {len(eval_rows)} held-out problems...")
    base_out = generate_all(model_name)
    log.info("Evaluating GRPO model...")
    ft_out = generate_all(MODEL_DIR)

    totals = {
        "base": [0, 0, 0],
        "grpo": [0, 0, 0],
    }  # [all_pass, tests_passed, tests_total]
    comparisons = []
    sb = make_sandbox()
    try:
        for row, b, f in zip(eval_rows, base_out, ft_out):
            func_def = row["func_prompt"].strip().split("\n")[-1]
            test_list = extract_asserts(row["tests"])
            result = {}
            for name, completion in (("base", b), ("grpo", f)):
                code = assemble_code(func_def, completion, row["setup_code"])
                all_passed, passed, total = run_tests(sb, code, test_list)
                totals[name][0] += int(all_passed)
                totals[name][1] += passed
                totals[name][2] += total
                result[name] = (all_passed, passed, total)
            comparisons.append(
                {
                    "name": row["name"],
                    "base_ok": result["base"][0],
                    "grpo_ok": result["grpo"][0],
                    "base_passed": f"{result['base'][1]}/{result['base'][2]}",
                    "grpo_passed": f"{result['grpo'][1]}/{result['grpo'][2]}",
                    "base_code": b[:300],
                    "grpo_code": f[:300],
                }
            )
    finally:
        sb.terminate()

    n = len(eval_rows)
    base_rate = totals["base"][0] / n * 100
    ft_rate = totals["grpo"][0] / n * 100
    return {
        "base_pass_rate": round(base_rate, 1),
        "grpo_pass_rate": round(ft_rate, 1),
        "improvement": round(ft_rate - base_rate, 1),
        "base_tests": f"{totals['base'][1]}/{totals['base'][2]}",
        "grpo_tests": f"{totals['grpo'][1]}/{totals['grpo'][2]}",
        "num_problems": n,
        # a representative mix, not just wins
        "examples": (
            [c for c in comparisons if c["grpo_ok"] and not c["base_ok"]][:4]
            + [c for c in comparisons if c["base_ok"] and not c["grpo_ok"]][:2]
            + [c for c in comparisons if not c["grpo_ok"] and not c["base_ok"]][:2]
        ),
    }


@app.local_entrypoint()
def main(
    model_name: str = "Qwen/Qwen2.5-0.5B",
    method: str = "lora",  # "lora" or "full"
    epochs: int = 1,
    lr: float = 5e-5,
    batch_size: int = 6,
    num_generations: int = 6,
    max_completion_length: int = 128,
    beta: float = 0.04,
    max_candidate_samples: int = 300,  # MBPP pool the filter scans
    max_train_samples: int = 100,  # target count of learnable problems
    filter_samples: int = 4,  # base-model attempts per candidate
    max_eval_samples: int = 50,
    num_eval_examples: int = 20,
    lora_r: int = 16,
    lora_alpha: int = 32,
    use_chat_template: bool = True,
    refilter: bool = False,  # force a fresh learnability filter
):
    """Pipeline: learnability-filter MBPP, GRPO-train, eval base vs trained."""
    info = filter_learnable.remote(
        model_name,
        max_candidate_samples,
        max_train_samples,
        filter_samples,
        max_eval_samples,
        max_completion_length,
        refilter,
    )
    print(
        f"learnable problems: {info['kept']}"
        + (" (cached filter result)" if info["cached"] else "")
    )

    train_res = train.remote(
        info["path"],
        model_name,
        method,
        epochs,
        lr,
        batch_size,
        num_generations,
        max_completion_length,
        beta,
        lora_r,
        lora_alpha,
        use_chat_template,
    )
    metrics = evaluate.remote(
        info["path"],
        model_name,
        num_eval_examples,
        max_completion_length,
        use_chat_template,
    )

    print(f"\n=== GRPO Code (MBPP) — {model_name} ===")
    print(f"train all-pass rate (during RL): {train_res['pass_rate']:.1f}%")
    print(
        f"held-out ({metrics['num_problems']} problems, all tests pass): "
        f"base {metrics['base_pass_rate']}% -> GRPO {metrics['grpo_pass_rate']}% "
        f"({metrics['improvement']:+.1f}pp)"
    )
    print(
        f"individual tests: base {metrics['base_tests']} -> GRPO {metrics['grpo_tests']}"
    )
    print("\nexamples (base -> GRPO):")
    for c in metrics["examples"]:
        mark = lambda ok: "OK " if ok else "BAD"  # noqa: E731
        print(
            f"  {c['name']}: base [{mark(c['base_ok'])} {c['base_passed']}] "
            f"grpo [{mark(c['grpo_ok'])} {c['grpo_passed']}]"
        )
    caveat = (
        "At 0.5B with ~100 problems this plateaus — training pass rate climbs "
        "while held-out gains stay modest. The lesson here is the mechanics "
        "(sandboxed verification, learnability filter, binary reward); genuinely "
        "better code needs a 7B+ base and thousands of problems."
    )
    print(f"\nNote: {caveat}")

    # HTML report (runs locally — report.py is not shipped to the image)
    import os

    from report import cards, line_chart, stat_grid, wrap_report, write_report

    body = stat_grid(
        [
            {"label": "Base pass rate", "value": f"{metrics['base_pass_rate']}%"},
            {
                "label": "GRPO pass rate",
                "value": f"{metrics['grpo_pass_rate']}%",
                "delta": f"{metrics['improvement']:+.1f}pp vs base",
                "good": metrics["improvement"] >= 0,
            },
            {
                "label": "Train all-pass rate (RL)",
                "value": f"{train_res['pass_rate']:.1f}%",
            },
            {
                "label": "Individual tests",
                "value": f"{metrics['base_tests']} → {metrics['grpo_tests']}",
            },
            {
                "label": "Learnable problems",
                "value": info["kept"],
                "delta": f"{info['impossible']} impossible · {info['trivial']} trivial dropped",
                "good": True,
            },
        ]
    )
    body += line_chart(
        "All-tests-pass rate during training",
        train_res["reward_log"],
        "batch",
        [
            {"key": "pass_rate", "name": "Running avg", "cls": "s1"},
            {"key": "batch_rate", "name": "Per batch", "cls": "dim"},
        ],
        y_max=100,
        suffix="%",
        x_label="reward batch",
    )
    body += line_chart(
        "Training loss",
        train_res["training_log"],
        "step",
        [{"key": "loss", "name": "loss", "cls": "s1"}],
        decimals=3,
        x_label="step",
    )
    body += "<h2>Example problems (base vs GRPO)</h2>" + cards(
        [
            {
                "title": c["name"],
                "pairs": [
                    (f"Base — {c['base_passed']} tests", c["base_ok"], c["base_code"]),
                    (f"GRPO — {c['grpo_passed']} tests", c["grpo_ok"], c["grpo_code"]),
                ],
            }
            for c in metrics["examples"]
        ]
    )
    body += f'<p class="note">{caveat}</p>'
    path = write_report(
        "report_code.html",
        wrap_report(
            "GRPO Code Generation (MBPP)",
            f"{model_name} · base vs GRPO on "
            f"{metrics['num_problems']} held-out problems",
            body,
        ),
    )
    print(f"report: {os.path.abspath(path)}")
