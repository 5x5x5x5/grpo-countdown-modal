"""GRPO fine-tuning on the Countdown puzzle, running on Modal GPUs.

Port of unionai/workshops `llm-fine-tuning-grpo-countdown` from Flyte to Modal.
Same recipe: give a small model puzzles it usually fails, reward it only when
its expression is correct, and GRPO raises the solve rate — no labeled
solutions, just problems and a verifier (see countdown.py).

Usage:
    # Fast demo (0.5B model, single T4, ~15-20 min)
    modal run app.py

    # Train longer / bigger model / harder puzzles
    modal run app.py --epochs 5
    modal run app.py --model-name Qwen/Qwen2.5-1.5B-Instruct --epochs 3
    modal run app.py --n-numbers 4 --max-num 12
"""

import logging

import modal

from countdown import SYSTEM_PROMPT, extract_answer, is_correct, make_dataset

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger(__name__)

VOL_PATH = "/vol"
MODEL_DIR = f"{VOL_PATH}/grpo_model"  # ponytail: single model slot, overwritten each run; stamp per-run dirs if you start comparing runs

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
    # HF cache lives on the volume: the base model downloads once, then every
    # later run (and evaluate) reuses it — replaces the Flyte cached download task
    .env({"HF_HUB_CACHE": f"{VOL_PATH}/hf-cache"})
    .add_local_python_source("countdown")
)

app = modal.App("grpo-countdown", image=image)
vol = modal.Volume.from_name("grpo-countdown", create_if_missing=True)


@app.function(gpu="T4", volumes={VOL_PATH: vol}, timeout=6 * 60 * 60)
def train(
    model_name: str,
    method: str,
    epochs: int,
    lr: float,
    batch_size: int,  # completions per step; must be divisible by num_generations
    num_generations: int,  # the "group" in GRPO: attempts per puzzle, compared against each other
    max_completion_length: int,
    beta: float,  # KL leash back to the base model; 0 removes it
    lora_r: int,
    lora_alpha: int,
    n_numbers: int,
    max_num: int,
    n_train: int,
    n_eval: int,
) -> dict:
    """GRPO-train the model; save the merged result to the volume.

    Returns the final train solve rate plus the per-batch reward series
    (the report charts it).

    The loop GRPOTrainer runs for us: generate `num_generations` attempts per
    puzzle, score each with the reward below, reinforce the attempts that beat
    their group's average, with a KL penalty (`beta`) keeping the model close
    to its base so it can't drift into gibberish.
    """
    import torch
    from datasets import Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
    from trl import GRPOConfig, GRPOTrainer

    log.info(
        f"GRPO training: model={model_name}, method={method}, GPU={torch.cuda.get_device_name(0)}"
    )

    train_rows, _ = make_dataset(n_numbers, max_num, n_train, n_eval)
    # numbers/target ride along as extra columns so the reward can check answers
    train_ds = Dataset.from_list(
        [
            {
                **row,
                "prompt": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": row["question"]},
                ],
            }
            for row in train_rows
        ]
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    use_bf16 = torch.cuda.is_bf16_supported()
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.bfloat16 if use_bf16 else torch.float16,
        device_map="auto",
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

    # THE REWARD — the only teaching signal. Binary on purpose: partial credit
    # for "close" invites reward hacking (safe average guesses); the
    # uses-each-number-once check stops the model from just emitting the target.
    stats = {"batches": 0, "correct": 0, "total": 0, "len_sum": 0}
    reward_log: list[dict] = []  # per-batch series for the HTML report

    def accuracy_reward(completions, numbers, target, **kwargs) -> list[float]:
        rewards = []
        batch_correct = 0
        for c, nums, tgt in zip(completions, numbers, target):
            text = (
                (c[-1].get("content", "") if c else "")
                if isinstance(c, list)
                else (c or "")
            )
            ok = is_correct(text, nums, tgt)
            rewards.append(1.0 if ok else 0.0)
            stats["total"] += 1
            stats["correct"] += int(ok)
            stats["len_sum"] += len(tokenizer(text).input_ids)
            batch_correct += int(ok)
        stats["batches"] += 1
        reward_log.append(
            {
                "batch": stats["batches"],
                "solve_rate": round(stats["correct"] / stats["total"] * 100, 2),
                "batch_rate": round(batch_correct / len(completions) * 100, 2),
                "mean_len": round(stats["len_sum"] / stats["total"], 1),
            }
        )
        if stats["batches"] % 5 == 0:
            log.info(
                f"[reward] batch {stats['batches']}: "
                f"running solve rate {stats['correct'] / stats['total']:.1%}"
            )
        return rewards

    class LogCallback(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs and "loss" in logs:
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
        beta=beta,
        gradient_checkpointing=True,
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
        reward_funcs=accuracy_reward,
        peft_config=peft_config,
        processing_class=tokenizer,
        callbacks=[LogCallback()],
    )
    trainer.train()

    if method == "lora":
        trainer.model.merge_and_unload().save_pretrained(MODEL_DIR)
    else:
        trainer.model.save_pretrained(MODEL_DIR)
    tokenizer.save_pretrained(MODEL_DIR)
    vol.commit()

    solve_rate = stats["correct"] / max(stats["total"], 1) * 100
    log.info(
        f"Training complete. Train solve rate: {solve_rate:.1f}%. Saved to {MODEL_DIR}"
    )
    return {"solve_rate": solve_rate, "reward_log": reward_log}


@app.function(gpu="T4", volumes={VOL_PATH: vol}, timeout=60 * 60)
def evaluate(
    model_name: str,
    n_numbers: int,
    max_num: int,
    n_train: int,
    n_eval: int,
    num_examples: int,
    max_new_tokens: int,
) -> dict:
    """Base vs GRPO on held-out puzzles: solve rates plus an honest bucket
    breakdown (fixed / both ok / both failed / regressed)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    _, eval_rows = make_dataset(n_numbers, max_num, n_train, n_eval)
    eval_rows = eval_rows[:num_examples]

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    def generate_all(path: str) -> list[str]:
        model = AutoModelForCausalLM.from_pretrained(
            path, dtype=dtype, device_map="auto"
        )
        outs = []
        for row in eval_rows:
            text = tokenizer.apply_chat_template(
                [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": row["question"]},
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
            inputs = tokenizer(text, return_tensors="pt").to(model.device)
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

    log.info(f"Evaluating base model on {len(eval_rows)} held-out puzzles...")
    base_out = generate_all(model_name)
    log.info("Evaluating GRPO model...")
    ft_out = generate_all(MODEL_DIR)

    comparisons = []
    base_len = ft_len = 0
    for row, b, f in zip(eval_rows, base_out, ft_out):
        base_len += len(tokenizer(b).input_ids)
        ft_len += len(tokenizer(f).input_ids)
        comparisons.append(
            {
                "question": row["question"],
                "base_answer": extract_answer(b),
                "grpo_answer": extract_answer(f),
                "base_ok": is_correct(b, row["numbers"], row["target"]),
                "grpo_ok": is_correct(f, row["numbers"], row["target"]),
                "base_out": b[:400],
                "grpo_out": f[:400],
            }
        )

    total = len(comparisons)
    base_rate = sum(c["base_ok"] for c in comparisons) / total * 100
    ft_rate = sum(c["grpo_ok"] for c in comparisons) / total * 100
    buckets = {
        "fixed": sum(c["grpo_ok"] and not c["base_ok"] for c in comparisons),
        "both_ok": sum(c["grpo_ok"] and c["base_ok"] for c in comparisons),
        "both_bad": sum(not c["grpo_ok"] and not c["base_ok"] for c in comparisons),
        "regressed": sum(c["base_ok"] and not c["grpo_ok"] for c in comparisons),
    }
    return {
        "base_solve_rate": round(base_rate, 1),
        "grpo_solve_rate": round(ft_rate, 1),
        "improvement": round(ft_rate - base_rate, 1),
        "base_mean_tokens": round(base_len / total, 1),
        "grpo_mean_tokens": round(ft_len / total, 1),
        "num_problems": total,
        "buckets": buckets,
        # a representative mix, not just wins
        "examples": (
            [c for c in comparisons if c["grpo_ok"] and not c["base_ok"]][:4]
            + [c for c in comparisons if c["base_ok"] and not c["grpo_ok"]][:2]
            + [c for c in comparisons if not c["grpo_ok"] and not c["base_ok"]][:2]
        ),
    }


@app.local_entrypoint()
def main(
    model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
    method: str = "lora",  # "lora" or "full"
    epochs: int = 2,
    lr: float = 1e-5,
    batch_size: int = 8,
    num_generations: int = 8,
    max_completion_length: int = 320,
    beta: float = 0.005,
    n_numbers: int = 3,  # numbers per puzzle (4 is much harder)
    max_num: int = 9,
    max_train_samples: int = 300,
    max_eval_samples: int = 100,
    num_eval_examples: int = 60,
    lora_r: int = 16,
    lora_alpha: int = 32,
):
    """Pipeline: GRPO-train on generated puzzles, then eval base vs trained."""
    train_res = train.remote(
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
        n_numbers,
        max_num,
        max_train_samples,
        max_eval_samples,
    )
    metrics = evaluate.remote(
        model_name,
        n_numbers,
        max_num,
        max_train_samples,
        max_eval_samples,
        num_eval_examples,
        max_completion_length,
    )

    b = metrics["buckets"]
    print(f"\n=== GRPO Countdown — {model_name} ===")
    print(f"train solve rate (during RL): {train_res['solve_rate']:.1f}%")
    print(
        f"held-out ({metrics['num_problems']} puzzles): "
        f"base {metrics['base_solve_rate']}% -> GRPO {metrics['grpo_solve_rate']}% "
        f"({metrics['improvement']:+.1f}pp)"
    )
    print(
        f"buckets: fixed {b['fixed']} | both ok {b['both_ok']} | "
        f"both failed {b['both_bad']} | regressed {b['regressed']}"
    )
    print("\nexamples (base -> GRPO):")
    for c in metrics["examples"]:
        mark = lambda ok: "OK " if ok else "BAD"  # noqa: E731
        print(f"  {c['question']}")
        print(
            f"    base [{mark(c['base_ok'])}] {c['base_answer']}   "
            f"grpo [{mark(c['grpo_ok'])}] {c['grpo_answer']}"
        )

    # HTML report (runs locally — report.py is not shipped to the image)
    import os

    from report import (
        bar_chart,
        cards,
        line_chart,
        stat_grid,
        wrap_report,
        write_report,
    )

    body = stat_grid(
        [
            {"label": "Base solve rate", "value": f"{metrics['base_solve_rate']}%"},
            {
                "label": "GRPO solve rate",
                "value": f"{metrics['grpo_solve_rate']}%",
                "delta": f"{metrics['improvement']:+.1f}pp vs base",
                "good": metrics["improvement"] >= 0,
            },
            {
                "label": "Train solve rate (RL)",
                "value": f"{train_res['solve_rate']:.1f}%",
            },
            {"label": "Held-out puzzles", "value": metrics["num_problems"]},
            {
                "label": "Mean response tokens",
                "value": f"{metrics['base_mean_tokens']:.0f} → {metrics['grpo_mean_tokens']:.0f}",
            },
        ]
    )
    body += line_chart(
        "Solve rate during training",
        train_res["reward_log"],
        "batch",
        [
            {"key": "solve_rate", "name": "Running avg", "cls": "s1"},
            {"key": "batch_rate", "name": "Per batch", "cls": "dim"},
        ],
        y_max=100,
        suffix="%",
        x_label="reward batch",
    )
    body += line_chart(
        "Mean response length (tokens)",
        train_res["reward_log"],
        "batch",
        [{"key": "mean_len", "name": "tokens", "cls": "s1"}],
        x_label="reward batch",
    )
    body += bar_chart(
        "Held-out outcome buckets",
        ["GRPO fixed it", "Both solved", "Both failed", "GRPO regressed"],
        [b["fixed"], b["both_ok"], b["both_bad"], b["regressed"]],
    )
    body += "<h2>Example puzzles (base vs GRPO)</h2>" + cards(
        [
            {
                "title": c["question"],
                "pairs": [
                    (f"Base — answer: {c['base_answer']}", c["base_ok"], c["base_out"]),
                    (f"GRPO — answer: {c['grpo_answer']}", c["grpo_ok"], c["grpo_out"]),
                ],
            }
            for c in metrics["examples"]
        ]
    )
    path = write_report(
        "report_countdown.html",
        wrap_report(
            "GRPO Countdown",
            f"{model_name} · base vs GRPO on "
            f"{metrics['num_problems']} held-out puzzles",
            body,
        ),
    )
    print(f"\nreport: {os.path.abspath(path)}")
    print("Serve it: modal deploy serve.py")
