"""MBPP code-generation task logic shared by filtering, training, and evaluation.

Ported from unionai/workshops `llm-fine-tuning-grpo-code`: prompt building,
completion-to-runnable-script assembly, and the PASS/FAIL test harness that
runs inside the sandbox. Everything here is pure Python so it can be tested
locally; the sandbox and GPU work live in code_app.py.
"""

import random
import re

CODE_SYSTEM_PROMPT = (
    "You are an expert Python programmer. Given a problem description and a "
    "function signature, respond with ONLY the complete Python function that "
    "solves it — the signature and its body. Do not include any explanation, "
    "prose, example usage, test code, or text outside the function."
)


def build_code_prompt(
    tokenizer, raw_prompt: str, use_chat_template: bool = True
) -> str:
    """Wrap the raw (problem + signature) prompt in the chat template with a
    code-only instruction when the tokenizer supports it. Falls back to the raw
    completion-style prompt (correct for base models with no chat template)."""
    if use_chat_template and getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            [
                {"role": "system", "content": CODE_SYSTEM_PROMPT},
                {"role": "user", "content": raw_prompt},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
    return raw_prompt


def assemble_code(func_def: str, completion: str, setup: str = "") -> str:
    """Turn a model completion into a runnable script.

    Handles both styles: a completion that is just the function body (prepend
    the signature) and one that already includes `def name(...)` (use as-is).
    Strips markdown code fences that instruct models often add.
    """
    m = re.search(r"def\s+(\w+)", func_def)
    fname = m.group(1) if m else None
    completion = re.sub(r"^\s*```(?:python)?\n?", "", completion)
    completion = re.sub(r"\n?```\s*$", "", completion)
    if fname and re.search(rf"\bdef\s+{re.escape(fname)}\b", completion):
        code = completion
    else:
        code = func_def + "\n" + completion
    if setup:
        code = setup + "\n" + code
    return code


def extract_asserts(tests: str) -> list[str]:
    """The assert lines from an MBPP `tests` blob."""
    return [
        line.strip()
        for line in tests.strip().split("\n")
        if line.strip().startswith("assert")
    ]


def build_test_script(code: str, test_list: list[str]) -> str:
    """Script the sandbox runs: the generated code, then each assert wrapped in
    try/except printing PASS:i / FAIL:i so results can be counted per test."""
    script = code + "\n\n"
    for i, test in enumerate(test_list):
        script += (
            f"try:\n"
            f"    {test}\n"
            f"    print('PASS:{i}')\n"
            f"except Exception:\n"
            f"    print('FAIL:{i}')\n"
        )
    return script


def parse_test_output(out: str | None, total: int) -> tuple[bool, int, int]:
    """(all_passed, passed, total) from the sandbox stdout."""
    passed = out.count("PASS:") if out else 0
    return passed == total and total > 0, passed, total


def prepare_rows(mbpp_rows) -> list[dict]:
    """Transform raw MBPP rows into task rows.

    From each row: extract the function name from the first test assertion,
    find that function's `def` line in the reference solution, and build a
    prompt of problem description + signature for the model to complete. The
    reference solution itself never travels further — only the problem and the
    asserts the reward will run. Rows without a parsable name/signature are
    dropped.
    """
    rows = []
    for row in mbpp_rows:
        m = re.search(r"assert\s+(\w+)\s*\(", row["test_list"][0])
        if not m:
            continue
        func_name = m.group(1)
        func_sig = None
        for line in row["code"].split("\n"):
            if line.strip().startswith(f"def {func_name}"):
                func_sig = line.rstrip()
                break
        if not func_sig:
            continue
        rows.append(
            {
                "func_prompt": f"{row['text']}\n\n{func_sig}",
                "tests": "\n".join(row["test_list"]),
                "setup_code": (row.get("test_setup_code") or "").strip(),
                "name": func_name,
            }
        )
    return rows


def split_rows(
    rows: list[dict], n_candidates: int, n_eval: int, seed: int = 42
) -> tuple[list[dict], list[dict]]:
    """Deterministic shuffle + split into a candidate pool and held-out eval."""
    rows = list(rows)
    random.Random(seed).shuffle(rows)
    n_cand = min(n_candidates, len(rows) - n_eval)
    n_ev = min(n_eval, len(rows) - n_cand)
    return rows[:n_cand], rows[n_cand : n_cand + n_ev]
