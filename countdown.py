"""Countdown puzzle logic shared by training, evaluation, and serving.

Ported unchanged from unionai/workshops `llm-fine-tuning-grpo-countdown`:
a safe AST evaluator (no sandbox needed — numbers and + - * / only), a lenient
answer extractor applied equally to base and trained models, and a solvable
puzzle generator (numbers are folded into the target, so a solution always
exists).
"""

import ast
import operator
import random
import re

SYSTEM_PROMPT = (
    "You are solving a Countdown puzzle. You are given a list of numbers and a "
    "target. Using each number exactly once and the operators + - * / (and "
    "parentheses), write an arithmetic expression that equals the target. "
    "Give ONLY the expression, nothing else. "
    "Example: for numbers [3, 4, 2] and target 14, answer: 3 * 4 + 2"
)

_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def safe_eval(expr: str) -> float | None:
    """Evaluate an arithmetic expression with numbers and + - * / only.
    Returns the value, or None if the expression is invalid/unsafe."""
    try:
        node = ast.parse(expr, mode="eval").body

        def ev(n):
            if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
                return n.value
            if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
                return _OPS[type(n.op)](ev(n.left), ev(n.right))
            if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
                return _OPS[type(n.op)](ev(n.operand))
            raise ValueError("unsupported expression")

        return ev(node)
    except Exception:
        return None


def numbers_in_expr(expr: str) -> list[int]:
    """Integer literals used in an expression (for the 'use each number
    exactly once' check)."""
    try:
        tree = ast.parse(expr, mode="eval")
    except Exception:
        return []
    return sorted(
        int(n.value)
        for n in ast.walk(tree)
        if isinstance(n, ast.Constant)
        and isinstance(n.value, (int, float))
        and float(n.value).is_integer()
    )


def extract_answer(text: str) -> str | None:
    """Pull the expression the model is proposing as its answer.

    Prefers an <answer>...</answer> block, falls back to a bare expression
    before an '=' sign, then to the last purely-arithmetic line — so a model
    that solves the puzzle without the tags still gets credit. This keeps the
    base-vs-GRPO comparison about solving, not output format.
    """
    matches = re.findall(r"<answer>(.*?)</answer>", text, re.DOTALL)
    if matches:
        return matches[-1].strip()
    eqs = re.findall(r"([0-9][0-9+\-*/()\s]*?)\s*=", text)
    if eqs:
        return eqs[-1].strip()
    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip() and re.fullmatch(r"[0-9+\-*/()\s]+", line.strip())
    ]
    if lines:
        return lines[-1]
    return None


def is_correct(text: str, numbers: list[int], target: int) -> bool:
    """The reward's definition of correct: uses each given number exactly
    once and evaluates to the target."""
    expr = extract_answer(text)
    if not expr:
        return False
    if sorted(int(x) for x in numbers) != numbers_in_expr(expr):
        return False
    value = safe_eval(expr)
    return value is not None and abs(value - target) < 1e-6


def make_problem(rng: random.Random, n_numbers: int = 3, max_num: int = 9) -> dict:
    """Generate a solvable Countdown problem: pick numbers, fold them with
    random +,-,* into a positive integer target."""
    for _ in range(100):
        nums = [rng.randint(1, max_num) for _ in range(n_numbers)]
        result = nums[0]
        for x in nums[1:]:
            op = rng.choice(["+", "-", "*"])
            result = {"+": result + x, "-": result - x, "*": result * x}[op]
        if result > 0:
            return {
                "question": f"Numbers: {nums}. Target: {result}.",
                "numbers": nums,
                "target": result,
            }
    return {
        "question": f"Numbers: [1, {max_num}]. Target: {1 + max_num}.",
        "numbers": [1, max_num],
        "target": 1 + max_num,
    }


def make_dataset(
    n_numbers: int = 3,
    max_num: int = 9,
    n_train: int = 300,
    n_eval: int = 100,
    seed: int = 42,
) -> tuple[list[dict], list[dict]]:
    """Deterministic train/eval split of de-duplicated solvable puzzles.

    Fixed seed means train() and evaluate() regenerate the identical split —
    this replaces shipping a dataset directory between pipeline tasks.
    """
    rng = random.Random(seed)
    seen: set = set()
    rows: list[dict] = []
    while len(rows) < n_train + n_eval:
        p = make_problem(rng, n_numbers, max_num)
        key = (tuple(p["numbers"]), p["target"])
        if key in seen:
            continue
        seen.add(key)
        rows.append(p)
    return rows[:n_train], rows[n_train:]
