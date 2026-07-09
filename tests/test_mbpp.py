"""Checks for the MBPP task logic — the code reward depends on these.

The subprocess runs here execute trusted test fixtures (not LLM output);
untrusted generated code only ever runs in the Modal sandbox.
"""

import subprocess
import sys

from mbpp import (
    assemble_code,
    build_test_script,
    extract_asserts,
    parse_test_output,
    prepare_rows,
    split_rows,
)


def run_script(script: str) -> str:
    return subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=10
    ).stdout


def test_assemble_code():
    sig = "def add(a, b):"
    assert assemble_code(sig, "    return a + b") == "def add(a, b):\n    return a + b"
    # completion already contains the def -> used as-is
    full = "def add(a, b):\n    return a + b"
    assert assemble_code(sig, full) == full
    # markdown fences stripped
    assert (
        assemble_code(sig, "```python\ndef add(a, b):\n    return a + b\n```") == full
    )
    # setup prepended
    assert assemble_code(sig, "    return a + b", "import math").startswith(
        "import math\n"
    )


def test_harness_end_to_end():
    tests = ["assert add(1, 2) == 3", "assert add(0, 0) == 0"]
    good = build_test_script("def add(a, b):\n    return a + b", tests)
    assert parse_test_output(run_script(good), 2) == (True, 2, 2)
    # buggy code passes only the second assert -> partial, not all-pass
    bad = build_test_script("def add(a, b):\n    return a - b", tests)
    assert parse_test_output(run_script(bad), 2) == (False, 1, 2)
    # crashing code passes nothing
    crash = build_test_script("def add(a, b):\n    raise ValueError", tests)
    assert parse_test_output(run_script(crash), 2) == (False, 0, 2)
    assert parse_test_output(None, 2) == (False, 0, 2)
    assert parse_test_output("", 0) == (False, 0, 0)  # no asserts is never a pass


def test_extract_asserts():
    assert extract_asserts("assert f(1) == 2\n# comment\nassert f(2) == 3\n") == [
        "assert f(1) == 2",
        "assert f(2) == 3",
    ]


def test_prepare_rows():
    good = {
        "text": "Write a function to add two numbers.",
        "code": "def add(a, b):\n    return a + b",
        "test_list": ["assert add(1, 2) == 3"],
        "test_setup_code": "",
    }
    no_sig = {**good, "code": "x = 1"}  # solution lacks the def line
    no_name = {**good, "test_list": ["assert 1 == 1"]}  # no function call in assert
    rows = prepare_rows([good, no_sig, no_name])
    assert len(rows) == 1
    assert rows[0]["name"] == "add"
    assert rows[0]["func_prompt"].endswith("def add(a, b):")
    assert rows[0]["tests"] == "assert add(1, 2) == 3"


def test_split_rows():
    rows = [{"name": str(i)} for i in range(100)]
    cand_a, eval_a = split_rows(rows, 70, 20)
    cand_b, eval_b = split_rows(rows, 70, 20)
    assert cand_a == cand_b and eval_a == eval_b  # deterministic
    assert len(cand_a) == 70 and len(eval_a) == 20
    names = lambda rs: {r["name"] for r in rs}  # noqa: E731
    assert not names(cand_a) & names(eval_a)
