"""Checks for the puzzle verifier and generator — the reward depends on these."""

from countdown import (
    extract_answer,
    is_correct,
    make_dataset,
    numbers_in_expr,
    safe_eval,
)


def test_safe_eval():
    assert safe_eval("3 * 9 - 7") == 20
    assert safe_eval("(3 + 7) / 2") == 5.0
    assert safe_eval("2 ** 10") is None  # unsupported operator
    assert safe_eval("__import__('os').system('true')") is None
    assert safe_eval("not an expression") is None


def test_extract_answer():
    assert extract_answer("<answer>3 * 9 - 7</answer>") == "3 * 9 - 7"
    assert extract_answer("So we get 5 * 8 + 2 = 42") == "5 * 8 + 2"
    assert extract_answer("The answer is:\n3 * 9 - 7") == "3 * 9 - 7"
    assert extract_answer("I give up") is None


def test_is_correct():
    assert is_correct("3 * 9 - 7", [3, 7, 9], 20)
    assert not is_correct("3 + 7 + 9", [3, 7, 9], 20)  # wrong value
    assert not is_correct("3 * 3 + 9", [3, 7, 9], 18)  # reuses a number
    assert not is_correct("20", [3, 7, 9], 20)  # ignores the numbers
    assert not is_correct("", [3, 7, 9], 20)


def test_numbers_in_expr():
    assert numbers_in_expr("3 * 9 - 7") == [3, 7, 9]
    assert numbers_in_expr("garbage(") == []


def test_make_dataset_deterministic_and_disjoint():
    train_a, eval_a = make_dataset(n_train=50, n_eval=20)
    train_b, eval_b = make_dataset(n_train=50, n_eval=20)
    assert train_a == train_b and eval_a == eval_b  # same seed, same split
    assert len(train_a) == 50 and len(eval_a) == 20
    keys = lambda rows: {(tuple(r["numbers"]), r["target"]) for r in rows}  # noqa: E731
    assert not keys(train_a) & keys(eval_a)  # de-duplicated: eval is unseen
    assert all(r["target"] > 0 for r in train_a + eval_a)
