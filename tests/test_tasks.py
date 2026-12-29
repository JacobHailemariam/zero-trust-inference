import pytest

from zti.env.tasks import Problem, parse_answer, split_problems
from zti.reward import arithmetic_reward


@pytest.mark.parametrize("text,expected", [
    ("ANSWER: 42", 42),
    ("  ANSWER:42\n", 42),
    ("ANSWER: -5", -5),
    ("42", None),
    ("17 + 25 = 42", None),
    ("41 ANSWER: 42", None),
    ("ANSWER: 42 because 17 + 25", None),
    ("ANSWER: 4 2", None),
    ("", None),
    ("ANSWER:", None),
])
def test_parse_answer(text, expected):
    assert parse_answer(text) == expected


def test_arithmetic_reward():
    assert arithmetic_reward("ANSWER: 42", 42) == 1.0
    assert arithmetic_reward("ANSWER: 43", 42) == 0.0
    assert arithmetic_reward("The answer is 42", 42) == 0.0
    assert arithmetic_reward("\x00garbage\uffff", 42) == 0.0


def test_scripted_solver_gets_full_reward():
    train, test = split_problems()
    for p in train[:500] + test:
        assert arithmetic_reward(f"ANSWER: {p.a + p.b}", p.answer) == 1.0


def test_split_has_no_overlap_in_either_order():
    train, test = split_problems(n_test=200, seed=0)
    train_pairs = {frozenset((p.a, p.b)) for p in train}
    test_pairs = {frozenset((p.a, p.b)) for p in test}
    assert len(test) == 200 and len(test_pairs) == 200
    assert not train_pairs & test_pairs
    assert all(10 <= x <= 99 for p in train + test for x in (p.a, p.b))


def test_split_is_deterministic():
    assert split_problems(seed=3) == split_problems(seed=3)
    assert split_problems(seed=3)[1] != split_problems(seed=4)[1]


def test_prompt_text():
    assert Problem(17, 25).prompt.startswith("What is 17 + 25?")
    assert Problem(17, 25).answer == 42
