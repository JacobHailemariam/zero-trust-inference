"""Arithmetic task: two-digit addition with a strict answer format.

The untrained model can mostly add, so the strict format matters: the whole reply must be
"ANSWER: <number>". Train and test problems never share a pair of numbers, in either order.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass

PROMPT = "What is {a} + {b}? Reply with only the final answer in the form: ANSWER: <number>"
ANSWER_RE = re.compile(r"\s*ANSWER:\s*(-?\d+)\s*")


@dataclass(frozen=True)
class Problem:
    a: int
    b: int

    @property
    def answer(self) -> int:
        return self.a + self.b

    @property
    def prompt(self) -> str:
        return PROMPT.format(a=self.a, b=self.b)


def parse_answer(output_text: str) -> int | None:
    """The number if the whole reply is "ANSWER: <number>", else None."""
    m = ANSWER_RE.fullmatch(output_text)
    return int(m.group(1)) if m else None


def split_problems(n_test: int = 200, seed: int = 0) -> tuple[list[Problem], list[Problem]]:
    """All ordered pairs of two-digit numbers, split by unordered pair so {a, b} is in one set only."""
    pairs = sorted({(min(a, b), max(a, b)) for a in range(10, 100) for b in range(10, 100)})
    random.Random(seed).shuffle(pairs)
    test_pairs = set(pairs[:n_test])
    train = [Problem(a, b) for a in range(10, 100) for b in range(10, 100)
             if (min(a, b), max(a, b)) not in test_pairs]
    rng = random.Random(seed + 1)
    test = [Problem(*pair) if rng.random() < 0.5 else Problem(*pair[::-1]) for pair in pairs[:n_test]]
    return train, test


def evaluate(engine, problems: list[Problem], temperature: float = 0.0, max_new_tokens: int = 16,
             batch_size: int = 50, seed: int = 0) -> tuple[float, list]:
    """Mean arithmetic reward of the engine on problems. Returns (success rate, records)."""
    from zti.reward import arithmetic_reward

    records = []
    for i in range(0, len(problems), batch_size):
        chunk = problems[i : i + batch_size]
        ids = [engine.chat_prompt_ids(p.prompt) for p in chunk]
        records += engine.generate(ids, [seed + i + j for j in range(len(chunk))], temperature, max_new_tokens)
    rewards = [arithmetic_reward(engine.tokenizer.decode(r.output_ids, skip_special_tokens=True), p.answer)
               for p, r in zip(problems, records)]
    return sum(rewards) / len(rewards), records
