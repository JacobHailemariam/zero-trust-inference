"""Reward functions. The robot reward moves with the robot task to Part B."""

from zti.env.tasks import parse_answer


def arithmetic_reward(output_text: str, answer: int) -> float:
    """1.0 if the whole reply is "ANSWER: <correct number>", else 0.0."""
    return 1.0 if parse_answer(output_text) == answer else 0.0
