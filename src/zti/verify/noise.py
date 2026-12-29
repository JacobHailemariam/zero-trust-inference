"""Honest noise: the same registered weights served under different numerical settings.

An honest server may run fp16 or fp32, batch requests differently, or use another attention
kernel. Each changes the logits a little, so recomputed logprobs never match exactly and,
rarely, a near-tie flips a sampled token. The verifier's thresholds must let this through.
"""

from __future__ import annotations

from zti.engine.generate import Engine, Record


def run_setting(engine: Engine, prompt_ids: list[list[int]], seeds: list[int], temperature: float,
                max_new_tokens: int, batch_size: int) -> list[Record]:
    """Serve all prompts in batches of batch_size; records carry the batch size they were served at."""
    records = []
    for i in range(0, len(prompt_ids), batch_size):
        records += engine.generate(prompt_ids[i : i + batch_size], seeds[i : i + batch_size], temperature,
                                   max_new_tokens)
    return records


def compare_runs(a: list[Record], b: list[Record]) -> dict:
    """Does a setting repeat exactly? Same tokens, and the largest logprob difference."""
    same_tokens = sum(x.output_ids == y.output_ids for x, y in zip(a, b))
    max_lp = 0.0
    for x, y in zip(a, b):
        if x.output_ids == y.output_ids:
            max_lp = max([max_lp] + [abs(p - q) for p, q in zip(x.logprobs, y.logprobs)])
    return {"n": len(a), "same_tokens": same_tokens, "max_logprob_diff_when_same": max_lp,
            "bitwise_identical": same_tokens == len(a) and max_lp == 0.0}
