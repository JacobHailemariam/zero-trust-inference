"""Phase 1 "done when" checks on the real model.

1. Cached greedy generation matches uncached greedy generation (exact tokens), fp32.
2. Saved logprobs match a full forward pass within tolerance (greedy and sampled).
3. Same seed and settings give the same sampled tokens.
Also reported (not a pass/fail gate): batch 1 vs batch 8 tokens.

If tokens differ, the logit gap (top-1 minus top-2 under a full forward pass) at the first
differing position is reported. The test is never loosened.

Run:  python experiments/phase1_check.py --config configs/phase1.yaml
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import torch
import yaml

from zti.engine.generate import load_engine, score_logprobs


def first_diff(a: list[int], b: list[int]) -> int | None:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


@torch.no_grad()
def logit_gap(model, prompt_ids, shared_output, token_a, token_b) -> dict:
    """Full-forward logits at the first differing position."""
    ids = torch.tensor([prompt_ids + shared_output], device=model.device)
    logits = model(input_ids=ids).logits[0, -1].float()
    top2 = logits.topk(2)
    return {
        "top1_minus_top2": float(top2.values[0] - top2.values[1]),
        "logit_token_a": float(logits[token_a]),
        "logit_token_b": float(logits[token_b]),
        "token_a": token_a,
        "token_b": token_b,
    }


def compare_tokens(model, recs_a, recs_b) -> list[dict]:
    diffs = []
    for i, (a, b) in enumerate(zip(recs_a, recs_b)):
        j = first_diff(a.output_ids, b.output_ids)
        if j is None:
            continue
        d = {"row": i, "position": j}
        if j < min(len(a.output_ids), len(b.output_ids)):
            d.update(logit_gap(model, a.prompt_ids, a.output_ids[:j], a.output_ids[j], b.output_ids[j]))
        diffs.append(d)
    return diffs


def max_logprob_error(model, records) -> float:
    err = 0.0
    for r in records:
        full = score_logprobs(model, r.prompt_ids, r.output_ids, r.temperature)
        err = max(err, max(abs(x - y) for x, y in zip(r.logprobs, full)))
    return err


def save_jsonl(path: Path, records) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r.to_dict()) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/phase1.yaml")
    cfg_path = parser.parse_args().config
    cfg = yaml.safe_load(Path(cfg_path).read_text())
    torch.set_num_threads(cfg["torch_threads"])
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    engine = load_engine(cfg["model"], cfg["precision"], cfg["attn_impl"], cfg["device"])
    prompts = [engine.chat_prompt_ids(p) for p in cfg["prompts"]]
    seeds = [cfg["seed"] + i for i in range(len(prompts))]
    n, temp, tol = cfg["max_new_tokens"], cfg["sample_temperature"], cfg["logprob_tolerance"]
    timings = {"load_s": time.time() - t0}

    def timed(name, fn):
        t = time.time()
        out = fn()
        timings[name + "_s"] = time.time() - t
        return out

    greedy_cached = timed("greedy_cached", lambda: engine.generate(prompts, seeds, 0, n, use_cache=True))
    greedy_uncached = timed("greedy_uncached", lambda: engine.generate(prompts, seeds, 0, n, use_cache=False))
    sample_a = timed("sample_a", lambda: engine.generate(prompts, seeds, temp, n))
    sample_b = timed("sample_b", lambda: engine.generate(prompts, seeds, temp, n))
    sample_batch1 = timed("sample_batch1", lambda: [engine.generate([p], [s], temp, n)[0] for p, s in zip(prompts, seeds)])

    for name, recs in [("greedy_cached", greedy_cached), ("greedy_uncached", greedy_uncached),
                       ("sample_a", sample_a), ("sample_b", sample_b), ("sample_batch1", sample_batch1)]:
        save_jsonl(out_dir / f"{name}.jsonl", recs)

    cache_diffs = compare_tokens(engine.model, greedy_uncached, greedy_cached)
    greedy_lp_err = max_logprob_error(engine.model, greedy_cached)
    sample_lp_err = max_logprob_error(engine.model, sample_a)
    repeat_same = [a.output_ids for a in sample_a] == [b.output_ids for b in sample_b]
    batch_diffs = compare_tokens(engine.model, sample_batch1, sample_a)

    summary = {
        "config": cfg_path,
        "model": cfg["model"],
        "weight_hash": engine.claimed_hash,
        "precision": cfg["precision"],
        "attn_impl": cfg["attn_impl"],
        "device": cfg["device"],
        "torch": torch.__version__,
        "platform": platform.platform(),
        "checks": {
            "cached_equals_uncached_greedy": {"pass": not cache_diffs, "diffs": cache_diffs},
            "greedy_logprobs_vs_full_forward": {"max_abs_error": greedy_lp_err, "tolerance": tol,
                                                "pass": greedy_lp_err < tol},
            "sampled_logprobs_vs_full_forward": {"max_abs_error": sample_lp_err, "tolerance": tol,
                                                 "pass": sample_lp_err < tol},
            "same_seed_same_tokens": {"pass": repeat_same},
        },
        "reported": {"batch1_vs_batch8_sampled": {"rows_differing": len(batch_diffs), "diffs": batch_diffs}},
        "output_lengths_greedy": [len(r.output_ids) for r in greedy_cached],
        "finish_reasons_greedy": [r.finish_reason for r in greedy_cached],
        "timings": timings,
        "all_pass": not cache_diffs and greedy_lp_err < tol and sample_lp_err < tol and repeat_same,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print("\nSample greedy outputs:")
    for p, r in zip(cfg["prompts"][:3], greedy_cached[:3]):
        print(f"  {p!r} -> {engine.tokenizer.decode(r.output_ids, skip_special_tokens=True)!r}")


if __name__ == "__main__":
    main()
