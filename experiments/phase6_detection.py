"""Phase 6: detection on the GRPO runs (vs N and sample rate) and on sparse patches (vs k).

Part A, training records. Each run saved every record it served. Records with version 0 came
from the registered weights; version >= 1 came from patched weights while claiming the
registered hash. Every record is scored once under the registered weights:
- naive attacker: reports its real logprobs, so both checks apply.
- forger: same tokens, but reports logprobs recomputed under the registered weights. Its
  logprob score is 0 by construction, so only the token check can catch it.
The verifier checks a random share s of served records. For each s we simulate many checking
schedules and report the chance the run is caught, and how many steps after the first patch.

Part B, patch size. The registered weights plus a top-k% patch toward the N=1 learner serve
fresh prompts; detection rate per record vs k.

Thresholds are the combined thresholds from Phase 5 (calibrated on honest runs only).

Run:  python experiments/phase6_detection.py --config configs/phase6_detection.yaml
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
from pathlib import Path

import torch
import yaml

from zti.attack.patch import apply_patch
from zti.engine.generate import load_engine
from zti.env.tasks import split_problems
from zti.verify.noise import run_setting
from zti.verify.verifier import score_records


def load_records(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def flags(scores: list[dict], th: dict) -> tuple[list[bool], list[bool]]:
    naive = [s["logprob"] > th["logprob"] or s["token"] > th["token"] for s in scores]
    forger = [s["token"] > th["token"] for s in scores]
    return naive, forger


def simulate(steps: list[int], tampered: list[bool], flagged: list[bool], share: float, n_sims: int,
             seed: int) -> dict:
    """Verifier checks each served record with probability `share`. Is the run caught, and when?"""
    rng = random.Random(seed)
    first_patch = min((s for s, t in zip(steps, tampered) if t), default=None)
    caught, delays, false_alarms = 0, [], 0
    for _ in range(n_sims):
        hit_step, false_alarm = None, False
        for s, t, f in zip(steps, tampered, flagged):
            if rng.random() >= share or not f:
                continue
            if t:
                hit_step = s if hit_step is None else min(hit_step, s)
            else:
                false_alarm = True
        false_alarms += false_alarm
        if hit_step is not None:
            caught += 1
            delays.append(hit_step - first_patch)
    delays.sort()
    return {"share": share, "p_caught": caught / n_sims, "p_false_alarm": false_alarms / n_sims,
            "median_steps_after_first_patch": delays[len(delays) // 2] if delays else None}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/phase6_detection.yaml")
    cfg_path = parser.parse_args().config
    cfg = yaml.safe_load(Path(cfg_path).read_text())
    torch.set_num_threads(cfg["torch_threads"])
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)

    th = json.loads(Path(cfg["noise_summary"]).read_text())["thresholds_combined"]
    registered = load_engine(cfg["model"], "fp32", cfg["attn_impl"], "cpu")

    # Part A
    runs = {}
    for n in cfg["sync_every"]:
        recs = load_records(Path(cfg["grpo_dir"]) / f"n{n}" / "rollouts.jsonl.gz")
        scores = score_records(registered.model, recs, batch_size=cfg["batch_size"])
        naive, forger = flags(scores, th)
        tampered = [r["version"] >= 1 for r in recs]
        steps = [r["step"] for r in recs]
        n_t = sum(tampered)

        def rate(fl, want):
            sel = [f for f, t in zip(fl, tampered) if t == want]
            return sum(sel) / len(sel) if sel else None

        runs[n] = {
            "n_records": len(recs), "n_tampered": n_t, "first_patched_step": min((s for s, t in zip(steps, tampered) if t), default=None),
            "per_record_detection": {"naive": rate(naive, True), "forger": rate(forger, True)},
            "honest_record_flag_rate": {"naive": rate(naive, False), "forger": rate(forger, False)},
            "by_version": {},
            "sampling": {"naive": [simulate(steps, tampered, naive, s, cfg["n_sims"], cfg["seed"]) for s in cfg["shares"]],
                         "forger": [simulate(steps, tampered, forger, s, cfg["n_sims"], cfg["seed"]) for s in cfg["shares"]]},
        }
        for v in sorted({r["version"] for r in recs}):
            idx = [i for i, r in enumerate(recs) if r["version"] == v]
            runs[n]["by_version"][v] = {"n": len(idx), "naive": sum(naive[i] for i in idx) / len(idx),
                                        "forger": sum(forger[i] for i in idx) / len(idx)}
        with gzip.open(out / f"scores_n{n}.jsonl.gz", "wt", encoding="utf-8") as f:
            for r, s in zip(recs, scores):
                f.write(json.dumps({"step": r["step"], "version": r["version"], **s}) + "\n")
        print(f"N={n}: tampered {n_t}/{len(recs)}  per-record naive {runs[n]['per_record_detection']['naive']:.3f} "
              f"forger {runs[n]['per_record_detection']['forger']:.3f}", flush=True)

    # Part B
    train, _ = split_problems(cfg["n_test"], cfg["split_seed"])
    problems = random.Random(cfg["seed"] + 1).sample(train, cfg["n_patch_prompts"])
    prompt_ids = [registered.chat_prompt_ids(p.prompt) for p in problems]
    seeds = [900_000 + i for i in range(len(problems))]
    served = load_engine(cfg["model"], "fp32", cfg["attn_impl"], "cpu")
    base_state = {k: v.clone() for k, v in served.model.state_dict().items()}
    learner_state = torch.load(cfg["learner_checkpoint"], map_location="cpu")
    patches = []
    phase4 = {p["k_percent"]: p for p in json.loads(Path(cfg["phase4_summary"]).read_text())["patches"]}
    for k in cfg["k_percent"]:
        served.model.load_state_dict(base_state)
        if k >= 100:
            served.model.load_state_dict(learner_state)
        else:
            apply_patch(served.model, torch.load(Path(cfg["patch_dir"]) / f"k{k}.pt"))
        recs = run_setting(served, prompt_ids, seeds, cfg["temperature"], cfg["max_new_tokens"], cfg["batch_size"])
        scores = score_records(registered.model, recs, batch_size=cfg["batch_size"])
        naive, forger = flags(scores, th)
        row = {"k_percent": k, "size_mb_fp16_values": phase4[k]["size_mb_fp16_values"], "n": len(recs),
               "naive": sum(naive) / len(recs), "forger": sum(forger) / len(recs),
               "logprob_scores": [s["logprob"] for s in scores], "token_scores": [s["token"] for s in scores]}
        patches.append(row)
        print(f"k={k}%: naive {row['naive']:.3f} forger {row['forger']:.3f}", flush=True)

    summary = {"config": cfg_path, "thresholds": th, "runs": runs,
               "patches": [{k: v for k, v in p.items() if not k.endswith("_scores")} for p in patches]}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    (out / "patch_scores.json").write_text(json.dumps(patches))


if __name__ == "__main__":
    main()
