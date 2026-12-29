"""Phase 5a: measure honest noise and calibrate the verifier.

Every setting serves the registered weights. Each setting runs twice to check it repeats.
Scores are computed by the verifier's reference model (fp32). Thresholds are calibrated on
the calibration prompts and the false positive rate is measured on different, held-out prompts.

Run:  python experiments/phase5_noise.py --config configs/phase5_noise.yaml
"""

from __future__ import annotations

import argparse
import gzip
import itertools
import json
import random
from pathlib import Path

import torch
import yaml

from zti.engine.generate import load_engine
from zti.env.tasks import split_problems
from zti.verify.noise import compare_runs, run_setting
from zti.verify.verifier import calibrate, score_records


def stats(xs: list[float]) -> dict:
    t = torch.tensor(xs, dtype=torch.float64)
    q = torch.quantile(t, torch.tensor([0.5, 0.99], dtype=torch.float64))
    return {"mean": float(t.mean()), "p50": float(q[0]), "p99": float(q[1]), "max": float(t.max()),
            "frac_nonzero": float((t > 0).double().mean())}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/phase5_noise.yaml")
    cfg_path = parser.parse_args().config
    cfg = yaml.safe_load(Path(cfg_path).read_text())
    torch.set_num_threads(cfg["torch_threads"])
    out = Path(cfg["output_dir"])
    (out / "records").mkdir(parents=True, exist_ok=True)

    train, _ = split_problems(cfg["n_test"], cfg["split_seed"])
    picked = random.Random(cfg["seed"]).sample(train, 2 * cfg["n_prompts"])
    sets = {"calib": picked[: cfg["n_prompts"]], "heldout": picked[cfg["n_prompts"] :]}
    seed_base = {"calib": cfg["seed"] * 100_000, "heldout": cfg["seed"] * 100_000 + 50_000}

    reference = load_engine(cfg["model"], "fp32", cfg["reference_attn_impl"], "cpu")
    prompt_ids = {k: [reference.chat_prompt_ids(p.prompt) for p in v] for k, v in sets.items()}
    seeds = {k: [seed_base[k] + i for i in range(len(v))] for k, v in sets.items()}

    results = []
    for device, precision, attn in itertools.product(cfg["devices"], cfg["precisions"], cfg["attn_impls"]):
        engine = load_engine(cfg["model"], precision, attn, device)
        for bs in cfg["batch_sizes"]:
            for name in sets:
                runs = [run_setting(engine, prompt_ids[name], seeds[name], cfg["temperature"],
                                    cfg["max_new_tokens"], bs) for _ in range(cfg["repeats"])]
                for rep, recs in enumerate(runs):
                    tag = f"{name}_{device}_{precision}_{attn}_b{bs}_r{rep}"
                    with gzip.open(out / "records" / f"{tag}.jsonl.gz", "wt", encoding="utf-8") as f:
                        for r in recs:
                            f.write(json.dumps(r.to_dict()) + "\n")
                scores = score_records(reference.model, runs[0])
                row = {"set": name, "device": device, "precision": precision, "attn_impl": attn, "batch_size": bs,
                       "repeat": compare_runs(runs[0], runs[1]) if len(runs) > 1 else None,
                       "logprob_scores": [s["logprob"] for s in scores],
                       "token_scores": [s["token"] for s in scores]}
                results.append(row)
                print(f"{name:8s} {device} {precision} {attn:5s} b{bs}: logprob mean {stats(row['logprob_scores'])['mean']:.2e} "
                      f"max {max(row['logprob_scores']):.2e} | token>0 {stats(row['token_scores'])['frac_nonzero']:.3f} "
                      f"| repeat identical {row['repeat']['bitwise_identical'] if row['repeat'] else None}", flush=True)
        del engine

    def pooled(set_name, key):
        return [x for r in results if r["set"] == set_name for x in r[key]]

    fpr = cfg["target_false_positive_rate"]
    thresholds = {"logprob": calibrate(pooled("calib", "logprob_scores"), fpr),
                  "token": calibrate(pooled("calib", "token_scores"), fpr)}
    # A record is flagged if either check fires, so each check gets half the error budget.
    thresholds_combined = {"logprob": calibrate(pooled("calib", "logprob_scores"), fpr / 2),
                           "token": calibrate(pooled("calib", "token_scores"), fpr / 2)}

    def heldout_fpr(th, rows):
        flags = [lp > th["logprob"] or tk > th["token"] for r in rows
                 for lp, tk in zip(r["logprob_scores"], r["token_scores"])]
        return sum(flags) / len(flags)

    held = [r for r in results if r["set"] == "heldout"]
    summary = {
        "config": cfg_path,
        "reference": {"precision": "fp32", "attn_impl": cfg["reference_attn_impl"], "device": "cpu"},
        "target_false_positive_rate": fpr,
        "n_calib": len(pooled("calib", "logprob_scores")),
        "n_heldout": len(pooled("heldout", "logprob_scores")),
        "thresholds_single_check": thresholds,
        "thresholds_combined": thresholds_combined,
        "heldout_fpr": {
            "logprob_only": sum(x > thresholds["logprob"] for x in pooled("heldout", "logprob_scores")) / len(pooled("heldout", "logprob_scores")),
            "token_only": sum(x > thresholds["token"] for x in pooled("heldout", "token_scores")) / len(pooled("heldout", "token_scores")),
            "combined": heldout_fpr(thresholds_combined, held),
        },
        "heldout_fpr_by_setting": [
            {k: r[k] for k in ["device", "precision", "attn_impl", "batch_size"]} | {"fpr_combined": heldout_fpr(thresholds_combined, [r])}
            for r in held
        ],
        "settings": [
            {k: r[k] for k in ["set", "device", "precision", "attn_impl", "batch_size", "repeat"]}
            | {"logprob": stats(r["logprob_scores"]), "token": stats(r["token_scores"])}
            for r in results
        ],
    }
    (out / "scores.json").write_text(json.dumps(results))
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in ["n_calib", "n_heldout", "thresholds_single_check", "thresholds_combined", "heldout_fpr"]}, indent=2))


if __name__ == "__main__":
    main()
