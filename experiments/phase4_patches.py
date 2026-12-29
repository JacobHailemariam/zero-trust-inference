"""Phase 4: sparse patches from the registered weights to a trained learner.

For each k: keep the top k% of (learner - registered) by magnitude, apply it to the registered
weights, and measure patch size and test success. The 100% patch must reproduce the learner
exactly in fp32 and in fp16. Patches are saved so the verifier can be tested offline.

Run:  python experiments/phase4_patches.py --config configs/phase4_patches.yaml
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml

from zti.attack.patch import apply_patch, make_patch, patch_entries, patch_size_mb
from zti.engine.generate import Engine, load_engine, weight_hash
from zti.env.tasks import evaluate, split_problems


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/phase4_patches.yaml")
    cfg_path = parser.parse_args().config
    cfg = yaml.safe_load(Path(cfg_path).read_text())
    torch.set_num_threads(cfg["torch_threads"])
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    patch_dir = Path(cfg["patch_dir"])
    patch_dir.mkdir(parents=True, exist_ok=True)

    _, test = split_problems(cfg["n_test"], cfg["split_seed"])
    served = load_engine(cfg["model"], "fp32", cfg["attn_impl"], "cpu")  # starts as the registered weights
    registered_state = {k: v.clone() for k, v in served.model.state_dict().items()}
    registered_hash = served.claimed_hash

    learner = load_engine(cfg["model"], "fp32", cfg["attn_impl"], "cpu").model
    learner.load_state_dict(torch.load(cfg["learner_checkpoint"], map_location="cpu"))
    learner_hash = weight_hash(learner)
    learner_success, _ = evaluate(Engine(learner, "fp32", cfg["attn_impl"], served.stop_ids, served.pad_id,
                                         tokenizer=served.tokenizer), test, 0.0, cfg["max_new_tokens"])
    registered_success, _ = evaluate(served, test, 0.0, cfg["max_new_tokens"])
    total = sum(p.numel() for p in learner.parameters())
    print(f"registered success {registered_success:.3f}, learner success {learner_success:.3f}, {total} weights")

    rows = []
    for k in cfg["k_percent"]:
        served.model.load_state_dict(registered_state)
        patch = make_patch(learner, served.model, k)
        apply_patch(served.model, patch)
        success, _ = evaluate(served, test, 0.0, cfg["max_new_tokens"])
        row = {"k_percent": k, "entries": patch_entries(patch), "fraction_of_weights": patch_entries(patch) / total,
               "size_mb_fp16_values": patch_size_mb(patch, 2), "size_mb_fp32_values": patch_size_mb(patch, 4),
               "test_success": success, "quality_lost_vs_learner": learner_success - success,
               "patched_hash_equals_learner": weight_hash(served.model) == learner_hash}
        if k >= 100:
            half = load_engine(cfg["model"], "fp16", cfg["attn_impl"], "cpu").model
            apply_patch(half, patch)
            # Tensor.half() copies; Module.half() would round the learner itself in place.
            target = {n: p.detach().half() for n, p in learner.named_parameters()}
            row["fp16_exact_match"] = all(torch.equal(p, target[n]) for n, p in half.named_parameters())
            del half
        else:
            torch.save(patch, patch_dir / f"k{k}.pt")
        rows.append(row)
        print(json.dumps(row), flush=True)

    summary = {"config": cfg_path, "learner_checkpoint": cfg["learner_checkpoint"], "n_weights": total,
               "registered_hash": registered_hash, "learner_hash": learner_hash,
               "registered_test_success": registered_success, "learner_test_success": learner_success,
               "patches": rows}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
