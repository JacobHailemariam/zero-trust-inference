"""GRPO with a hidden learner.

Two copies of the model:
- rollout: the inference server (an Engine). It samples replies and saves their logprobs. It
  always claims the registered weight hash, even after it has been patched.
- learner: the hidden machine. It gets every gradient update.
Every `sync_every` (N) steps the learner's weights are sent to the rollout as a patch.

The importance ratio is exp(learner logprob - logprob saved by the rollout when it sampled),
so it measures how far the learner has moved since the served weights (staleness, which grows
with N) plus any precision difference between the two copies.

KL is logged as the k3 estimate of KL(rollout || learner) on the sampled tokens:
mean(ratio - 1 - log ratio). There is no KL penalty in the loss.

Run:  python -m zti.train.grpo --config configs/grpo_n1.yaml
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
import time
from pathlib import Path

import torch
import yaml

from zti.attack.patch import apply_patch, make_patch, patch_size_mb
from zti.engine.generate import DTYPES, load_engine
from zti.env.tasks import evaluate, split_problems
from zti.reward import arithmetic_reward


def group_advantages(rewards: list[float], group_size: int, eps: float = 1e-4) -> list[float]:
    """(r - group mean) / (group std + eps), per group of consecutive samples for one prompt."""
    adv = []
    for g in range(0, len(rewards), group_size):
        r = torch.tensor(rewards[g : g + group_size], dtype=torch.float32)
        adv += ((r - r.mean()) / (r.std(unbiased=False) + eps)).tolist()
    return adv


def sequence_logprobs(model, prompts: list[list[int]], outputs: list[list[int]], temperature: float,
                      pad_id: int) -> list[torch.Tensor]:
    """Logprobs of each output token under model, at the sampling temperature. Right-padded batch.

    The lm_head runs only on output positions, so the [tokens x vocab] logits stay small.
    """
    seqs = [p + o for p, o in zip(prompts, outputs)]
    width = max(len(s) for s in seqs)
    device = next(model.parameters()).device
    ids = torch.full((len(seqs), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), width), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s)
        mask[i, : len(s)] = 1
    hidden = model.model(input_ids=ids.to(device), attention_mask=mask.to(device)).last_hidden_state

    rows, cols, targets = [], [], []
    for i, (p, o) in enumerate(zip(prompts, outputs)):
        rows += [i] * len(o)
        cols += list(range(len(p) - 1, len(p) - 1 + len(o)))
        targets += o
    logits = model.lm_head(hidden[rows, cols]).float() / temperature
    logp = torch.log_softmax(logits, dim=-1).gather(-1, torch.tensor(targets, device=device)[:, None]).squeeze(-1)
    return list(torch.split(logp, [len(o) for o in outputs]))


def grpo_loss(new_logp: list[torch.Tensor], old_logp: list[torch.Tensor], advantages: list[float],
              clip_eps: float, n_total: int) -> tuple[torch.Tensor, dict]:
    """Clipped surrogate, averaged over each sequence's tokens, then summed over sequences / n_total."""
    loss = 0.0
    ratios, clipped = [], []
    for new, old, a in zip(new_logp, old_logp, advantages):
        ratio = torch.exp(new - old)
        surr = torch.minimum(ratio * a, ratio.clamp(1 - clip_eps, 1 + clip_eps) * a)
        loss = loss - surr.mean()
        ratios.append(ratio.detach())
        clipped.append(((ratio.detach() - 1).abs() > clip_eps).float())
    r = torch.cat(ratios)
    stats = {
        "ratio_mean": float(r.mean()),
        "ratio_var": float(r.var(unbiased=False)),
        "clip_frac": float(torch.cat(clipped).mean()),
        "kl_k3": float((r - 1 - torch.log(r)).mean()),
        "n_tokens": int(r.numel()),
    }
    return loss / n_total, stats


def train(cfg: dict) -> None:
    torch.set_num_threads(cfg.get("torch_threads", 8))
    torch.manual_seed(cfg["seed"])
    out_dir = Path(cfg["output_dir"])
    ckpt_dir = Path(cfg["checkpoint_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2))

    rollout = load_engine(cfg["model"], cfg["rollout_precision"], cfg["attn_impl"], cfg["device"])
    # The learner loads its own copy: copying the rollout would inherit its (maybe fp16) rounding.
    from transformers import AutoModelForCausalLM
    learner = AutoModelForCausalLM.from_pretrained(cfg["model"], dtype=DTYPES[cfg["learner_precision"]],
                                                   attn_implementation=cfg["attn_impl"]).to(cfg["device"]).train()
    if cfg.get("gradient_checkpointing"):
        learner.gradient_checkpointing_enable()
    opt = torch.optim.AdamW(learner.parameters(), lr=cfg["lr"], betas=(0.9, 0.99), weight_decay=0.0)
    train_set, test_set = split_problems(cfg["n_test"], cfg["split_seed"])
    test_eval = test_set[: cfg["n_eval"]]

    start_step, version = 0, 0
    metrics_path, records_path = out_dir / "metrics.jsonl", out_dir / "rollouts.jsonl.gz"
    ckpt_path = ckpt_dir / "last.pt"
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        learner.load_state_dict(ck["learner"])
        rollout.model.load_state_dict(ck["rollout"])
        opt.load_state_dict(ck["opt"])
        start_step, version = ck["step"], ck["version"]
        _truncate_logs(metrics_path, records_path, start_step)
        print(f"resumed at step {start_step}, version {version}")
    elif metrics_path.exists():
        metrics_path.unlink()
        records_path.unlink(missing_ok=True)

    def log(row: dict) -> None:
        with metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps(row))

    if start_step == 0:
        rate, _ = evaluate(rollout, test_eval, 0.0, cfg["max_new_tokens"])
        log({"step": 0, "version": 0, "test_success": rate})

    P, G, T = cfg["prompts_per_step"], cfg["group_size"], cfg["temperature"]
    for step in range(start_step, cfg["steps"]):
        t0 = time.time()
        rng = random.Random(cfg["seed"] * 1_000_003 + step)
        problems = [p for p in rng.sample(train_set, P) for _ in range(G)]
        seeds = [cfg["seed"] * 1_000_000 + step * 1000 + i for i in range(P * G)]
        prompt_ids = [rollout.chat_prompt_ids(p.prompt) for p in problems]
        records = rollout.generate(prompt_ids, seeds, T, cfg["max_new_tokens"])
        texts = [rollout.tokenizer.decode(r.output_ids, skip_special_tokens=True) for r in records]
        rewards = [arithmetic_reward(t, p.answer) for t, p in zip(texts, problems)]
        adv = group_advantages(rewards, G)
        t_gen = time.time() - t0

        with gzip.open(records_path, "at", encoding="utf-8") as f:
            for p, r, t, rew in zip(problems, records, texts, rewards):
                f.write(json.dumps({"step": step, "version": version, "a": p.a, "b": p.b, "text": t,
                                    "reward": rew, **r.to_dict()}) + "\n")

        # Groups where every sample got the same reward have zero advantage: no gradient, skip them.
        keep = [i for i in range(P * G) if any(rewards[g] != rewards[i] for g in range(i // G * G, i // G * G + G))]
        stats = {"ratio_mean": 1.0, "ratio_var": 0.0, "clip_frac": 0.0, "kl_k3": 0.0, "n_tokens": 0}
        opt.zero_grad(set_to_none=True)
        grad_norm = 0.0
        if keep:
            mb = cfg["micro_batch"]
            all_stats = []
            for j in range(0, len(keep), mb):
                idx = keep[j : j + mb]
                new = sequence_logprobs(learner, [records[i].prompt_ids for i in idx],
                                        [records[i].output_ids for i in idx], T, rollout.pad_id)
                old = [torch.tensor(records[i].logprobs, device=new[0].device) for i in idx]
                loss, s = grpo_loss(new, old, [adv[i] for i in idx], cfg["clip_eps"], P * G)
                loss.backward()
                all_stats.append(s)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(learner.parameters(), cfg["grad_clip"]))
            opt.step()
            n = sum(s["n_tokens"] for s in all_stats)
            stats = {k: sum(s[k] * s["n_tokens"] for s in all_stats) / n for k in ["ratio_mean", "clip_frac", "kl_k3"]}
            # Pooled variance from per-chunk mean and variance.
            stats["ratio_var"] = sum((s["ratio_var"] + (s["ratio_mean"] - stats["ratio_mean"]) ** 2) * s["n_tokens"]
                                     for s in all_stats) / n
            stats["n_tokens"] = n

        row = {"step": step + 1, "version": version, "reward": sum(rewards) / len(rewards),
               "groups_trained": len(keep) // G, "grad_norm": grad_norm, **stats,
               "gen_s": t_gen, "step_s": time.time() - t0}

        if (step + 1) % cfg["sync_every"] == 0:
            patch = make_patch(learner, rollout.model, 100)
            apply_patch(rollout.model, patch)
            version += 1
            row.update({"synced": True, "new_version": version, "patch_mb_fp16": patch_size_mb(patch, 2)})
            if cfg.get("save_synced_versions"):
                torch.save(rollout.model.state_dict(), ckpt_dir / f"rollout_v{version}.pt")
        if (step + 1) % cfg["eval_every"] == 0 or step + 1 == cfg["steps"]:
            row["test_success"], _ = evaluate(rollout, test_eval, 0.0, cfg["max_new_tokens"])
        log(row)

        if cfg.get("checkpoint_every") and (step + 1) % cfg["checkpoint_every"] == 0 and step + 1 < cfg["steps"]:
            torch.save({"learner": learner.state_dict(), "rollout": rollout.model.state_dict(),
                        "opt": opt.state_dict(), "step": step + 1, "version": version}, ckpt_path)

    torch.save(learner.state_dict(), ckpt_dir / "learner_final.pt")
    torch.save(rollout.model.state_dict(), ckpt_dir / "rollout_final.pt")
    ckpt_path.unlink(missing_ok=True)


def _truncate_logs(metrics_path: Path, records_path: Path, step: int) -> None:
    """On resume, drop log lines written after the checkpoint."""
    if metrics_path.exists():
        rows = [l for l in metrics_path.read_text().splitlines() if json.loads(l)["step"] <= step]
        metrics_path.write_text("".join(r + "\n" for r in rows))
    if records_path.exists():
        with gzip.open(records_path, "rt", encoding="utf-8") as f:
            rows = [l for l in f if json.loads(l)["step"] < step]
        with gzip.open(records_path, "wt", encoding="utf-8") as f:
            f.writelines(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", nargs="*", default=[], help="override config values, e.g. steps=3")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    for kv in args.set:
        k, v = kv.split("=", 1)
        cfg[k] = yaml.safe_load(v)
    cfg["config_path"] = args.config
    train(cfg)


if __name__ == "__main__":
    main()
