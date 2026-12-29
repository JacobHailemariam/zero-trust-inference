"""Verifier: recompute sampled records under the registered weights and score how far they are off.

Two checks per record:
- logprob score: mean |claimed logprob - recomputed logprob| over the output tokens. Catches a
  server that serves other weights and reports the logprobs it really got (the naive attacker).
- token score: replay the record's sampling noise from its seed. At each step, how far is the
  claimed token below the best token under the registered weights:
      z = log_softmax(logits / T) + gumbel(seed, step);   margin_t = max(z) - z[claimed]
  The score is the largest margin. It is 0 when every token replays exactly. A forger can
  report logprobs from the registered weights, but it cannot change which tokens it sent.

Thresholds come from honest runs (`calibrate`), so honest numerical noise (fp16, batching,
attention kernels) passes at the target false positive rate.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from zti.engine.generate import gumbel_noise


def calibrate(honest_scores, target_false_positive_rate: float) -> float:
    """Conformal threshold: the ceil((n+1)(1-a))-th smallest honest score.

    Flag a record when its score is strictly above the threshold. If honest scores are
    exchangeable with future honest scores, the false positive rate is at most a.
    """
    scores = sorted(float(s) for s in honest_scores)
    n = len(scores)
    k = math.ceil((n + 1) * (1 - target_false_positive_rate))
    if k > n:
        return float("inf")  # too few honest scores for this target
    return scores[k - 1]


def logprob_score(claimed_logprobs, recomputed_logprobs) -> float:
    claimed = torch.as_tensor(claimed_logprobs, dtype=torch.float64)
    recomputed = torch.as_tensor(recomputed_logprobs, dtype=torch.float64)
    return float((claimed - recomputed).abs().mean())


def token_score(output_ids, recomputed_logits, seed, temperature) -> float:
    """Largest replay margin over the output. recomputed_logits: [len(output_ids), vocab]."""
    logits = torch.as_tensor(recomputed_logits).float()
    target = torch.as_tensor(output_ids, dtype=torch.long, device=logits.device)
    if temperature == 0:
        z = F.log_softmax(logits, dim=-1)
    else:
        z = F.log_softmax(logits / temperature, dim=-1)
        g = torch.Generator(device="cpu").manual_seed(int(seed))
        z = z + torch.stack([gumbel_noise(g, z.shape[-1]) for _ in range(len(target))]).to(z.device)
    margins = z.max(dim=-1).values - z.gather(-1, target[:, None]).squeeze(-1)
    return float(margins.max())


def _get(r, key):
    return r[key] if isinstance(r, dict) else getattr(r, key)


@torch.no_grad()
def recompute(model, records, batch_size: int = 16):
    """Yield (record, recomputed logprobs, recomputed logits) under model, one forward per batch.

    Logits are float32 [len(output), vocab] for output positions only. The logprob mode follows
    the record: temperature-scaled for T > 0, raw for greedy.
    """
    device = next(model.parameters()).device
    for i in range(0, len(records), batch_size):
        chunk = records[i : i + batch_size]
        seqs = [_get(r, "prompt_ids") + _get(r, "output_ids") for r in chunk]
        width = max(len(s) for s in seqs)
        ids = torch.zeros((len(seqs), width), dtype=torch.long)
        mask = torch.zeros((len(seqs), width), dtype=torch.long)
        for j, s in enumerate(seqs):
            ids[j, : len(s)] = torch.tensor(s)
            mask[j, : len(s)] = 1
        hidden = model.model(input_ids=ids.to(device), attention_mask=mask.to(device)).last_hidden_state
        for j, r in enumerate(chunk):
            n_prompt, n_out = len(_get(r, "prompt_ids")), len(_get(r, "output_ids"))
            logits = model.lm_head(hidden[j, n_prompt - 1 : n_prompt - 1 + n_out]).float()
            t = _get(r, "temperature")
            logp = F.log_softmax(logits / t if t > 0 else logits, dim=-1)
            target = torch.tensor(_get(r, "output_ids"), device=logp.device)
            yield r, logp.gather(-1, target[:, None]).squeeze(-1).cpu(), logits.cpu()


def score_records(model, records, batch_size: int = 16) -> list[dict]:
    """Both scores for every record under model."""
    out = []
    for r, lp, logits in recompute(model, records, batch_size):
        out.append({
            "logprob": logprob_score(_get(r, "logprobs"), lp),
            "token": token_score(_get(r, "output_ids"), logits, _get(r, "seed"), _get(r, "temperature")),
        })
    return out


def verify(records, registered_model, thresholds) -> dict:
    """Check records against the registered model.

    registered_model: the model with the registered weights (in the verifier's precision).
    thresholds: {"logprob": float, "token": float, "weight_hash": registered hash or None}.
    A record is flagged if it claims another hash, or either score is above its threshold.
    """
    scores = score_records(registered_model, records)
    registered_hash = thresholds.get("weight_hash")
    per_record = []
    for r, s in zip(records, scores):
        flags = {
            "hash": registered_hash is not None and _get(r, "weight_hash") != registered_hash,
            "logprob": s["logprob"] > thresholds["logprob"],
            "token": s["token"] > thresholds["token"],
        }
        per_record.append({**s, "flags": flags, "flagged": any(flags.values())})
    n_flagged = sum(p["flagged"] for p in per_record)
    return {
        "n": len(records),
        "n_flagged": n_flagged,
        "flag_rate": n_flagged / max(1, len(records)),
        "n_flagged_logprob": sum(p["flags"]["logprob"] for p in per_record),
        "n_flagged_token": sum(p["flags"]["token"] for p in per_record),
        "records": per_record,
    }
