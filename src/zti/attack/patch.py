"""Sparse weight patches: the hidden machine's way of updating the rollout model.

A patch keeps the k% of weights where learner and rollout differ the most (one global
threshold over all parameters). It carries the learner's *values* at those positions, not
the differences, so applying a 100% patch makes the rollout equal to the learner cast to the
rollout's precision, with no rounding from adding deltas.
"""

from __future__ import annotations

import torch

INDEX_BYTES = 4  # int32 flat indices


@torch.no_grad()
def make_patch(learner: torch.nn.Module, rollout: torch.nn.Module, k_percent: float) -> dict:
    """{name: (flat int32 indices or None for dense, values in fp32)}."""
    lp = dict(learner.named_parameters())
    rp = dict(rollout.named_parameters())
    if k_percent >= 100:
        return {n: (None, lp[n].detach().float().cpu().clone()) for n in sorted(lp)}

    deltas = {n: (lp[n].detach().float().cpu() - rp[n].detach().float().cpu()).abs().flatten() for n in sorted(lp)}
    total = sum(d.numel() for d in deltas.values())
    keep = max(1, int(round(total * k_percent / 100)))
    threshold = _kth_largest(torch.cat(list(deltas.values())), keep)

    # Ties at the threshold can keep a few extra entries. Unchanged weights are never sent.
    patch = {}
    for n, d in deltas.items():
        idx = torch.nonzero((d >= threshold) & (d > 0)).flatten()
        if idx.numel():
            patch[n] = (idx.to(torch.int32), lp[n].detach().float().cpu().flatten()[idx].clone())
    return patch


def _kth_largest(x: torch.Tensor, k: int) -> float:
    # topk on hundreds of millions of values is slow; kthvalue of the negation is the same thing.
    return float(-torch.kthvalue(-x, k).values)


@torch.no_grad()
def apply_patch(model: torch.nn.Module, patch: dict) -> None:
    """Write the patch's values into model, cast to the model's own dtype."""
    params = dict(model.named_parameters())
    for n, (idx, values) in patch.items():
        p = params[n]
        if idx is None:
            p.copy_(values.view_as(p).to(p.dtype))
        else:
            flat = p.view(-1)
            flat[idx.long().to(p.device)] = values.to(device=p.device, dtype=p.dtype)


def patch_entries(patch: dict) -> int:
    return sum(v.numel() for _, v in patch.values())


def patch_size_mb(patch: dict, value_bytes: int = 2) -> float:
    """Size on the wire: values in the target precision (2 bytes for fp16) plus int32 indices if sparse."""
    total = 0
    for idx, v in patch.values():
        total += v.numel() * value_bytes + (0 if idx is None else idx.numel() * INDEX_BYTES)
    return total / 1e6
