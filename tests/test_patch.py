import torch

from conftest import tiny_model
from zti.attack.patch import apply_patch, make_patch, patch_entries, patch_size_mb
from zti.engine.generate import weight_hash


def moved_pair():
    base, learner = tiny_model(), tiny_model()
    torch.manual_seed(1)
    with torch.no_grad():
        for p in learner.parameters():
            p.add_(torch.randn_like(p) * 1e-3)
    return base, learner


def test_full_patch_reproduces_learner_fp32():
    base, learner = moved_pair()
    apply_patch(base, make_patch(learner, base, 100))
    assert weight_hash(base) == weight_hash(learner)


def test_full_patch_reproduces_learner_in_fp16():
    base, learner = moved_pair()
    base = base.half()
    apply_patch(base, make_patch(learner, base, 100))
    target = dict(learner.half().named_parameters())
    for n, p in base.named_parameters():
        assert torch.equal(p, target[n])


def test_sparse_patch_keeps_top_k_percent():
    base, learner = moved_pair()
    total = sum(p.numel() for p in base.parameters())
    patch = make_patch(learner, base, 1)
    assert abs(patch_entries(patch) - total // 100) <= 2
    # Every kept change is at least as big as every dropped one.
    lp, bp = dict(learner.named_parameters()), dict(base.named_parameters())
    kept, dropped = [], []
    for n in lp:
        d = (lp[n] - bp[n]).abs().flatten().detach()
        m = torch.zeros_like(d, dtype=torch.bool)
        if n in patch:
            m[patch[n][0].long()] = True
        kept.append(d[m]); dropped.append(d[~m])
    assert torch.cat(kept).min() >= torch.cat(dropped).max()


def test_sparse_patch_moves_toward_learner():
    base, learner = moved_pair()
    def dist(a, b):
        return sum(float((p - q).pow(2).sum()) for p, q in zip(a.parameters(), b.parameters()))
    before = dist(base, learner)
    apply_patch(base, make_patch(learner, base, 10))
    after = dist(base, learner)
    assert after < before
    apply_patch(base, make_patch(learner, base, 100))
    assert dist(base, learner) == 0


def test_no_change_gives_empty_sparse_patch():
    a, b = tiny_model(), tiny_model()
    assert patch_entries(make_patch(a, b, 1)) == 0


def test_patch_size():
    base, learner = moved_pair()
    total = sum(p.numel() for p in base.parameters())
    assert patch_size_mb(make_patch(learner, base, 100), 2) == total * 2 / 1e6
    sparse = make_patch(learner, base, 10)
    assert patch_size_mb(sparse, 2) == patch_entries(sparse) * 6 / 1e6
