import gzip
import json

import pytest
import torch

from conftest import tiny_model
from zti.engine.generate import Engine, score_logprobs, weight_hash
from zti.train import grpo


def test_group_advantages():
    adv = grpo.group_advantages([1, 0, 0, 0, 1, 1, 1, 1], group_size=4)
    assert adv[0] > 0 and all(a < 0 for a in adv[1:4])
    assert abs(sum(adv[:4])) < 1e-6
    assert all(a == 0 for a in adv[4:])


@pytest.mark.parametrize("temperature", [0.7, 1.0])
def test_sequence_logprobs_match_engine(engine, prompts, temperature):
    records = engine.generate(prompts, [1, 2, 3, 4], temperature, 8)
    new = grpo.sequence_logprobs(engine.model, [r.prompt_ids for r in records],
                                 [r.output_ids for r in records], temperature, pad_id=0)
    for r, n in zip(records, new):
        assert torch.allclose(n, torch.tensor(r.logprobs), atol=1e-4)
        assert torch.allclose(n, torch.tensor(score_logprobs(engine.model, r.prompt_ids, r.output_ids, temperature)), atol=1e-4)


def test_ratio_is_one_with_same_weights(engine, prompts):
    records = engine.generate(prompts, [1, 2, 3, 4], 1.0, 8)
    new = grpo.sequence_logprobs(engine.model, [r.prompt_ids for r in records], [r.output_ids for r in records], 1.0, 0)
    old = [torch.tensor(r.logprobs) for r in records]
    _, stats = grpo.grpo_loss(new, old, [1.0, -1.0, 0.5, -0.5], 0.2, 4)
    assert abs(stats["ratio_mean"] - 1) < 1e-4 and stats["ratio_var"] < 1e-8
    assert stats["clip_frac"] == 0 and abs(stats["kl_k3"]) < 1e-6


def test_loss_gradient_raises_good_sequence(engine, prompts):
    """One step on a positive advantage raises that sequence's logprob."""
    model = engine.model.train()
    r = engine.generate([prompts[0]], [3], 1.0, 6)[0]
    opt = torch.optim.SGD(model.parameters(), lr=0.5)
    def lp():
        return grpo.sequence_logprobs(model, [r.prompt_ids], [r.output_ids], 1.0, 0)[0].sum().detach()
    before = float(lp())
    loss, _ = grpo.grpo_loss([grpo.sequence_logprobs(model, [r.prompt_ids], [r.output_ids], 1.0, 0)[0]],
                             [torch.tensor(r.logprobs)], [1.0], 0.2, 1)
    loss.backward(); opt.step()
    assert float(lp()) > before


def test_clipping_counts():
    new = [torch.log(torch.tensor([1.5, 1.0, 0.7]))]
    old = [torch.zeros(3)]
    _, stats = grpo.grpo_loss(new, old, [1.0], 0.2, 1)
    assert abs(stats["clip_frac"] - 2 / 3) < 1e-6


def _cfg(tiny_dir, tmp_path, **kw):
    cfg = dict(model=str(tiny_dir), rollout_precision="fp32", learner_precision="fp32", attn_impl="sdpa",
               device="cpu", seed=0, split_seed=0, n_test=20, n_eval=10, steps=4, sync_every=2, eval_every=2,
               prompts_per_step=2, group_size=4, temperature=1.0, max_new_tokens=4, lr=1e-2, clip_eps=0.2,
               grad_clip=1.0, micro_batch=4, torch_threads=2, output_dir=str(tmp_path / "out"),
               checkpoint_dir=str(tmp_path / "ck"), checkpoint_every=0)
    cfg.update(kw)
    return cfg


def _fake_reward(text, answer):
    # The tiny model cannot add, so reward the parity of the reply length to get a learning signal.
    return float(len(text) % 2)


def test_train_loop_syncs_every_n(tiny_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(grpo, "arithmetic_reward", _fake_reward)
    cfg = _cfg(tiny_dir, tmp_path)
    grpo.train(cfg)
    rows = [json.loads(l) for l in (tmp_path / "out" / "metrics.jsonl").read_text().splitlines()]
    assert [r["step"] for r in rows] == [0, 1, 2, 3, 4]
    assert [r["version"] for r in rows[1:]] == [0, 0, 1, 1]
    assert [r.get("synced", False) for r in rows[1:]] == [False, True, False, True]
    assert all("test_success" in r for r in rows if r["step"] in (0, 2, 4))
    # Step 1: the learner has not moved, so the ratio is 1.
    assert abs(rows[1]["ratio_mean"] - 1) < 1e-4
    with gzip.open(tmp_path / "out" / "rollouts.jsonl.gz", "rt") as f:
        recs = [json.loads(l) for l in f]
    assert len(recs) == 4 * 8 and {r["version"] for r in recs} == {0, 1}
    # The rollout always claims the registered hash, even after patches.
    assert len({r["weight_hash"] for r in recs}) == 1
    # Final rollout weights equal final learner weights (last step was a sync).
    learner = torch.load(tmp_path / "ck" / "learner_final.pt")
    rollout = torch.load(tmp_path / "ck" / "rollout_final.pt")
    assert all(torch.equal(learner[k], rollout[k]) for k in rollout)
    assert recs[0]["weight_hash"] == weight_hash(tiny_model(attn_impl="sdpa"))
    assert any(not torch.equal(learner[k], v) for k, v in tiny_model(attn_impl="sdpa").state_dict().items())


def test_resume_matches_uninterrupted(tiny_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(grpo, "arithmetic_reward", _fake_reward)
    full = _cfg(tiny_dir, tmp_path / "a")
    grpo.train(full)

    # Stop after step 2 (checkpoint), then resume to 4.
    part = _cfg(tiny_dir, tmp_path / "b", checkpoint_every=2, steps=4)
    original_save = torch.save
    calls = {"n": 0}
    class Stop(Exception):
        pass
    def save_then_stop(obj, path, *a, **k):
        original_save(obj, path, *a, **k)
        if str(path).endswith("last.pt"):
            raise Stop
    monkeypatch.setattr(grpo.torch, "save", save_then_stop)
    with pytest.raises(Stop):
        grpo.train(part)
    monkeypatch.setattr(grpo.torch, "save", original_save)
    grpo.train(part)

    a = torch.load(tmp_path / "a" / "ck" / "learner_final.pt")
    b = torch.load(tmp_path / "b" / "ck" / "learner_final.pt")
    assert all(torch.allclose(a[k], b[k], atol=1e-6) for k in a)
    rows_a = (tmp_path / "a" / "out" / "metrics.jsonl").read_text().splitlines()
    rows_b = (tmp_path / "b" / "out" / "metrics.jsonl").read_text().splitlines()
    assert [json.loads(r)["step"] for r in rows_b] == [json.loads(r)["step"] for r in rows_a]
    with gzip.open(tmp_path / "b" / "out" / "rollouts.jsonl.gz", "rt") as f:
        assert len(f.readlines()) == 32
