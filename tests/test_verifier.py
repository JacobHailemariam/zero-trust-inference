import math

import pytest
import torch

from conftest import PAD, tiny_model
from zti.engine.generate import Engine, score_logprobs
from zti.verify.verifier import calibrate, logprob_score, score_records, token_score, verify


def patched_engine(scale: float) -> Engine:
    """Serves weights moved away from the registered ones, but claims the registered hash."""
    registered = tiny_model()
    model = tiny_model()
    torch.manual_seed(7)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * scale)
    from zti.engine.generate import weight_hash
    return Engine(model, "fp32", "eager", set(), PAD, claimed_hash=weight_hash(registered))


def forge(records, registered_model):
    """The forger reports logprobs computed under the registered weights for the tokens it sent."""
    for r in records:
        r.logprobs = score_logprobs(registered_model, r.prompt_ids, r.output_ids, r.temperature)
    return records


def test_calibrate_conformal_quantile():
    scores = list(range(1, 101))  # 1..100
    assert calibrate(scores, 0.05) == 96  # ceil(101 * 0.95) = 96th smallest
    assert calibrate(scores, 0.5) == 51
    assert calibrate([1, 2, 3], 0.01) == math.inf


def test_calibrate_false_positive_rate_on_fresh_scores():
    g = torch.Generator().manual_seed(0)
    calib, fresh = torch.rand(2000, generator=g), torch.rand(20000, generator=g)
    t = calibrate(calib.tolist(), 0.05)
    fpr = float((fresh > t).float().mean())
    assert 0.03 < fpr < 0.07


def test_logprob_score():
    assert logprob_score([-1.0, -2.0], [-1.0, -2.0]) == 0
    assert abs(logprob_score([-1.0, -2.0], [-1.5, -2.5]) - 0.5) < 1e-12


def test_token_score_is_zero_for_honest_sample(engine, prompts):
    for temperature in [0, 0.7]:
        records = engine.generate(prompts, [1, 2, 3, 4], temperature, 10)
        scores = score_records(engine.model, records)
        assert all(s["token"] == 0 for s in scores)
        assert all(s["logprob"] < 1e-5 for s in scores)


def test_token_score_positive_for_wrong_token():
    logits = torch.tensor([[3.0, 1.0, 0.0]])
    assert token_score([0], logits, seed=0, temperature=0) == 0
    assert abs(token_score([1], logits, seed=0, temperature=0) - 2.0) < 1e-6


def test_honest_records_pass(engine, prompts):
    records = engine.generate(prompts, [1, 2, 3, 4], 0.7, 10)
    out = verify(records, engine.model, {"logprob": 1e-4, "token": 1e-4, "weight_hash": engine.claimed_hash})
    assert out["n_flagged"] == 0


def test_naive_attacker_caught_by_logprob_check(prompts):
    registered = tiny_model()
    attacker = patched_engine(0.05)
    records = attacker.generate(prompts * 4, list(range(16)), 0.7, 10)
    out = verify(records, registered, {"logprob": 1e-3, "token": math.inf, "weight_hash": attacker.claimed_hash})
    assert out["n_flagged_logprob"] == 16


def test_forger_evades_logprob_check_but_not_token_check(prompts):
    registered = tiny_model()
    attacker = patched_engine(0.05)
    records = forge(attacker.generate(prompts * 4, list(range(16)), 0.7, 10), registered)
    out = verify(records, registered, {"logprob": 1e-3, "token": 1e-3, "weight_hash": attacker.claimed_hash})
    assert out["n_flagged_logprob"] == 0
    assert out["n_flagged_token"] >= 12  # most records have at least one token that does not replay


def test_wrong_claimed_hash_flagged(engine, prompts):
    records = engine.generate(prompts, [1, 2, 3, 4], 0.7, 4)
    out = verify(records, engine.model, {"logprob": 1.0, "token": 1.0, "weight_hash": "0" * 64})
    assert out["n_flagged"] == 4 and all(r["flags"]["hash"] for r in out["records"])


def test_dict_records_work(engine, prompts):
    records = [r.to_dict() for r in engine.generate(prompts, [1, 2, 3, 4], 0.7, 4)]
    assert verify(records, engine.model, {"logprob": 1e-4, "token": 1e-4})["n_flagged"] == 0
