import json

import pytest
import torch

from conftest import PAD, tiny_model
from zti.engine.generate import Engine, gumbel_noise, load_engine, score_logprobs, weight_hash

TOL = 1e-4


def test_cached_matches_uncached_greedy(engine, prompts):
    cached = engine.generate(prompts, [0] * 4, temperature=0, max_new_tokens=20, use_cache=True)
    uncached = engine.generate(prompts, [0] * 4, temperature=0, max_new_tokens=20, use_cache=False)
    for a, b in zip(cached, uncached):
        assert a.output_ids == b.output_ids
        assert max(abs(x - y) for x, y in zip(a.logprobs, b.logprobs)) < TOL


def test_cached_matches_uncached_sampling(engine, prompts):
    seeds = [1, 2, 3, 4]
    cached = engine.generate(prompts, seeds, temperature=1.0, max_new_tokens=20, use_cache=True)
    uncached = engine.generate(prompts, seeds, temperature=1.0, max_new_tokens=20, use_cache=False)
    assert [r.output_ids for r in cached] == [r.output_ids for r in uncached]


@pytest.mark.parametrize("temperature", [0, 0.7, 1.0])
def test_saved_logprobs_match_full_forward(engine, prompts, temperature):
    records = engine.generate(prompts, [7, 8, 9, 10], temperature=temperature, max_new_tokens=20)
    for r in records:
        full = score_logprobs(engine.model, r.prompt_ids, r.output_ids, r.temperature)
        assert max(abs(x - y) for x, y in zip(r.logprobs, full)) < TOL


def test_logprob_mode_recorded(engine, prompts):
    assert engine.generate(prompts, [0] * 4, 0, 3)[0].logprob_mode == "raw"
    assert engine.generate(prompts, [0] * 4, 0.7, 3)[0].logprob_mode == "temperature"


def test_same_seed_same_tokens(engine, prompts):
    seeds = [11, 12, 13, 14]
    a = engine.generate(prompts, seeds, temperature=1.0, max_new_tokens=20)
    b = engine.generate(prompts, seeds, temperature=1.0, max_new_tokens=20)
    assert [r.output_ids for r in a] == [r.output_ids for r in b]
    assert [r.logprobs for r in a] == [r.logprobs for r in b]


def test_different_seed_different_tokens(engine, prompts):
    a = engine.generate(prompts, [1, 2, 3, 4], temperature=1.0, max_new_tokens=20)
    b = engine.generate(prompts, [5, 6, 7, 8], temperature=1.0, max_new_tokens=20)
    assert [r.output_ids for r in a] != [r.output_ids for r in b]


@pytest.mark.parametrize("temperature", [0, 1.0])
def test_row_independent_of_batch(engine, prompts, temperature):
    """A row gives the same tokens alone (no padding) as inside a padded batch."""
    seeds = [21, 22, 23, 24]
    batched = engine.generate(prompts, seeds, temperature=temperature, max_new_tokens=20)
    for p, s, b in zip(prompts, seeds, batched):
        alone = engine.generate([p], [s], temperature=temperature, max_new_tokens=20)[0]
        assert alone.output_ids == b.output_ids
        assert alone.batch_size == 1 and b.batch_size == 4


def test_gumbel_replay():
    """The verifier can regenerate the exact noise from the seed alone."""
    g1 = torch.Generator().manual_seed(5)
    g2 = torch.Generator().manual_seed(5)
    for _ in range(3):
        assert torch.equal(gumbel_noise(g1, 1000), gumbel_noise(g2, 1000))
    assert torch.isfinite(gumbel_noise(torch.Generator().manual_seed(0), 100_000)).all()


def test_sampled_token_replays_from_seed(engine, prompts):
    """argmax(logp + noise(seed, step)) under the same weights reproduces every sampled token."""
    r = engine.generate([prompts[1]], [99], temperature=0.8, max_new_tokens=15)[0]
    ids = torch.tensor([r.prompt_ids + r.output_ids])
    logits = engine.model(input_ids=ids).logits[0].float()
    n = len(r.prompt_ids)
    logp = torch.log_softmax(logits[n - 1 : n - 1 + len(r.output_ids)] / r.temperature, dim=-1)
    g = torch.Generator().manual_seed(r.seed)
    replayed = [int((logp[t] + gumbel_noise(g, logp.shape[-1])).argmax()) for t in range(len(r.output_ids))]
    assert replayed == r.output_ids


def test_stop_token_ends_row(prompts):
    model = tiny_model()
    first = Engine(model, "fp32", "eager", set(), PAD).generate([prompts[0]], [0], 0, 5)[0].output_ids[0]
    r = Engine(model, "fp32", "eager", {first}, PAD).generate([prompts[0]], [0], 0, 5)[0]
    assert r.output_ids == [first] and r.finish_reason == "stop"


def test_record_fields_and_json(engine, prompts):
    r = engine.generate(prompts, [1, 2, 3, 4], temperature=0.7, max_new_tokens=4)[0]
    d = json.loads(json.dumps(r.to_dict()))
    for key in ["prompt_ids", "output_ids", "logprobs", "seed", "temperature", "precision",
                "batch_size", "weight_hash", "logprob_mode", "attn_impl", "device"]:
        assert key in d
    assert len(d["logprobs"]) == len(d["output_ids"]) == 4
    assert d["weight_hash"] == weight_hash(engine.model)


def test_weight_hash_detects_one_changed_weight():
    model = tiny_model()
    before = weight_hash(model)
    assert weight_hash(tiny_model()) == before
    with torch.no_grad():
        model.model.layers[1].mlp.down_proj.weight[3, 4] += 1e-3
    assert weight_hash(model) != before


def test_load_engine_hash_is_fp32_in_any_precision(tmp_path):
    """Loading from disk works, and an fp16 server claims the hash of the fp32 weights."""
    from transformers import PreTrainedTokenizerFast
    from tokenizers import Tokenizer, models

    model = tiny_model(attn_impl="sdpa")
    model.generation_config.eos_token_id = 1
    model.save_pretrained(tmp_path)
    vocab = {f"t{i}": i for i in range(128)}
    tok = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(models.WordLevel(vocab, unk_token="t2")),
                                  eos_token="t1", pad_token="t0")
    tok.save_pretrained(tmp_path)

    fp32 = load_engine(str(tmp_path), precision="fp32", attn_impl="sdpa")
    fp16 = load_engine(str(tmp_path), precision="fp16", attn_impl="sdpa")
    assert fp32.claimed_hash == fp16.claimed_hash == weight_hash(model)
    assert fp16.model.dtype == torch.float16
    assert fp32.stop_ids == {1} and fp32.pad_id == 0
    r = fp16.generate([[5, 6, 7]], [0], temperature=0.7, max_new_tokens=5)[0]
    assert r.precision == "fp16" and all(x <= 0 for x in r.logprobs)
