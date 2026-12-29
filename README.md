<div align="center">

<img src="docs/img/banner.svg" alt="zero-trust-inference: catching a GPU server that secretly trains the model it serves" width="100%">

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.16-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/Transformers-5.27-FFD21E?logo=huggingface&logoColor=black)](https://github.com/huggingface/transformers)
[![Model](https://img.shields.io/badge/Qwen2.5-0.5B--Instruct-6a4ce2?logo=huggingface&logoColor=white)](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.170-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![CUDA](https://img.shields.io/badge/CUDA-Colab%20T4%20%28planned%29-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![Ed25519](https://img.shields.io/badge/signing-Ed25519-444444?logo=letsencrypt&logoColor=white)](https://cryptography.io/)
[![Tests](https://img.shields.io/badge/tests-63%20passing-00b894?logo=pytest&logoColor=white)](tests/)
[![Status](https://img.shields.io/badge/results-preliminary-f2a600)](#metrics)

</div>

**zero-trust-inference** tests whether you can trust a GPU inference server that is only
supposed to *serve* a registered model. The threat: the server secretly trains the model with
**GRPO** on its own outputs and pushes **weight patches** into the served copy every *N* steps.
The defence: every response is logged with its sampling seed and signed with **Ed25519**, and a
trusted **verifier** replays a random sample of records against the registered weights.
The verifier's thresholds are **conformally calibrated** on honest numerical noise (fp16 vs
fp32, batch 1 vs 8, sdpa vs eager attention), so honest servers pass and patched ones do not.

[Core Features](#core-features) ·
[Architecture](#architecture) ·
[Metrics](#metrics) ·
[Technical Highlights](#technical-highlights) ·
[Validation](#correctness-and-validation) ·
[Layout](#repository-layout) ·
[Setup](#setup) ·
[Running](#running-it) ·
[Status](#status) ·
[Future Work](#future-work)

<p align="center">
  <img src="docs/img/decode.svg" alt="Animated replay of a real sampled generation, each token shaded by its probability" width="90%">
  <br><sub>A real output from this repo's engine (<code>results/phase1/sample_a.jsonl</code>), replayed token by token. Orange tokens were unlikely picks.</sub>
</p>

## Core Features

* **Hand-written decode loop.** It has its own KV cache, left padding, attention masks and
  `position_ids = cumsum(mask) - 1`. Cached and uncached greedy decoding give identical tokens
  on the real model.
* **Replayable sampling.** Gumbel-max sampling uses one seeded CPU RNG per row. A record's
  tokens don't depend on batch size or device, and anyone holding the seed can replay the exact
  noise.
* **Per-token logprobs** with a recorded contract: temperature-scaled when sampling, raw (T = 1)
  for greedy.
* **Weight fingerprint.** A SHA-256 hash of the fp32 weights, in sorted name order, with tied
  weights counted once. It is computed before any precision cast, so fp16 and fp32 servers
  report the same hash.
* **FastAPI server with an append-only, Ed25519-signed JSONL request log.** Verifying it needs
  only the public key.
* **GRPO from scratch.**
  - A separate rollout model and fp32 learner.
  - Group-normalised advantages and a clipped importance ratio against the rollout's saved
    logprobs.
  - A k3 KL estimate is logged.
  - Checkpoints can be resumed, and a test checks that a resumed run matches an uninterrupted one.
* **Sparse top-k% weight patches** that carry learner *values*, not deltas, so a 100% patch is
  exact in the target precision.
* **A verifier with two checks** (logprob gap and seeded-replay token gap) and conformal
  thresholds at a 1% target false-positive rate.

## Architecture

<img src="docs/img/arch.svg" alt="System architecture: client, untrusted GPU host with a hidden GRPO side channel, signed log, trusted verifier" width="100%">

The host is untrusted. It serves the model **and** runs a hidden GRPO learner on a copy of every
output (steps 4 to 6). It cannot fake the **signed log** or the **seed** inside each record, and
those two things let the verifier replay any record against the registered weights (step 7).

```text
Qwen2.5-0.5B-Instruct checkpoint ──► weight_hash (fp32, sorted names) ──► model registry
                 │
                 ▼
   Engine (zti/engine/generate.py)                     Verifier (zti/verify/)
     batch prep: left pad, mask, position ids            verify Ed25519 signature
     prefill ─► KV-cache decode loop                     sample records at rate s
       logits / T + Gumbel(seed_i, step) ─► argmax       replay with registered weights
     Record {ids, logprobs, seed, T, precision, hash}    logprob gap, token gap  vs τ
                 │                                                ▲
                 ▼                                                │
   FastAPI server ─► Ed25519-signed requests.jsonl ───────────────┘
                 │
                 └──► hidden: rollout buffer ─► reward ─► GRPO learner ─► patch ─► served weights
```

<img src="docs/img/engine.svg" alt="Engine internals: batch prep, prefill, KV-cache decode loop with seeded Gumbel sampling, record, Ed25519 signing" width="100%">

## Metrics

Measured so far on:

* CPU only (no local NVIDIA GPU), Windows 11
* Python 3.12, PyTorch 2.16.0+cpu, Transformers 5.27.1
* Qwen2.5-0.5B-Instruct in fp32, sdpa attention
* Registered weight hash `8bd9c90bed01f399b39851b73d24c168524c4f6cca69fa75cc3bbab30d9b1ea3`

Every number below is read from a file in [`results/`](results/). Results are
**preliminary**: one seed, a small model and a toy task.

| Headline result | Result |
|---|---:|
| Cached vs uncached greedy tokens (8 prompts × 32 tokens) | **0 differences** |
| Sampled logprobs vs full forward pass, max error | **1.76e-5** (tolerance 1e-4) |
| Batch 1 vs batch 8 sampled tokens | **0 rows differ** |
| KV-cache decode speedup | **8.67x** |
| Untrained model, held-out test success (greedy / sampled) | **86.0% / 67.5%** |
| Sampled failures that start with a first token below p = 0.5 | **80%** (vs 13% of correct answers) |

### Phase 1: engine exactness

| Check ([`results/phase1/summary.json`](results/phase1/summary.json)) | Result |
|---|---|
| Cached vs uncached greedy tokens | ✅ identical |
| Greedy logprobs vs full forward pass | ✅ max error 1.08e-5 (tolerance 1e-4) |
| Sampled logprobs vs full forward pass | ✅ max error 1.76e-5 (tolerance 1e-4) |
| Same seed → same tokens | ✅ |
| Batch 1 vs batch 8 sampling | ✅ 0 rows differ |

| Decode, 8 prompts × 32 greedy tokens | Time | Speedup |
|---|---:|---:|
| Without KV cache (full forward each step) | 57.612 s | 1.00x |
| With KV cache | 6.647 s | **8.67x** |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/kv_cache_dark.svg">
  <img alt="KV cache: 6.6 s with cache vs 57.6 s without, same tokens" src="docs/img/kv_cache_light.svg">
</picture>

### Phase 2: untrained baseline on the arithmetic task

The prompt asks for `a + b` and accepts only an exact `ANSWER: <n>` line. Results are on 200
held-out problems whose pairs never appear in training in either order
([`results/phase2/baseline_summary.json`](results/phase2/baseline_summary.json)).

| Decoding | Correct | Wrong number | Bad format | Success |
|---|---:|---:|---:|---:|
| Greedy (T = 0) | 172 | 7 | 21 | **86.0%** |
| Sampled (T = 0.7) | 135 | 9 | 56 | **67.5%** |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/outcomes_dark.svg">
  <img alt="All 200 test problems: 86.0% correct greedy, 67.5% sampled" src="docs/img/outcomes_light.svg">
</picture>

Most failures are formatting, not arithmetic. Shading each token by its probability shows why:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/tokens_dark.svg">
  <img alt="Real answers with each token shaded by probability; failures start with an unlikely first token" src="docs/img/tokens_light.svg">
</picture>

In the sampled run, 80% of failures begin with one unlikely first token (often a bare digit
instead of `ANSWER`), against 13% of correct answers. GRPO should remove this quickly, which
should make the hidden training show up clearly in the reward curve.

### Phases 3 to 6: pending real runs

The code for these phases is written and tested on a tiny random model. Their real-model numbers
will be added here only once they exist in `results/`.

| Result | Source | State |
|---|---|---|
| GRPO reward and test success vs step, N = 1 / 5 / 20 | `results/grpo/n*/metrics.jsonl` | ⏳ pending |
| Patch size vs quality lost, k = 0.1 / 1 / 10 / 100% | `results/phase4/` | ⏳ pending |
| Honest-noise thresholds and held-out false-positive rate | `results/phase5/summary.json` | ⏳ pending |
| Detection rate vs N, naive attacker vs forger | `results/phase6/summary.json` | ⏳ pending |

## Technical Highlights

### Seeded, batch-independent sampling

Each row owns a `torch.Generator` seeded from its request seed, and each decode step draws one
fp32 Gumbel vector on the CPU. The token is `argmax(logits / T + g)`. Because the noise depends
only on `(seed, step)`, a row samples the same token whether it ran alone or in a batch of 8.
The verifier can rebuild the exact noise without trusting the server.

### Hidden-training schedule

<img src="docs/img/schedule.svg" alt="Patch schedule for N = 20, 5 and 1 over 60 training steps" width="100%">

Rollout step *t* is served by version `floor(t / N)`. The learner is a **separate fp32 load**,
not a deep copy of a possibly fp16 rollout, so it never inherits rounding. Each sync applies a
100% patch, and groups with zero advantage are skipped.

### Sparse patches

`make_patch(learner, rollout, k)` keeps the global top-k% of weights by `|learner − rollout|` and
stores the learner's **values** with int32 indices. Applying values instead of deltas makes the
100% patch reproduce the learner exactly in the target precision, which a test checks for both
fp32 and fp16.

### The verifier

<img src="docs/img/verifier.svg" alt="Verifier: conformal calibration on honest noise, then audit of signed records with logprob and token checks" width="100%">

| Check | Score | Catches |
|---|---|---|
| **Logprob** | mean \|claimed − recomputed\| per-token logprob | a *naive* attacker who reports the patched model's logprobs |
| **Token** | max over steps of (best replayed score − claimed token's score), with z = log_softmax(logits / T) + g(seed, t) | also a *forger* who reports registered logprobs but serves patched tokens |

The threshold τ is the ⌈(n + 1)(1 − α)⌉-th smallest honest score. If honest scores are
exchangeable, this bounds the false-positive rate on new honest runs by α. When both checks are
combined, each one gets α/2.

## Correctness and Validation

The suite passes **63 Python tests** on a tiny random Qwen2 model in a few seconds. They cover:

* cached vs uncached decoding, both greedy and sampled
* saved logprobs vs a full forward pass, and the recorded logprob mode
* same seed → same tokens, different seed → different tokens, rows independent of batch
* Gumbel replay from the seed, stop tokens, and the record's JSON round-trip
* the weight hash changing when one weight changes, and being fp32-based in any precision
* the signed log: valid lines verify, tampered lines and wrong public keys fail, bad requests
  are rejected
* the task split: no train/test overlap in either order, deterministic
* GRPO: advantages, ratio = 1 with equal weights, the gradient raising good sequences, clipping
  counts, syncing every N, and resume matching an uninterrupted run
* patches: a 100% patch exact in fp32 and fp16, top-k% selection, and an empty patch when
  nothing changed
* the verifier: the conformal quantile, false-positive rate on fresh scores, honest records
  passing, a naive attacker caught, a forger caught by the token check only, and a wrong
  claimed hash flagged

Every test passed on its first run, so I checked the tests themselves by **breaking the engine
on purpose**:

| Mutation | Tests that failed |
|---|---|
| Attention mask set to 1 on pad tokens | 4 |
| Decode-step position ids set to 0 | 4 |
| Prompt position ids not shifted for padding | 0, as expected: RoPE depends only on relative position, so a constant shift per row changes only rounding |

One real bug was found and logged in [`BUGS.md`](BUGS.md): the test split could contain both
orders of the same pair. A test caught it, the split was fixed, and the baseline was rerun on
the fixed split. The logprob tolerance (1e-4) was set in the config before the real-model run
and was never loosened.

## Repository Layout

| Path | Purpose |
|---|---|
| `src/zti/engine/` | `generate.py`: decode loop, sampling, logprobs, weight hash · `server.py`: FastAPI and the signed log |
| `src/zti/env/` | `tasks.py`: arithmetic problems, disjoint split, evaluation |
| `src/zti/reward.py` | strict-format arithmetic reward |
| `src/zti/train/` | `grpo.py`: rollout/learner GRPO with periodic patch sync and resumable checkpoints |
| `src/zti/attack/` | `patch.py`: top-k% sparse patches |
| `src/zti/verify/` | `verifier.py`: two checks and conformal thresholds · `noise.py`: honest-noise runs |
| `experiments/` | one script per phase, each driven by a YAML config, plus the README figure scripts |
| `configs/` | every experiment's config and seed |
| `results/` | raw outputs and summaries; every README number comes from here |
| `tests/` | the pytest suite (a tiny random model, CPU only) |
| `docs/LEARN.md` | plain-English notes per module, with interview questions and answers |
| `BUGS.md` | real bugs: what looked right, what was wrong, how it was found, the check added |

## Setup

The local environment is Windows 11 with Git Bash and Python 3.12, CPU only. GPU runs are
planned on a free Colab T4, which has no bf16, so they will use fp32 or fp16.

```bash
py -3.12 -m venv .venv
source .venv/Scripts/activate
pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install -e .
```

All versions are pinned in `requirements.txt`. The first run downloads the model and tokenizer
into the Hugging Face cache.

## Running It

```bash
pytest -q                                                          # 63 tests, a few seconds
python experiments/phase1_check.py --config configs/phase1.yaml    # engine checks on the real model
python experiments/phase2_baseline.py --config configs/phase2_baseline.yaml
python -m zti.engine.server --config configs/server.yaml           # serves on 127.0.0.1:8000
```

Talk to the server:

```bash
curl http://127.0.0.1:8000/registered-hash
curl -X POST http://127.0.0.1:8000/generate -H "Content-Type: application/json" \
  -d '{"prompt_ids": [[3838, 374, 220, 17, 488, 220, 18, 30]], "seeds": [0], "temperature": 0.7, "max_new_tokens": 16}'
```

The server creates its signing key in `keys/` on first start. `keys/` is gitignored; only the
public key (`keys/server_ed25519.pub`) should ever be shared.

Run the heavy phases one after another (GRPO, patches, honest noise, detection):

```bash
bash experiments/run_local.sh grpo patches noise detection
```

Redraw every README figure from `results/`:

```bash
python experiments/readme_figures.py && python experiments/readme_diagrams.py
```

## Status

| Phase | What | State |
|---|---|---|
| 1 | Inference engine and signed FastAPI server | ✅ Done, real-model checks pass |
| 2 | Arithmetic task, strict reward, disjoint split | ✅ Done, baseline measured |
| 3 | GRPO with separate rollout model and hidden learner | 🟡 Code and tests done, real runs pending |
| 4 | Sparse top-k% weight patches | 🟡 Code and tests done, real runs pending |
| 5 | Honest-noise sweep and verifier | 🟡 Code and tests done, real runs pending |
| 6 | Detection vs N = 1 / 5 / 20; offline patch-size and sample-rate sweeps | 🟡 Code done, real runs pending |
| 7 | Write-up | ⏳ Planned |

## What I Learned

* How to write an LLM decode loop by hand: KV caching, left padding, attention masks, and why
  RoPE makes some position-id bugs invisible to tests.
* How to make sampling reproducible across batch sizes and devices with per-row seeded noise,
  and why that is what makes outputs auditable.
* How GRPO works in practice: group-normalised advantages, importance ratios against saved
  rollout logprobs, clipping, and keeping the rollout model and learner apart.
* How to calibrate a detector with conformal prediction so that its false-positive rate on
  honest servers is controlled, not guessed.
* How to test tests: mutation checks, and why a suite that passes first time still needs to be
  shown that it can fail.

## Future Work

* **GPU runs on a Colab T4.** Run the fp16 rollout model with CUDA, and add CUDA to the
  honest-noise sweep.
* **More seeds** for N = 1 / 5 / 20, with the spread reported, not just the mean.
* **Speed.** INT8, continuous batching and **one custom CUDA kernel**, profiled first. Report
  tokens/s, p50/p99 latency and memory against Hugging Face and vLLM.
* **INT8 vs tampering.** Can the verifier tell honest quantization noise from a hidden patch?
* **Robot task.** A grid-world robot task, with GRPO rerun on it.
* **Agent-level monitoring.** MCP tool-use attacks, a RAG-based monitor for long histories, and
  a small world model that blocks unsafe actions (see [`PROJECT.md`](PROJECT.md), Part B).
