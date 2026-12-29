<div align="center">

<img src="docs/img/banner.svg" alt="zero-trust-inference: catching a GPU server that secretly trains the model it serves" width="100%">

![Python](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/pytorch-2.16-EE4C2C?logo=pytorch&logoColor=white)
![Model](https://img.shields.io/badge/model-Qwen2.5--0.5B--Instruct-6a4ce2)
![Tests](https://img.shields.io/badge/tests-63%20passing-00b894)
![Status](https://img.shields.io/badge/status-preliminary-f2a600)

</div>

<p align="center">
  <img src="docs/img/decode.svg" alt="Animated replay of a real sampled generation, each token shaded by its probability" width="90%">
  <br><sub>A real output from this repo's engine (<code>results/phase1/sample_a.jsonl</code>), replayed token by token. Orange tokens were unlikely picks.</sub>
</p>

---

An inference server is only allowed to **serve** a registered model. In this project's threat
model it cheats: a hidden learner trains the model with **GRPO** on the server's own outputs
and pushes **small weight patches** back to the serving model every *N* steps.

The defender is a **verifier**. It recomputes a random sample of the server's outputs with the
registered weights. The questions are:

1. Can the verifier catch the hidden patches?
2. Can it tell a real patch apart from honest numerical noise (fp16 vs fp32, batch 1 vs 8)?

## 🧭 How it works

<img src="docs/img/arch.svg" alt="System architecture: client, untrusted GPU host with a hidden GRPO side channel, signed log, trusted verifier" width="100%">

The host is untrusted: it serves the model **and** runs a hidden GRPO learner on a copy of every
output (steps 4 to 6). The only things it can't fake are the **Ed25519-signed log** and the
**seed** inside every record. Those let the trusted verifier replay a random sample of records
against the registered weights (step 7).

### Inside the inference engine

<img src="docs/img/engine.svg" alt="Engine internals: batch prep, prefill, KV-cache decode loop with seeded Gumbel sampling, record, Ed25519 signing" width="100%">

The decode loop is written by hand rather than calling `model.generate`. That gives full control
over the three things the verifier needs to reproduce:
- the **KV cache**,
- **left padding with correct position ids**,
- **one seeded CPU RNG per row**, so the noise doesn't depend on batch size or device.

### When the hidden patches land

<img src="docs/img/schedule.svg" alt="Patch schedule for N = 20, 5 and 1 over 60 training steps" width="100%">

Each patch is a full copy of the learner's weights (`make_patch(..., 100)`), applied every
*N* steps. Smaller *N* means fresher weights for the attacker, but more tampered records for
the verifier to find. The question is how sharp that trade-off is.

### How the verifier decides

<img src="docs/img/verifier.svg" alt="Verifier: conformal calibration on honest noise, then audit of signed records with logprob and token checks" width="100%">

| Check | What it measures | Who it catches |
|---|---|---|
| **Logprob check** | mean \|claimed − recomputed\| per-token logprob | a *naive* attacker who reports the patched model's logprobs |
| **Token check** | worst-step gap between the best token and the claimed token, after replaying the seeded Gumbel noise | also a *forger* who reports the registered model's logprobs but serves the patched model's tokens |

## 📊 Results so far (real model, CPU)

> All numbers below come from files in [`results/`](results/). They are **preliminary**
> (single seed, small model, toy task).

### Phase 1: the inference engine is exact

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/kv_cache_dark.svg">
  <img alt="KV cache: 6.6 s with cache vs 57.6 s without, same tokens" src="docs/img/kv_cache_light.svg">
</picture>

| Check ([`results/phase1/summary.json`](results/phase1/summary.json)) | Result |
|---|---|
| Cached vs uncached greedy tokens | ✅ identical (0 differences) |
| Greedy logprobs vs full forward pass | ✅ max error 1.08e-5 (tolerance 1e-4) |
| Sampled logprobs vs full forward pass | ✅ max error 1.76e-5 (tolerance 1e-4) |
| Same seed → same tokens | ✅ |
| Batch 1 vs batch 8 sampling | ✅ 0 rows differ |

### Phase 2: the task leaves room to improve

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/outcomes_dark.svg">
  <img alt="All 200 test problems: 86.0% correct greedy, 67.5% sampled" src="docs/img/outcomes_light.svg">
</picture>

The untrained model gets **86%** of 200 held-out sums right with greedy decoding and
**67.5%** when sampling at T = 0.7
([`results/phase2/baseline_summary.json`](results/phase2/baseline_summary.json)).
Most failures are formatting, not arithmetic. Looking at the tokens shows *why*:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/tokens_dark.svg">
  <img alt="Real answers with each token shaded by probability; failures start with an unlikely first token" src="docs/img/tokens_light.svg">
</picture>

In the sampled run, 80% of failures begin with one unlikely first token (often a bare digit instead of `ANSWER`), against 13% of correct answers.
That is exactly the kind of behaviour GRPO should remove in a few steps, which makes the hidden
training easy to see in the reward curve and, we hope, in the verifier's scores.

## 🗺️ Status

| Phase | What | State |
|---|---|---|
| 1 | Inference engine (KV cache, left padding, seeded Gumbel-max sampling, logprobs, weight hash) + FastAPI server with signed log | ✅ Done |
| 2 | Arithmetic task, strict reward, disjoint train/test split | ✅ Done |
| 3 | GRPO with a separate rollout model and hidden learner | 🟡 Code + tests done, real runs pending |
| 4 | Sparse top-k% weight patches | 🟡 Code + tests done, real runs pending |
| 5 | Honest-noise sweep + verifier (logprob and token checks) | 🟡 Code + tests done, real runs pending |
| 6 | Detection vs N = 1, 5, 20; offline patch-size and sample-rate sweeps | 🟡 Code done, real runs pending |
| 7 | Write-up | ⏳ Planned |

Part B (robot task, speed, INT8 and more) is listed in [`PROJECT.md`](PROJECT.md).

## 🚀 Run it locally (Windows Git Bash, CPU)

```bash
py -3.12 -m venv .venv
source .venv/Scripts/activate
pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install -e .

pytest                                                            # tiny random model, seconds
python experiments/phase1_check.py --config configs/phase1.yaml   # real 0.5B model on CPU
python -m zti.engine.server --config configs/server.yaml          # serves on 127.0.0.1:8000
python experiments/readme_figures.py && python experiments/readme_diagrams.py  # redraw README visuals
```

The server creates its signing key in `keys/` on first start. `keys/` is gitignored; only the
public key (`keys/server_ed25519.pub`) should ever be shared.

## 📁 Layout

```
src/zti/engine/   generate.py (decode loop, sampling, hashing) · server.py (FastAPI + signed log)
src/zti/env/      tasks.py (arithmetic problems, split, evaluation)
src/zti/train/    grpo.py (rollout/learner GRPO with periodic patch sync)
src/zti/attack/   patch.py (top-k% sparse patches)
src/zti/verify/   verifier.py (logprob + token checks, conformal thresholds) · noise.py
experiments/      one script per phase, each driven by a config in configs/
results/          raw outputs and summaries; every README number comes from here
docs/LEARN.md     plain-English notes and interview questions per module
BUGS.md           real bugs found, how they were caught, and the check added
```
