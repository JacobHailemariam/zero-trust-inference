<div align="center">

<img src="docs/img/banner.svg" alt="zero-trust-inference: catching a GPU server that secretly trains the model it serves" width="100%">

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.16-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/Transformers-5.27-FFD21E?logo=huggingface&logoColor=black)](https://github.com/huggingface/transformers)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.170-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![CUDA](https://img.shields.io/badge/CUDA-Colab%20T4%20%28planned%29-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![Tests](https://img.shields.io/badge/tests-63%20passing-00b894?logo=pytest&logoColor=white)](tests/)

</div>

An inference server is only allowed to **serve** a registered model. Here it cheats: a hidden
learner trains the model with **GRPO** on the server's own outputs and patches the served
weights every *N* steps. Every response is logged with its sampling seed and signed with
**Ed25519**, and a **verifier** replays a random sample against the registered weights. Its
thresholds are calibrated on honest noise (fp16/fp32, batch 1/8), so honest servers pass.

[Architecture](#architecture) · [Results](#results) · [Validation](#validation) ·
[Setup](#setup) · [Status](#status)

<p align="center">
  <img src="docs/img/decode.svg" alt="Animated replay of a real sampled generation, each token shaded by its probability" width="90%">
  <br><sub>A real output from the engine (<code>results/phase1/sample_a.jsonl</code>), token by token. Orange = unlikely pick.</sub>
</p>

## Architecture

```text
                         users
                           |  prompts
                           v
+------------------- untrusted inference server -------------------+
|                                                                  |
|   rollout model  ----- outputs + rewards ----->  hidden learner  |
|   (serves requests)                              (GRPO, fp32)    |
|         ^                                              |         |
|         +-------- weight patch every N steps ----------+         |
|                                                                  |
+------------------------------------------------------------------+
          |  tokens + logprobs + seed
          v
   Ed25519-signed request log  (append-only)
          |
          v
+------------------------ trusted verifier ------------------------+
|                                                                  |
|   replay a random sample with the registered weights             |
|   and the Gumbel noise rebuilt from each record's seed           |
|         |                                                        |
|         v                                                        |
|   logprob gap or token gap above the honest-noise threshold?     |
|         yes -> flag        no -> pass                            |
|                                                                  |
+------------------------------------------------------------------+
```

```mermaid
sequenceDiagram
    autonumber
    participant R as Rollout model (served)
    participant L as Hidden learner
    participant V as Verifier
    loop every training step
        R->>L: G sampled answers per prompt + logprobs
        L->>L: group-normalised advantages,<br/>clipped GRPO update
    end
    L-->>R: every N steps: weight patch
    Note over R: served weights ≠ registered weights
    R->>V: signed records (tokens, logprobs, seed)
    V->>V: replay the Gumbel noise from the seed,<br/>recompute logprobs with registered weights
    V-->>V: logprob gap or token mismatch → flag
```

The engine is a hand-written decode loop, so every record can be replayed exactly:

```text
POST /generate {prompt_ids, seeds, temperature}
        |
        v
batch prep: left padding, attention mask, position_ids = cumsum(mask) - 1
        |
        v
prefill (fills the KV cache)
        |
        v
decode loop, one token per step
  |-- z = logits / T
  |-- token = argmax(z + Gumbel noise)    noise from a per-row CPU generator seeded by the request
  |-- logprob = log_softmax(z)[token]
  `-- until stop token or max_new_tokens
        |
        v
Record {output_ids, logprobs, seed, T, precision, batch_size, weight_hash}
        |
        v
Ed25519 signature -> append to requests.jsonl
```

The verifier has two checks:

| Check | Score | Catches |
|---|---|---|
| **Logprob** | mean \|claimed − recomputed\| logprob | a naive attacker who reports the patched model's logprobs |
| **Token** | worst-step gap between the best replayed token and the claimed one | also a forger who reports registered logprobs but serves patched tokens |

## Results

Real model (Qwen2.5-0.5B-Instruct, fp32, CPU). Every number comes from [`results/`](results/).
These results are preliminary: one seed and a toy task.

| Result | Value |
|---|---:|
| Cached vs uncached greedy tokens | **0 differences** |
| Logprobs vs full forward pass, max error | **1.76e-5** (tolerance 1e-4) |
| Batch 1 vs batch 8 sampled tokens | **0 rows differ** |
| KV-cache decode speedup (57.6 s → 6.6 s) | **8.67x** |
| Untrained test success, greedy / sampled | **86.0% / 67.5%** |

Most failures are formatting, not arithmetic. In the sampled run, 80% of failures start with an
unlikely first token, compared with 13% of correct answers. That is exactly what GRPO should fix:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/tokens_dark.svg">
  <img alt="Real answers with each token shaded by probability; failures start with an unlikely first token" src="docs/img/tokens_light.svg">
</picture>

**Pending real runs:** GRPO reward for N = 1 / 5 / 20, patch size vs quality, honest-noise
false-positive rate, and detection rate vs N.

## Validation

* **63 tests** on a tiny random model. They cover cached vs uncached decoding, logprobs vs a full
  forward pass, seed replay, batch independence, the weight hash, the signed log and tampering,
  the train/test split, GRPO, patches and the verifier.
* **Mutation checks:** breaking the attention mask fails 4 tests, and breaking decode position
  ids fails 4.
* **Bugs:** one real bug, a duplicate pair in the test split, was caught by a test and logged in
  [`BUGS.md`](BUGS.md).

## Setup

```bash
py -3.12 -m venv .venv && source .venv/Scripts/activate
pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt && pip install -e .

pytest -q                                                          # 63 tests, seconds
python experiments/phase1_check.py --config configs/phase1.yaml    # real-model engine checks
python -m zti.engine.server --config configs/server.yaml           # 127.0.0.1:8000
bash experiments/run_local.sh grpo patches noise detection         # heavy runs
```

## Status

| Phase | What | State |
|---|---|---|
| 1–2 | Engine, signed server, arithmetic task, baseline | ✅ Done |
| 3–6 | GRPO, patches, verifier, detection | 🟡 Code and tests done, real runs pending |
| 7 | Write-up | ⏳ Planned |

**Next:** GPU runs on a Colab T4, more seeds, then INT8 and a custom CUDA kernel (see
[`PROJECT.md`](PROJECT.md), Part B).
