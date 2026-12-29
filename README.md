# zero-trust-inference

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.16-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/Transformers-5.27-FFD21E?logo=huggingface&logoColor=black)](https://github.com/huggingface/transformers)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.170-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![CUDA](https://img.shields.io/badge/CUDA-T4-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)

zero-trust-inference asks whether you can catch an inference server that secretly trains the
model it serves. The server runs [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
and is only allowed to do inference. A hidden learner trains a copy with GRPO on the server's
own outputs and patches the served weights every N steps. Every response is logged with its
sampling seed and signed with Ed25519. A verifier replays a random sample of records against
the registered weights and flags any that are off by more than honest numerical noise.

[Core Features](#core-features) ·
[Architecture](#architecture) ·
[Results](#results) ·
[Validation](#correctness-and-validation) ·
[Setup](#setup-and-running) ·
[Future Work](#future-work)

## Core Features

* A hand-written decode loop with a KV cache, left padding, attention masks and correct position
  ids, checked token-for-token against uncached decoding.
* Gumbel-max sampling with one seeded CPU generator per row, so a record's tokens don't depend
  on batch size or device and can be replayed from the seed alone.
* Per-token logprobs, and an fp32 weight hash computed before any precision cast.
* A FastAPI server with an append-only, Ed25519-signed request log. Verifying it needs only the
  public key.
* GRPO from scratch, with a separate rollout model and fp32 learner, group-normalised
  advantages, a clipped importance ratio, and resumable checkpoints.
* Sparse top-k% weight patches that carry learner values, so a 100% patch is exact in the
  target precision.
* A verifier with a logprob check and a token check, with thresholds conformally calibrated on
  honest fp16/fp32 and batch 1/8 runs.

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

The server can change its weights, but it can't change a signed log line or the seed inside
it. That is enough for the verifier to rebuild the exact sampling noise and check each sampled
token against what the registered model would have produced.

The two checks catch different attackers:

| Check | Score | Catches |
| --- | --- | --- |
| Logprob | mean \|claimed − recomputed\| logprob | a naive attacker who reports the patched model's logprobs |
| Token | worst-step gap between the best replayed token and the claimed one | a forger who reports registered logprobs but serves patched tokens |

The threshold for each check is the ⌈(n + 1)(1 − α)⌉-th smallest honest score. This bounds the
false-positive rate on honest servers at α, which is set to 1%.

## Results

Measured on:

* Qwen2.5-0.5B-Instruct, fp32, sdpa attention
* CPU only, Windows 11
* Python 3.12, PyTorch 2.16.0+cpu, Transformers 5.27.1

Every number comes from a file in [`results/`](results/). These results are preliminary: one
seed and a toy task.

| Engine check ([`results/phase1/summary.json`](results/phase1/summary.json)) | Result |
| --- | ---: |
| Cached vs uncached greedy tokens (8 prompts × 32 tokens) | 0 differences |
| Greedy logprobs vs full forward pass, max error | 1.08e-5 |
| Sampled logprobs vs full forward pass, max error | 1.76e-5 |
| Batch 1 vs batch 8 sampled tokens | 0 rows differ |
| Decode without / with KV cache | 57.612 s / 6.647 s (8.67x) |

The task is `a + b`, and the model must reply with exactly `ANSWER: <n>`. Test pairs never
appear in training, in either order.

| Untrained baseline, 200 test problems ([`results/phase2/baseline_summary.json`](results/phase2/baseline_summary.json)) | Correct | Wrong number | Bad format | Success |
| --- | ---: | ---: | ---: | ---: |
| Greedy (T = 0) | 172 | 7 | 21 | 86.0% |
| Sampled (T = 0.7) | 135 | 9 | 56 | 67.5% |

Most failures are formatting, not arithmetic, so GRPO has an easy signal to learn from.

Still to run on the real model:
* GRPO reward for N = 1, 5 and 20
* patch size vs quality lost
* the honest-noise false-positive rate
* detection rate vs N

## Correctness and Validation

The test suite has 63 tests and runs in seconds on a tiny random Qwen2 model. It covers:
* cached vs uncached decoding, and logprobs vs a full forward pass
* seed replay and batch independence
* the weight hash, and the signed log rejecting tampered lines
* the train/test split
* GRPO advantages, clipping, syncing and resuming
* patches in fp32 and fp16
* the verifier against honest servers, naive attackers and forgers

All tests passed on the first run, so I broke the engine on purpose to make sure they could
fail:

| Mutation | Tests that failed |
| --- | ---: |
| Attention mask set to 1 on pad tokens | 4 |
| Decode position ids set to 0 | 4 |
| Prompt position ids not shifted for padding | 0 (expected: RoPE only sees relative position) |

One real bug, duplicate pairs in the test split, was caught by a test and is written up in
[`BUGS.md`](BUGS.md). The logprob tolerance (1e-4) was fixed before the real-model run and was
not loosened.

## Repository Layout

| Path | Purpose |
| --- | --- |
| `src/zti/engine/` | Decode loop, sampling, weight hash, FastAPI server, signed log |
| `src/zti/env/`, `src/zti/reward.py` | Arithmetic task, train/test split, reward |
| `src/zti/train/` | GRPO with a hidden learner and periodic patch sync |
| `src/zti/attack/` | Sparse top-k% weight patches |
| `src/zti/verify/` | Verifier checks, conformal thresholds, honest-noise runs |
| `experiments/`, `configs/` | One script and one config per phase |
| `results/` | Raw outputs and summaries |
| `tests/` | Pytest suite |

## Setup and Running

```bash
py -3.12 -m venv .venv
source .venv/Scripts/activate
pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install -e .
```

Run the tests, the real-model engine check, and the server:

```bash
pytest -q
python experiments/phase1_check.py --config configs/phase1.yaml
python -m zti.engine.server --config configs/server.yaml
```

Run the training and detection experiments:

```bash
bash experiments/run_local.sh grpo patches noise detection
```

The server writes its private key to `keys/`, which is gitignored. Share only
`keys/server_ed25519.pub`.

## Future Work

* Run on a CUDA T4 with an fp16 rollout model, and add CUDA to the honest-noise sweep.
* Add more seeds for N = 1, 5 and 20.
* Add INT8 and test whether the verifier can tell quantization noise from a hidden patch.
* Profile and add one custom CUDA kernel, then compare against Hugging Face and vLLM.
* Add a grid-world robot task and rerun GRPO on it.
