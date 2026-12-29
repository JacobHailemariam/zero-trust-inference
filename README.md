# zero-trust-inference

An inference server is only allowed to do inference. A hidden machine secretly trains the
model with GRPO on the server's own outputs and pushes small weight patches back every N
steps. Can a verifier catch this by recomputing a sample of the server's outputs, and can it
tell a hidden patch from honest numerical noise?

See `PROJECT.md` for the full spec. Everything here is a work in progress, and all results
will be labelled preliminary until they cover more seeds.

## Status

### Done
- Phase 1: inference engine (KV cache, batching with left padding, reproducible per-row
  Gumbel-max sampling, per-token logprobs, fp32 weight hash) and a FastAPI server with an
  Ed25519-signed request log. Check results: `results/phase1/summary.json`.
- Phase 2: arithmetic task (strict `ANSWER: <n>` format), disjoint train/test split, and
  `reward.py`. Untrained baseline: `results/phase2/baseline_summary.json`.

### In progress
- Phase 3: GRPO with a separate rollout model and learner, synced every N steps.

### Planned (first version, Jan 3)
- Phase 4: sparse top-k% weight patches.
- Phase 5: honest noise (fp16/fp32, batch 1/8) and `verifier.py` (logprob and token checks).
- Phase 6: N = 1, 5, 20 (one seed each); offline sweeps of patch size and sample rate.
- Phase 7: write-up.

Part B (robot task, speed, INT8, and more) is listed in `PROJECT.md`.

## Run it locally (Windows Git Bash, CPU)

```bash
py -3.12 -m venv .venv
source .venv/Scripts/activate
pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install -e .

pytest                                                    # tiny random model, seconds
python experiments/phase1_check.py --config configs/phase1.yaml   # real 0.5B model on CPU
python -m zti.engine.server --config configs/server.yaml          # serves on 127.0.0.1:8000
```

The server creates its signing key in `keys/` on first start. `keys/` is gitignored; only
the public key (`keys/server_ed25519.pub`) should ever be shared.
