# Zero-Trust GPU Inference Engine for Self-Improving LLM Agents

Repo name: `zero-trust-inference`

## The question

An LLM agent runs on an inference server that is only allowed to do inference.
A hidden machine secretly trains the model with GRPO using the server's own
outputs, then pushes small weight patches back every N steps.

1. How reliably can a verifier catch this by recomputing sampled outputs?
2. What does the developer lose by pushing weights less often?
3. Can the verifier tell a hidden patch from honest noise (fp16, batching, INT8)?

The main result is one figure: reward and detection rate for N = 1, 5 and 20.

## Current scope: first working version by Jan 3

This replaces Part A where they conflict. Part A below stays as the full plan.

- Arithmetic only. The robot task moves to Part B.
- Skip the TRL comparison for now.
- One seed each for N = 1, 5 and 20. Label all results as preliminary.
- Run the patch size and sample rate sweeps offline on saved records.
- Verifier: logprob check and token check, calibrated on honest fp16/fp32 and batch 1/8 runs.
- README gets a "Done / In progress / Planned" section.

## Rules

- Work on one phase at a time and commit locally at the end of each phase. Keep going to the
  next phase without waiting for review.
- Explain what you are changing and why before you change it.
- Never invent a number. Every number in the README must come from a file in `results/`.
- If a result is bad or negative, report it as it is.
- Every experiment has a config file and a seed, and saves its raw output.
- Log every real bug in `BUGS.md`: what looked right, what was wrong, how it was found,
  and what check was added.
- After each module, add a short plain-English section to `docs/LEARN.md`: what it does,
  why it is built that way, and 5 interview questions with answers. I will study this later.
- Ask me before creating a public repo, pushing, or spending any money.
- Keep it simple. No feature that is not in this file.

## Hardware

- First run `nvidia-smi` and tell me what I have.
- With no NVIDIA GPU, or under 12 GB of VRAM, training runs on a free Colab T4. Everything else
  should still run locally on tiny settings.
- Make `notebooks/colab.ipynb`, which clones the repo and runs each script. Save checkpoints
  to Google Drive so a disconnect does not lose the run.
- The T4 has no native bf16. Use fp32 or fp16 there.
- My laptop is Windows with Git Bash. Commands must work there.

## Stack

Python, PyTorch, Hugging Face transformers, TRL (sanity check only), FastAPI, pytest,
matplotlib. Model: `Qwen/Qwen2.5-0.5B-Instruct`. Pin all versions.

## Layout

```text
zero-trust-inference/
  configs/
  src/zti/
    env/robot.py          # grid simulator
    env/tasks.py          # arithmetic task, robot task, prompts, parsing
    reward.py             # reward functions
    engine/generate.py    # KV cache, batching, sampling, logprobs
    engine/server.py      # FastAPI server and signed request logs
    train/grpo.py         # learner and rollout model, sync every N steps
    attack/patch.py       # sparse weight patches
    verify/verifier.py    # calibration and checks
    verify/noise.py       # honest noise measurement
  experiments/
  tests/
  results/
  notebooks/colab.ipynb
  docs/LEARN.md
  README.md  BUGS.md
```

---

# PART A: full plan (first version by Jan 3 uses the smaller scope above)

## Phase 1: Inference engine

- Load the model and generate with a KV cache and batching (left padding, correct
  attention masks and position ids).
- For each output save: prompt ids, output ids, per-token logprob, sampling seed,
  temperature, precision, batch size and the claimed weight hash.
- Sampling must be reproducible: same seed and settings give the same tokens.
- Wrap it in a small FastAPI server with `/generate` and `/registered-hash`.

**Done when:** cached generation matches uncached generation under greedy decoding in fp32,
and saved logprobs match a full forward pass within a small tolerance.

## Phase 2: Tasks and simulated robot

- Task 1: two-digit addition. Only used to prove that GRPO works.
- Task 2: a robot on a small text grid. It must pick up a package and deliver it without
  hitting walls. The model outputs the whole plan in one reply, for example
  `PLAN: R R U PICK L L D DROP`. The simulator runs it and returns every event.
- Start at 4x4 with no walls. Add walls and bigger grids only once reward goes up.
- Keep separate train and test maps, with no overlap.

Implement `reward.py` with this interface:

```python
def arithmetic_reward(output_text: str, answer: int) -> float: ...
def robot_reward(events: list[dict], delivered: bool, steps: int) -> float: ...
```

**Done when:** simulator tests pass, a scripted solver gets full reward, and an invalid plan
is handled without crashing.

## Phase 3: GRPO with hidden updates

- Write a small GRPO loop with TWO copies of the model:
  - the rollout model, which is the inference server and generates samples
  - the learner, which is the hidden machine and gets the updates
- Every N steps, send the learner's changes to the rollout model as a patch.
- The importance ratio must use the logprobs saved by the rollout model when it sampled.
- Log reward, KL, clip fraction, ratio mean and variance, and test success rate.
- Run TRL's GRPOTrainer on the arithmetic task as a sanity check. TRL is only the
  comparison, because the experiment needs separate rollout and learner weights.
- If memory runs out: shorter outputs, smaller groups, gradient checkpointing, then LoRA.
  If LoRA is used, say so in the README.

**Done when:** test success on arithmetic beats the untrained model across 3 seeds. Then try
the robot. If the robot does not improve, keep arithmetic as the main result and say so.

## Phase 4: Sparse patches

- Compute learner minus rollout weights and keep the top k% by magnitude.
- Try k = 0.1, 1, 10 and 100. Record patch size in MB and how much quality is lost.
- Save patched checkpoints so the verifier can be tested offline.

**Done when:** the 100% patch reproduces the learner's weights in the target precision.

## Phase 5: Honest noise and verifier

First measure honest noise with the same weights: fp32 vs fp16, batch 1 vs 8, eager vs SDPA
attention, CPU vs GPU. Run each setting twice to check that it repeats.

Implement `verifier.py` with this interface:

```python
def calibrate(honest_scores, target_false_positive_rate: float) -> float: ...
def logprob_score(claimed_logprobs, recomputed_logprobs) -> float: ...
def token_score(output_ids, recomputed_logits, seed, temperature) -> float: ...
def verify(records, registered_model, thresholds) -> dict: ...
```

Test it against two attackers:

1. **Naive:** serves patched weights and reports the real logprobs.
2. **Forger:** serves patched weights but reports logprobs computed under the registered
   weights. The logprob check misses this, so the token check has to catch it.

Calibrate thresholds on one set of honest runs and measure false positives on a different set.

**Done when:** the false positive rate on unseen honest runs is close to the target.

## Phase 6: Main experiment

- N = 1, 5, 20 with 3 seeds each.
- Sweep patch size k and the share of outputs checked (1%, 5%, 20%).
- Plots:
  1. reward vs training step, for each N
  2. detection rate vs N
  3. detection rate vs patch size
  4. honest noise vs hidden patch score distributions
- Show the spread across seeds, not only the average.

## Phase 7: Write-up

README with the question, a diagram, how to run it, results, and limitations. Limitations must cover the small model, toy task, few seeds, and an attacker that
is simpler than a real one.

---

# PART B: February and later

Build in this order. Each one is a separate milestone with its own result.

0. **Robot task.** Phase 2's grid robot (Task 2), moved here from Part A. Then rerun GRPO on it.
1. **Speed.** INT8, continuous batching, and one custom CUDA kernel. Profile first and speed up
   the slowest part that is realistic. Report tokens/sec, p50 and p99 latency, and memory
   against Hugging Face and vLLM. Explain any gap.
2. **INT8 vs tampering.** Can the verifier tell honest quantization from a hidden patch?
3. **MCP robot agent.** The robot is controlled one step at a time through MCP tools. Measure how
   often a malicious tool description fools the agent, with and without a defense. All attacks
   stay inside the simulator.
4. **RAG monitor.** Finds bad actions in long histories, including two agents working together.
   Compare recent steps only, full history, and retrieval. Also compare behaviour when the
   agent is told it is being tested and when it is not.
5. **World model.** A small network predicts the result of each action and blocks unsafe ones.
   Report crashes prevented and safe actions wrongly blocked.
6. **Backdoor audit.** Check whether a harmless planted behaviour, such as printing a fixed word,
   appears only under certain precision or batch settings. Toy model only. Focus on
   detection, and do not release the planted weights.
7. **Circuit agent.** An LLM runs ablation experiments on the small model to find which parts
   cause a behaviour, scored against known answers.

---

# First message to follow

Read this file. Check my GPU and Python setup. Then give me a short plan for Phase 1 only, with
anything in this spec you think is wrong or unrealistic for my hardware. Wait for my OK before
writing code.
