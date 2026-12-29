# LEARN

Plain-English notes on each module, written as it is built. Each section ends with five
interview questions and answers.

---

## Phase 1a: `engine/generate.py` (inference engine)

### What it does

It loads `Qwen/Qwen2.5-0.5B-Instruct` and generates text for a batch of prompts, one token
at a time. For every output it saves everything a verifier would need to redo the work:
prompt ids, output ids, the logprob of each output token, the sampling seed, temperature,
precision, attention implementation, device, batch size and the weight hash the server
claims to be serving.

### Why it is built this way

- **Own decode loop, not `model.generate`.** We need exact control over which random
  numbers are used and which logprobs are saved, and we need a cached and an uncached path
  that we can compare.
- **KV cache.** Without a cache, step t reruns the whole sequence (cost grows with t^2 over a
  full output). With a cache, the model keeps each layer's keys and values and only runs the
  new token. The uncached path is kept only to test that the cache gives the same answer.
- **Left padding.** Prompts have different lengths. Padding on the left lines up every
  row's last token at the same column, so each step reads `logits[:, -1]` for all rows. The
  attention mask stops real tokens from attending to pad tokens.
- **Position ids from the mask.** `position_ids = cumsum(mask) - 1`, so a padded row's
  first real token is at position 0, the same as if it ran alone. A finding while testing:
  breaking this (using 0..width for every row) did *not* fail the tests. Qwen uses RoPE,
  where attention depends only on the distance between two positions, so shifting a whole
  row by a constant changes nothing except float rounding. Breaking the attention mask, or the
  positions used in decode steps, does fail the tests.
- **Gumbel-max sampling with one generator per row.** Sampling from softmax(logits / T) is
  the same as `argmax(logits / T + g)` with g drawn from a Gumbel distribution. Each row gets
  its own `torch.Generator(seed)` on the CPU and draws one noise vector per step. So a row's
  random numbers depend only on (seed, step), never on its batch or neighbours, and a
  verifier can replay the exact noise. The noise is made on CPU and then moved to the
  device, so it is the same on CPU and GPU.
- **Logprobs.** Saved in fp32 as `log_softmax(logits / T)` of the chosen token (the
  distribution that was actually sampled from). For greedy (T = 0) the raw T = 1 logprobs
  are saved. `logprob_mode` records which.
- **Weight hash.** SHA-256 over every parameter cast to fp32, in sorted name order. Tied
  weights (embedding and output layer share one matrix) are counted once. The hash is taken
  before casting to fp16, so an fp16 server claims the hash of the fp32 weights it came from.

### Interview questions

1. **Why does a KV cache give the same output as recomputing everything?**
   Attention is causal: a token's keys and values depend only on tokens before it, and those
   never change once generated. So caching them and reusing them is exact in real arithmetic.
   In floating point the order of operations differs a little, so logits can differ by about
   1e-6, which is why we test token equality and a logprob tolerance.

2. **Why left padding for generation but often right padding for training?**
   In generation every row appends a new token at the end, so all rows' "current" token must
   sit in the same column. Left padding does that. In training the whole sequence is known,
   so right padding is simpler and the loss mask handles it.

3. **What is the Gumbel-max trick and why use it here?**
   If g_i are independent Gumbel(0, 1), then argmax_i(logit_i / T + g_i) is a sample from
   softmax(logits / T). It turns sampling into "deterministic function of logits plus noise".
   With the noise fixed by a seed, anyone with the same weights can check the chosen token.

4. **Why must each row have its own random generator?**
   With one shared generator, the noise a row gets depends on how many rows came before it
   and how many were in the batch. Then the same request served in a different batch would
   give different tokens, and a verifier could not replay it.

5. **Why hash weights in fp32 even when serving fp16?**
   The registered model is one set of weights. Serving it in fp16 is an honest choice that
   changes numbers slightly; it should not change the identity. The record stores precision
   separately, so the verifier knows to expect fp16-sized noise.

---

## Phase 1b: `engine/server.py` (FastAPI server and signed log)

### What it does

`POST /generate` takes prompt token ids, one seed per prompt, a temperature and a token
limit. It returns one record per prompt and appends the request and the records to a log.
`GET /registered-hash` returns the weight hash the server was registered with.

### Why it is built this way

- **Ed25519 signatures on every log line.** The server signs the canonical JSON (sorted keys,
  no spaces) of each entry with its private key. A verifier needs only the public key to
  check it. With a shared-secret HMAC, the verifier could also forge lines, so the log
  would not prove anything about the server. With Ed25519 the server cannot later deny a
  line it signed, and nobody else can write one.
- **Private key stays local.** It is created in `keys/` on first start, and `keys/` is
  gitignored. The public key is written next to it as a hex `.pub` file.
- **Token ids in, not text.** The engine and verifier work on ids. Turning text into ids
  (chat template) is the caller's job, so the log has exactly what the model saw.
- **One lock.** One model and one log file, so requests are served one at a time.

### Interview questions

1. **What does a signature prove, and what does it not prove?**
   It proves the holder of the private key produced this exact entry and it was not edited
   since. It does not prove the entry is *true*, e.g. that the logprobs really came from the
   registered weights. That is what recomputation in the verifier is for.

2. **Why sign canonical JSON instead of the raw line?**
   JSON can encode the same object many ways (key order, spaces). The signature must cover
   one exact byte string that the verifier can rebuild from the parsed object.

3. **HMAC vs Ed25519?**
   HMAC uses one shared secret; anyone who can check can also forge. Ed25519 has a private
   key for signing and a public key for checking, so checking does not give the power to sign.

4. **Why return 422 for a missing seed instead of picking one?**
   Every output must be reproducible from its record. A server-picked seed that the client
   never saw would still be recorded, but a silent default hides mistakes in the caller.

5. **What could a dishonest server still do with this design?**
   Serve different weights and sign whatever it likes. Signing only stops it from changing
   the log later. Catching different weights is Phase 5's job: recompute sampled records
   under the registered weights and compare logprobs and tokens.

---

## Phase 2: `env/tasks.py` and `reward.py` (arithmetic task)

### What it does

It makes two-digit addition problems ("What is 17 + 25? Reply with only the final answer in
the form: ANSWER: <number>"), splits them into train and test sets, parses replies, and
scores them. `arithmetic_reward` gives 1.0 only if the *whole* reply is
`ANSWER: <correct number>`, and 0.0 otherwise.

### Why it is built this way

- **Strict format.** The untrained model already adds well. With a loose prompt ("end with a
  line ANSWER: ...") it got 64 of 64 right in a quick check, which would leave GRPO nothing to
  learn. With the strict format, the untrained model gets 0.86 greedy and 0.675 sampled on the
  test set (`results/phase2/baseline_summary.json`), and most failures are format errors. So
  GRPO here mostly teaches the model to follow an output format, plus some arithmetic. That is
  enough to show the learning loop works, which is all this task is for.
- **Binary reward.** Right or wrong, nothing in between. A partial reward for "right format,
  wrong number" would be easy to game and is not needed.
- **Split by unordered pair.** If 17+25 is in the test set, 25+17 must not be in training,
  or the test would measure memorising, not learning. All 8100 ordered problems (10 to 99) are
  split by {a, b}: 200 pairs for test (one order each), and the other 7703 ordered problems
  for training.

### Interview questions

1. **Why does GRPO need a task where the model sometimes fails?**
   GRPO compares samples inside a group for the same prompt. If every sample gets the same
   reward, every advantage is zero and there is no gradient. It learns only from prompts
   where some samples win and some lose.

2. **Why is the reward strict about the format?**
   A verifiable reward must be unambiguous. "Contains the right number somewhere" would reward
   replies like "41 ANSWER: 42" that list several guesses.

3. **Why split train and test by unordered pair?**
   Addition is commutative. Training on 25+17 and testing on 17+25 leaks the answer.

4. **The baseline is higher greedy (0.86) than sampled (0.675). Why?**
   Greedy always takes the most likely token, and the most likely reply is usually
   `ANSWER: n`. Sampling at T = 0.7 sometimes picks a less likely first token like "71" or
   "The", and the reply then breaks the format.

5. **What would make this a bad benchmark for a real paper?**
   It is easy, the model is nearly saturated, and most gains are formatting. It proves the
   pipeline works; it says little about reasoning.
