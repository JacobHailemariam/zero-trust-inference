# Bugs

Every real bug: what looked right, what was wrong, how it was found, and what check was added.

## Phase 1

No bugs found yet. All tests passed on the first run, so the suite was checked by breaking
the engine on purpose (results below). These were deliberate mutations, not real bugs.

| Mutation | Tests that failed |
|---|---|
| Attention mask set to 1 on pad tokens | 4 (logprobs vs full forward x3, batch independence at T=1) |
| Decode-step position ids set to 0 | 4 (cached vs uncached greedy, logprobs vs full forward x3) |
| Prompt position ids not shifted for padding | 0. Expected: RoPE depends only on relative position, so a constant shift per row changes only rounding. See docs/LEARN.md. |
