# Bugs

Every real bug: what looked right, what was wrong, how it was found, and what check was added.

## Phase 2

### Test set had duplicate pairs
- **Looked right:** `split_problems` split unordered pairs into train and test, and the
  comment said it took "one order per test pair".
- **Was wrong:** it drew 200 problems at random from both orders of the test pairs, so a pair
  could appear twice (17+25 and 25+17) and the test set covered fewer than 200 distinct pairs.
  Train and test still never overlapped, so there was no leakage.
- **Found by:** `test_split_has_no_overlap_in_either_order`, which checks there are exactly
  200 distinct test pairs. It failed on the first run.
- **Fix and check:** pick one order per test pair directly. The test stays. The baseline was
  rerun on the fixed split; the first baseline numbers were thrown away.

## Phase 1

No bugs found yet. All tests passed on the first run, so the suite was checked by breaking
the engine on purpose (results below). These were deliberate mutations, not real bugs.

| Mutation | Tests that failed |
|---|---|
| Attention mask set to 1 on pad tokens | 4 (logprobs vs full forward x3, batch independence at T=1) |
| Decode-step position ids set to 0 | 4 (cached vs uncached greedy, logprobs vs full forward x3) |
| Prompt position ids not shifted for padding | 0. Expected: RoPE depends only on relative position, so a constant shift per row changes only rounding. See docs/LEARN.md. |
