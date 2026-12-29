"""Inference engine: KV-cached batched generation with reproducible sampling and logprobs.

Sampling is Gumbel-max: token = argmax(logits / T + g), where g is Gumbel noise drawn from
a per-row CPU generator seeded with that row's seed. Each row draws one noise vector per
step, so its random numbers do not depend on the batch it was in. A verifier can replay
the exact draw from (seed, step) with `gumbel_noise`.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F

DTYPES = {"fp32": torch.float32, "fp16": torch.float16}


@dataclass
class Record:
    prompt_ids: list[int]
    output_ids: list[int]
    logprobs: list[float]  # one per output token
    logprob_mode: str  # "temperature" (log_softmax(logits / T)) or "raw" (T = 1, used for greedy)
    seed: int
    temperature: float
    precision: str
    attn_impl: str
    device: str
    batch_size: int
    weight_hash: str  # the hash the server claims it is serving
    finish_reason: str  # "stop" or "length"

    def to_dict(self) -> dict:
        return asdict(self)


def weight_hash(model: torch.nn.Module) -> str:
    """SHA-256 over all parameters cast to fp32, in sorted name order.

    named_parameters() lists tied weights (embedding and lm_head) once.
    """
    h = hashlib.sha256()
    params = dict(model.named_parameters())
    for name in sorted(params):
        t = params[name].detach().to(device="cpu", dtype=torch.float32).contiguous()
        h.update(name.encode())
        h.update(str(tuple(t.shape)).encode())
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def gumbel_noise(generator: torch.Generator, vocab_size: int) -> torch.Tensor:
    """One step of Gumbel noise from a CPU generator (fp32, shape [vocab_size])."""
    u = torch.rand(vocab_size, generator=generator, dtype=torch.float32)
    u = u.clamp(min=torch.finfo(torch.float32).tiny, max=1.0 - torch.finfo(torch.float32).eps)
    return -torch.log(-torch.log(u))


def sample_tokens(
    logits: torch.Tensor, temperature: float, generators: list[torch.Generator] | None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pick one token per row and return (tokens, logprobs of those tokens). logits: [B, V] fp32."""
    if temperature == 0:
        logp = F.log_softmax(logits, dim=-1)
        tokens = logits.argmax(dim=-1)
    else:
        logp = F.log_softmax(logits / temperature, dim=-1)
        noise = torch.stack([gumbel_noise(g, logits.shape[-1]) for g in generators])
        tokens = (logp + noise.to(logits.device)).argmax(dim=-1)
    return tokens, logp.gather(-1, tokens[:, None]).squeeze(-1)


@torch.no_grad()
def generate_ids(
    model,
    prompt_ids: list[list[int]],
    seeds: list[int],
    temperature: float,
    max_new_tokens: int,
    stop_ids: set[int],
    pad_id: int,
    use_cache: bool = True,
) -> list[tuple[list[int], list[float], str]]:
    """Left-padded batched decoding. Returns (output_ids, logprobs, finish_reason) per row.

    use_cache=False reruns the full sequence every step; it exists to test the cached path.
    """
    assert len(prompt_ids) == len(seeds)
    device = model.device
    batch = len(prompt_ids)
    width = max(len(p) for p in prompt_ids)

    ids = torch.full((batch, width), pad_id, dtype=torch.long)
    mask = torch.zeros((batch, width), dtype=torch.long)
    for i, p in enumerate(prompt_ids):
        ids[i, width - len(p) :] = torch.tensor(p, dtype=torch.long)
        mask[i, width - len(p) :] = 1
    ids, mask = ids.to(device), mask.to(device)
    # Position ids count only real tokens, so a padded row sees the same positions as unpadded.
    pos = (mask.cumsum(-1) - 1).clamp(min=0)

    generators = None
    if temperature > 0:
        generators = [torch.Generator(device="cpu").manual_seed(s) for s in seeds]

    outputs: list[list[int]] = [[] for _ in range(batch)]
    logprobs: list[list[float]] = [[] for _ in range(batch)]
    finish = ["length"] * batch
    done = [False] * batch
    cache = None

    for step in range(max_new_tokens):
        if use_cache:
            if step == 0:
                out = model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=True)
            else:
                out = model(
                    input_ids=ids[:, -1:],
                    attention_mask=mask,
                    position_ids=pos[:, -1:],
                    cache=cache,
                    use_cache=True,
                )
            cache = out.cache
        else:
            out = model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False)

        tokens, token_logprobs = sample_tokens(out.logits[:, -1].float(), temperature, generators)
        for i in range(batch):
            if done[i]:
                continue
            t = int(tokens[i])
            outputs[i].append(t)
            logprobs[i].append(float(token_logprobs[i]))
            if t in stop_ids:
                done[i] = True
                finish[i] = "stop"
        if all(done):
            break

        # Finished rows keep decoding (their tokens are ignored) so the batch stays rectangular.
        ids = torch.cat([ids, tokens[:, None]], dim=1)
        mask = torch.cat([mask, torch.ones((batch, 1), dtype=torch.long, device=device)], dim=1)
        pos = torch.cat([pos, pos[:, -1:] + 1], dim=1)

    return list(zip(outputs, logprobs, finish))


@torch.no_grad()
def score_logprobs(model, prompt_ids: list[int], output_ids: list[int], temperature: float) -> list[float]:
    """Logprobs of output_ids from one unpadded, uncached forward pass, in the same mode as generation."""
    ids = torch.tensor([prompt_ids + output_ids], dtype=torch.long, device=model.device)
    logits = model(input_ids=ids, use_cache=False).logits[0].float()
    logits = logits[len(prompt_ids) - 1 : len(prompt_ids) - 1 + len(output_ids)]
    if temperature > 0:
        logits = logits / temperature
    logp = F.log_softmax(logits, dim=-1)
    target = torch.tensor(output_ids, device=logp.device)
    return logp.gather(-1, target[:, None]).squeeze(-1).tolist()


class Engine:
    """A model plus the settings every Record must carry."""

    def __init__(self, model, precision: str, attn_impl: str, stop_ids, pad_id: int, tokenizer=None,
                 claimed_hash: str | None = None):
        self.model = model.eval()
        self.precision = precision
        self.attn_impl = attn_impl
        self.stop_ids = set(stop_ids)
        self.pad_id = pad_id
        self.tokenizer = tokenizer
        self.claimed_hash = claimed_hash or weight_hash(model)

    def generate(self, prompt_ids: list[list[int]], seeds: list[int], temperature: float,
                 max_new_tokens: int, use_cache: bool = True) -> list[Record]:
        rows = generate_ids(self.model, prompt_ids, seeds, temperature, max_new_tokens,
                            self.stop_ids, self.pad_id, use_cache=use_cache)
        return [
            Record(
                prompt_ids=list(p),
                output_ids=out,
                logprobs=lp,
                logprob_mode="temperature" if temperature > 0 else "raw",
                seed=s,
                temperature=temperature,
                precision=self.precision,
                attn_impl=self.attn_impl,
                device=str(self.model.device),
                batch_size=len(prompt_ids),
                weight_hash=self.claimed_hash,
                finish_reason=fin,
            )
            for p, s, (out, lp, fin) in zip(prompt_ids, seeds, rows)
        ]

    def chat_prompt_ids(self, text: str) -> list[int]:
        """Token ids for one user message with the model's chat template."""
        s = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": text}], add_generation_prompt=True, tokenize=False
        )
        return self.tokenizer(s, add_special_tokens=False).input_ids


def load_engine(model_name: str, precision: str = "fp32", attn_impl: str = "sdpa", device: str = "cpu") -> Engine:
    """Load in fp32, hash, then cast. The registered hash is always of the fp32 weights."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32, attn_implementation=attn_impl)
    fp32_hash = weight_hash(model)
    model.to(device=device, dtype=DTYPES[precision])

    eos = model.generation_config.eos_token_id
    stop_ids = {e for e in (eos if isinstance(eos, list) else [eos]) if e is not None}
    if tokenizer.eos_token_id is not None:
        stop_ids.add(tokenizer.eos_token_id)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else min(stop_ids)
    return Engine(model, precision, attn_impl, stop_ids, pad_id, tokenizer=tokenizer, claimed_hash=fp32_hash)
