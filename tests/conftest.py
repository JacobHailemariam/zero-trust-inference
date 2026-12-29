import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from zti.engine.generate import Engine

VOCAB = 128
PAD = 0
STOP = 1


def tiny_model(attn_impl: str = "eager", seed: int = 0) -> Qwen2ForCausalLM:
    """A 2-layer random Qwen2 with tied embeddings, same architecture as Qwen2.5-0.5B but tiny."""
    config = Qwen2Config(
        vocab_size=VOCAB,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
        tie_word_embeddings=True,
        attn_implementation=attn_impl,
    )
    torch.manual_seed(seed)
    return Qwen2ForCausalLM(config).eval()


@pytest.fixture
def engine() -> Engine:
    # No stop token by default, so every row runs to max_new_tokens.
    return Engine(tiny_model(), precision="fp32", attn_impl="eager", stop_ids=set(), pad_id=PAD)


@pytest.fixture
def prompts() -> list[list[int]]:
    # Different lengths so the batch needs left padding.
    return [[5, 6, 7], [10, 11, 12, 13, 14, 15, 16], [20], [30, 31, 32, 33]]
