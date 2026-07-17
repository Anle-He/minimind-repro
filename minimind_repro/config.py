import math
from dataclasses import dataclass


@dataclass
class MiniMindConfig:
    hidden_size: int = 768
    num_hidden_layers: int = 8
    num_attention_heads: int = 8
    num_key_value_heads: int = 4
    vocab_size: int = 6400
    max_position_embeddings: int = 32768
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1e6
    dropout: float = 0.0
    tie_word_embeddings: bool = True
    bos_token_id: int = 1
    eos_token_id: int = 2
    # derived when None: head_dim from heads, intermediate_size from the upstream pi rule
    head_dim: int | None = None
    intermediate_size: int | None = None

    def __post_init__(self) -> None:
        if self.hidden_size <= 0:
            raise ValueError("hidden_size must be positive")
        if self.num_attention_heads <= 0:
            raise ValueError("num_attention_heads must be positive")
        if self.num_key_value_heads <= 0:
            raise ValueError("num_key_value_heads must be positive")

        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")

        expected_head_dim = self.hidden_size // self.num_attention_heads
        if expected_head_dim % 2 != 0:
            raise ValueError("head_dim must be even for RoPE")
        if self.head_dim is None:
            self.head_dim = expected_head_dim
        elif self.head_dim != expected_head_dim:
            raise ValueError("head_dim must equal hidden_size // num_attention_heads")

        if self.intermediate_size is None:
            self.intermediate_size = math.ceil(self.hidden_size * math.pi / 64) * 64
