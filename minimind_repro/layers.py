import math
from typing import cast

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .config import MiniMindConfig


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()

        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def norm(self, x: Tensor) -> Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x: Tensor) -> Tensor:
        return (self.weight * self.norm(x.float())).type_as(x)


def precompute_freqs_cis(
    dim: int,
    end: int = 32 * 1024,
    rope_base: float = 1e6,
) -> tuple[Tensor, Tensor]:
    frequency_indices = torch.arange(0, dim, 2, dtype=torch.float32)
    inv_freq = 1.0 / (rope_base ** (frequency_indices / dim))

    positions = torch.arange(end, dtype=torch.float32, device=inv_freq.device)
    angles = torch.outer(positions, inv_freq)

    cos = torch.cos(angles)
    sin = torch.sin(angles)

    freqs_cos = torch.cat((cos, cos), dim=-1)
    freqs_sin = torch.cat((sin, sin), dim=-1)
    return freqs_cos, freqs_sin


def _rotate_half(x: Tensor) -> Tensor:
    first_half, second_half = x.chunk(2, dim=-1)
    return torch.cat((-second_half, first_half), dim=-1)


def apply_rotary_pos_emb(
    q: Tensor,
    k: Tensor,
    cos: Tensor,
    sin: Tensor,
) -> tuple[Tensor, Tensor]:
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)

    q_dtype = q.dtype
    k_dtype = k.dtype

    q_embed = q * cos + _rotate_half(q) * sin
    k_embed = k * cos + _rotate_half(k) * sin

    return q_embed.to(q_dtype), k_embed.to(k_dtype)


def repeat_kv(x: Tensor, n_rep: int) -> Tensor:
    if n_rep == 1:
        return x

    batch_size, seq_len, num_kv_heads, head_dim = x.shape

    return (
        x[:, :, :, None, :]
        .expand(
            batch_size,
            seq_len,
            num_kv_heads,
            n_rep,
            head_dim,
        )
        .reshape(
            batch_size,
            seq_len,
            num_kv_heads * n_rep,
            head_dim,
        )
    )


class Attention(nn.Module):
    def __init__(self, config: MiniMindConfig):
        super().__init__()

        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.head_dim = cast(int, config.head_dim)

        self.q_proj = nn.Linear(
            config.hidden_size,
            self.num_heads * self.head_dim,
            bias=False,
        )
        self.k_proj = nn.Linear(
            config.hidden_size,
            self.num_kv_heads * self.head_dim,
            bias=False,
        )
        self.v_proj = nn.Linear(
            config.hidden_size,
            self.num_kv_heads * self.head_dim,
            bias=False,
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.head_dim,
            config.hidden_size,
            bias=False,
        )

        self.q_norm = RMSNorm(self.head_dim, config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, config.rms_norm_eps)

        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        x: Tensor,
        position_embeddings: tuple[Tensor, Tensor],
        past_key_value: tuple[Tensor, Tensor] | None = None,
        use_cache: bool = False,
        attention_mask: Tensor | None = None,
    ) -> tuple[Tensor, tuple[Tensor, Tensor] | None]:
        batch_size, seq_len, _ = x.shape

        q = self.q_proj(x).view(
            batch_size,
            seq_len,
            self.num_heads,
            self.head_dim,
        )
        k = self.k_proj(x).view(
            batch_size,
            seq_len,
            self.num_kv_heads,
            self.head_dim,
        )
        v = self.v_proj(x).view(
            batch_size,
            seq_len,
            self.num_kv_heads,
            self.head_dim,
        )

        q = self.q_norm(q)
        k = self.k_norm(k)

        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        if past_key_value is not None:
            past_k, past_v = past_key_value
            k = torch.cat((past_k, k), dim=1)
            v = torch.cat((past_v, v), dim=1)

        present_key_value = (k, v) if use_cache else None

        q = q.transpose(1, 2)
        k = repeat_kv(k, self.num_kv_groups).transpose(1, 2)
        v = repeat_kv(v, self.num_kv_groups).transpose(1, 2)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        causal_mask = torch.full(
            (seq_len, seq_len),
            float("-inf"),
            device=scores.device,
            dtype=scores.dtype,
        ).triu(1)

        scores[..., -seq_len:] += causal_mask

        if attention_mask is not None:
            key_mask = ~attention_mask[:, None, None, :].bool()
            scores = scores.masked_fill(key_mask, float("-inf"))

        attention_weights = torch.softmax(scores.float(), dim=-1).type_as(q)
        attention_weights = self.attn_dropout(attention_weights)

        output = attention_weights @ v
        output = output.transpose(1, 2).reshape(
            batch_size,
            seq_len,
            self.num_heads * self.head_dim,
        )
        output = self.o_proj(output)
        output = self.resid_dropout(output)

        return output, present_key_value


class FeedForward(nn.Module):
    def __init__(self, config: MiniMindConfig):
        super().__init__()

        intermediate_size = cast(int, config.intermediate_size)

        self.gate_proj = nn.Linear(
            config.hidden_size,
            intermediate_size,
            bias=False,
        )
        self.up_proj = nn.Linear(
            config.hidden_size,
            intermediate_size,
            bias=False,
        )
        self.down_proj = nn.Linear(
            intermediate_size,
            config.hidden_size,
            bias=False,
        )

    def forward(self, x: Tensor) -> Tensor:
        gate = F.silu(self.gate_proj(x))
        content = self.up_proj(x)
        return self.down_proj(gate * content)


class DecoderBlock(nn.Module):
    def __init__(self, config: MiniMindConfig):
        super().__init__()

        self.self_attn = Attention(config)
        self.feed_forward = FeedForward(config)

        self.input_norm = RMSNorm(
            config.hidden_size,
            config.rms_norm_eps,
        )
        self.post_attention_norm = RMSNorm(
            config.hidden_size,
            config.rms_norm_eps,
        )

    def forward(
        self,
        hidden_states: Tensor,
        position_embeddings: tuple[Tensor, Tensor],
        past_key_value: tuple[Tensor, Tensor] | None = None,
        use_cache: bool = False,
        attention_mask: Tensor | None = None,
    ) -> tuple[Tensor, tuple[Tensor, Tensor] | None]:
        attention_output, present_key_value = self.self_attn(
            self.input_norm(hidden_states),
            position_embeddings,
            past_key_value=past_key_value,
            use_cache=use_cache,
            attention_mask=attention_mask,
        )
        hidden_states = hidden_states + attention_output

        feed_forward_output = self.feed_forward(self.post_attention_norm(hidden_states))
        hidden_states = hidden_states + feed_forward_output

        return hidden_states, present_key_value
