import torch
from torch import Tensor, nn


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
