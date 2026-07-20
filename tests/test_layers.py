import torch

from minimind_repro.config import MiniMindConfig
from minimind_repro.layers import (
    Attention,
    RMSNorm,
    apply_rotary_pos_emb,
    precompute_freqs_cis,
)


def test_matches_torch_rmsnorm_fp32():
    torch.manual_seed(0)
    dim = 768
    x = torch.randn(4, 16, dim)
    ours = RMSNorm(dim, eps=1e-6)
    ref = torch.nn.RMSNorm(dim, eps=1e-6)
    torch.testing.assert_close(ours(x), ref(x), rtol=1e-5, atol=1e-6)


def test_preserves_input_dtype():
    x = torch.randn(2, 8, 64, dtype=torch.float16)
    out = RMSNorm(64, eps=1e-6)(x)
    assert out.dtype == torch.float16


def test_fp16_large_values_survive_via_fp32_compute():
    # |x| > sqrt(65504) ~= 256 would overflow x**2 in fp16; fp32 internals must not
    x = torch.full((2, 4, 64), 300.0, dtype=torch.float16)
    out = RMSNorm(64, eps=1e-6)(x)
    assert torch.isfinite(out.float()).all()
    ref = RMSNorm(64, eps=1e-6)(x.float())
    torch.testing.assert_close(out.float(), ref, rtol=1e-3, atol=1e-3)


def test_precompute_freqs_cis_shape_dtype_and_zero_position():
    cos, sin = precompute_freqs_cis(dim=96, end=128)

    assert cos.shape == (128, 96)
    assert sin.shape == (128, 96)
    assert cos.dtype == torch.float32
    assert sin.dtype == torch.float32
    torch.testing.assert_close(cos[0], torch.ones(96))
    torch.testing.assert_close(sin[0], torch.zeros(96))


def test_precompute_freqs_cis_matches_split_half_layout():
    cos, sin = precompute_freqs_cis(dim=96, end=128)

    torch.testing.assert_close(cos[:, :48], cos[:, 48:])
    torch.testing.assert_close(sin[:, :48], sin[:, 48:])


def test_apply_rotary_pos_emb_rotates_split_halves_by_quarter_turn():
    q = torch.tensor([[[[1.0, 2.0, 3.0, 4.0]]]])
    k = torch.tensor([[[[5.0, 6.0, 7.0, 8.0]]]])
    cos = torch.zeros(1, 1, 4)
    sin = torch.ones(1, 1, 4)

    q_rotated, k_rotated = apply_rotary_pos_emb(q, k, cos, sin)

    torch.testing.assert_close(q_rotated, torch.tensor([[[[-3.0, -4.0, 1.0, 2.0]]]]))
    torch.testing.assert_close(k_rotated, torch.tensor([[[[-7.0, -8.0, 5.0, 6.0]]]]))


def test_apply_rotary_pos_emb_broadcasts_heads_and_restores_dtypes():
    torch.manual_seed(0)
    q = torch.randn(2, 8, 3, 6, dtype=torch.float16)
    k = torch.randn(2, 4, 3, 6, dtype=torch.bfloat16)
    cos_table, sin_table = precompute_freqs_cis(dim=6, end=4)
    position_ids = torch.tensor([[0, 1, 2], [1, 2, 3]])

    q_rotated, k_rotated = apply_rotary_pos_emb(
        q,
        k,
        cos_table[position_ids],
        sin_table[position_ids],
    )

    assert q_rotated.shape == q.shape
    assert k_rotated.shape == k.shape
    assert q_rotated.dtype == q.dtype
    assert k_rotated.dtype == k.dtype


def test_rope_attention_score_depends_only_on_relative_position():
    torch.manual_seed(0)
    dim = 8
    q_base = torch.randn(dim)
    k_base = torch.randn(dim)
    q = q_base.view(1, 1, 1, dim).expand(1, 1, 2, dim)
    k = k_base.view(1, 1, 1, dim).expand(1, 1, 2, dim)
    cos_table, sin_table = precompute_freqs_cis(dim=dim, end=8)

    position_ids = torch.tensor([[1, 3]])
    shifted_position_ids = torch.tensor([[4, 6]])
    q_rotated, k_rotated = apply_rotary_pos_emb(
        q,
        k,
        cos_table[position_ids],
        sin_table[position_ids],
    )
    q_shifted, k_shifted = apply_rotary_pos_emb(
        q,
        k,
        cos_table[shifted_position_ids],
        sin_table[shifted_position_ids],
    )

    score = torch.sum(q_rotated[:, :, 0] * k_rotated[:, :, 1], dim=-1)
    shifted_score = torch.sum(q_shifted[:, :, 0] * k_shifted[:, :, 1], dim=-1)
    torch.testing.assert_close(score, shifted_score)


def _build_small_attention() -> tuple[MiniMindConfig, Attention]:
    torch.manual_seed(7)
    config = MiniMindConfig(
        hidden_size=16,
        num_attention_heads=4,
        num_key_value_heads=2,
        dropout=0.0,
    )
    return config, Attention(config).eval()


def test_attention_causal_mask_blocks_future_information():
    config, attention = _build_small_attention()
    x = torch.randn(1, 4, config.hidden_size)
    cos, sin = precompute_freqs_cis(
        dim=attention.head_dim,
        end=4,
        rope_base=config.rope_theta,
    )

    original_output, _ = attention(x, (cos, sin))

    changed_x = x.clone()
    changed_x[:, -1] += 100.0
    changed_output, _ = attention(changed_x, (cos, sin))

    # 修改位置 4，不得影响位置 1～3。
    torch.testing.assert_close(
        original_output[:, :-1],
        changed_output[:, :-1],
        rtol=0.0,
        atol=1e-6,
    )

    # 位置 4 自己应受到输入变化影响，避免测试退化为恒定输出。
    assert not torch.allclose(
        original_output[:, -1],
        changed_output[:, -1],
    )


def test_cached_decoding_matches_full_causal_forward():
    config, attention = _build_small_attention()
    x = torch.randn(1, 4, config.hidden_size)
    cos, sin = precompute_freqs_cis(
        dim=attention.head_dim,
        end=4,
        rope_base=config.rope_theta,
    )

    full_output, full_cache = attention(
        x,
        (cos, sin),
        use_cache=True,
    )

    past_key_value = None
    step_outputs = []

    for position in range(4):
        step_output, past_key_value = attention(
            x[:, position : position + 1],
            (
                cos[position : position + 1],
                sin[position : position + 1],
            ),
            past_key_value=past_key_value,
            use_cache=True,
        )
        step_outputs.append(step_output)

    cached_output = torch.cat(step_outputs, dim=1)

    torch.testing.assert_close(
        cached_output,
        full_output,
        rtol=1e-5,
        atol=1e-6,
    )

    assert full_cache is not None
    assert past_key_value is not None

    # Cache 保存紧凑的 KV heads，而不是 repeat_kv 后的 Q-head 数量。
    expected_cache_shape = (
        1,
        4,
        config.num_key_value_heads,
        attention.head_dim,
    )
    assert full_cache[0].shape == expected_cache_shape
    assert full_cache[1].shape == expected_cache_shape
    assert past_key_value[0].shape == expected_cache_shape
    assert past_key_value[1].shape == expected_cache_shape

    # 完整前向与逐步追加最终得到同一份 K/V cache。
    torch.testing.assert_close(past_key_value[0], full_cache[0])
    torch.testing.assert_close(past_key_value[1], full_cache[1])
