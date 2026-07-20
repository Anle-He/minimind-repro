import torch

from minimind_repro.config import MiniMindConfig
from minimind_repro.model import MiniMindModel


def _build_small_model() -> MiniMindModel:
    torch.manual_seed(11)
    config = MiniMindConfig(
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=32,
        max_position_embeddings=8,
        intermediate_size=32,
        dropout=0.0,
    )
    return MiniMindModel(config).eval()


def test_cached_decoding_matches_full_model_forward():
    model = _build_small_model()
    input_ids = torch.tensor([[1, 2, 3, 4]])

    full_output, full_caches = model(input_ids, use_cache=True)

    past_key_values = None
    step_outputs = []
    for position in range(input_ids.shape[1]):
        step_output, past_key_values = model(
            input_ids[:, position : position + 1],
            past_key_values=past_key_values,
            use_cache=True,
        )
        step_outputs.append(step_output)

    cached_output = torch.cat(step_outputs, dim=1)
    torch.testing.assert_close(cached_output, full_output)

    assert full_caches is not None
    assert past_key_values is not None
    assert len(full_caches) == len(model.layers)
    assert len(past_key_values) == len(model.layers)

    expected_shape = (1, 4, model.config.num_key_value_heads, model.layers[0].self_attn.head_dim)
    for full_cache, step_cache in zip(full_caches, past_key_values):
        assert full_cache[0].shape == expected_shape
        assert full_cache[1].shape == expected_shape
        torch.testing.assert_close(step_cache[0], full_cache[0])
        torch.testing.assert_close(step_cache[1], full_cache[1])


def test_rope_tables_are_nonpersistent_buffers():
    model = _build_small_model()
    named_buffers = dict(model.named_buffers())
    state_dict = model.state_dict()

    assert named_buffers["freqs_cos"] is model.freqs_cos
    assert named_buffers["freqs_sin"] is model.freqs_sin
    assert "freqs_cos" not in state_dict
    assert "freqs_sin" not in state_dict


def test_parameter_count_matches_architecture_formula():
    config = MiniMindConfig(
        hidden_size=24,
        num_hidden_layers=3,
        num_attention_heads=6,
        num_key_value_heads=2,
        vocab_size=50,
        max_position_embeddings=16,
        intermediate_size=40,
        dropout=0.0,
    )
    model = MiniMindModel(config)

    hidden_size = config.hidden_size
    head_dim = model.layers[0].self_attn.head_dim
    intermediate_size = model.layers[0].feed_forward.gate_proj.out_features

    embedding = config.vocab_size * hidden_size
    attention_projections = hidden_size * (
        2 * config.num_attention_heads * head_dim + 2 * config.num_key_value_heads * head_dim
    )
    attention_norms = 2 * head_dim
    feed_forward = 3 * hidden_size * intermediate_size
    block_norms = 2 * hidden_size
    final_norm = hidden_size

    expected = (
        embedding
        + config.num_hidden_layers
        * (attention_projections + attention_norms + feed_forward + block_norms)
        + final_norm
    )
    actual = sum(parameter.numel() for parameter in model.parameters())

    assert actual == expected
