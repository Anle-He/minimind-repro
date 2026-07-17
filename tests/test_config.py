import pytest

from minimind_repro.config import MiniMindConfig


def test_derives_default_dimensions():
    config = MiniMindConfig()

    assert config.head_dim == 96
    assert config.intermediate_size == 2432


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"hidden_size": 0}, "hidden_size must be positive"),
        ({"num_attention_heads": 0}, "num_attention_heads must be positive"),
        ({"num_key_value_heads": 0}, "num_key_value_heads must be positive"),
        (
            {"hidden_size": 770, "num_attention_heads": 8},
            "hidden_size must be divisible by num_attention_heads",
        ),
        (
            {"num_attention_heads": 8, "num_key_value_heads": 3},
            "num_attention_heads must be divisible by num_key_value_heads",
        ),
        (
            {
                "hidden_size": 24,
                "num_attention_heads": 8,
                "num_key_value_heads": 4,
            },
            "head_dim must be even for RoPE",
        ),
        (
            {"head_dim": 64},
            "head_dim must equal hidden_size // num_attention_heads",
        ),
    ],
)
def test_rejects_invalid_structure(kwargs, message):
    with pytest.raises(ValueError, match=message):
        MiniMindConfig(**kwargs)
