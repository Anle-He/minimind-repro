from dataclasses import dataclass
from typing import cast

from torch import Tensor, nn
from torch.nn import functional as F

from .config import MiniMindConfig
from .layers import DecoderBlock, RMSNorm, precompute_freqs_cis

KeyValueCache = tuple[Tensor, Tensor]


@dataclass
class CausalLMOutput:
    loss: Tensor | None
    logits: Tensor
    past_key_values: list[KeyValueCache] | None
    hidden_states: Tensor


class MiniMindModel(nn.Module):
    freqs_cos: Tensor
    freqs_sin: Tensor

    def __init__(self, config: MiniMindConfig):
        super().__init__()

        self.config = config

        self.embed_tokens = nn.Embedding(
            config.vocab_size,
            config.hidden_size,
        )
        self.dropout = nn.Dropout(config.dropout)

        self.layers = nn.ModuleList([DecoderBlock(config) for _ in range(config.num_hidden_layers)])
        self.norm = RMSNorm(
            config.hidden_size,
            config.rms_norm_eps,
        )

        head_dim = cast(int, config.head_dim)
        freqs_cos, freqs_sin = precompute_freqs_cis(
            dim=head_dim,
            end=config.max_position_embeddings,
            rope_base=config.rope_theta,
        )

        self.register_buffer(
            "freqs_cos",
            freqs_cos,
            persistent=False,
        )
        self.register_buffer(
            "freqs_sin",
            freqs_sin,
            persistent=False,
        )

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        past_key_values: list[KeyValueCache | None] | None = None,
        use_cache: bool = False,
    ) -> tuple[Tensor, list[KeyValueCache] | None]:
        _, seq_len = input_ids.shape

        layer_past_key_values: list[KeyValueCache | None]

        if past_key_values is None:
            layer_past_key_values = [None] * len(self.layers)
            start_pos = 0
        else:
            if len(past_key_values) != len(self.layers):
                raise ValueError("past_key_values must contain one cache per layer")

            layer_past_key_values = past_key_values
            first_past_key_value = past_key_values[0]
            start_pos = first_past_key_value[0].shape[1] if first_past_key_value is not None else 0

        hidden_states = self.dropout(self.embed_tokens(input_ids))

        position_embeddings = (
            self.freqs_cos[start_pos : start_pos + seq_len],
            self.freqs_sin[start_pos : start_pos + seq_len],
        )

        presents: list[KeyValueCache] | None
        presents = [] if use_cache else None

        for layer, past_key_value in zip(
            self.layers,
            layer_past_key_values,
        ):
            hidden_states, present_key_value = layer(
                hidden_states,
                position_embeddings,
                past_key_value=past_key_value,
                use_cache=use_cache,
                attention_mask=attention_mask,
            )

            if presents is not None:
                assert present_key_value is not None
                presents.append(present_key_value)

        hidden_states = self.norm(hidden_states)
        return hidden_states, presents


class MiniMindForCausalLM(nn.Module):
    def __init__(self, config: MiniMindConfig):
        super().__init__()

        self.config = config
        self.model = MiniMindModel(config)
        self.lm_head = nn.Linear(
            config.hidden_size,
            config.vocab_size,
            bias=False,
        )

        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        past_key_values: list[KeyValueCache | None] | None = None,
        use_cache: bool = False,
        labels: Tensor | None = None,
    ) -> CausalLMOutput:
        hidden_states, present_key_values = self.model(
            input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
        )

        logits = self.lm_head(hidden_states)
        loss = None

        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()

            loss = F.cross_entropy(
                shift_logits.view(
                    -1,
                    shift_logits.size(-1),
                ),
                shift_labels.view(-1),
                ignore_index=-100,
            )

        return CausalLMOutput(
            loss=loss,
            logits=logits,
            past_key_values=present_key_values,
            hidden_states=hidden_states,
        )
