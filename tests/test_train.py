import copy

import torch

from minimind_repro.config import MiniMindConfig
from minimind_repro.model import MiniMindForCausalLM
from minimind_repro.train import run_optimization_window


def _build_small_model() -> MiniMindForCausalLM:
    torch.manual_seed(17)

    config = MiniMindConfig(
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=32,
        max_position_embeddings=8,
        intermediate_size=32,
        dropout=0.0,
    )
    return MiniMindForCausalLM(config)


def test_accumulated_microbatches_match_one_effective_batch():
    base_model = _build_small_model()
    effective_batch_model = copy.deepcopy(base_model)
    accumulated_model = copy.deepcopy(base_model)

    input_ids = torch.tensor(
        [
            [1, 5, 6, 2],
            [1, 7, 8, 2],
            [1, 9, 10, 2],
            [1, 11, 12, 2],
        ]
    )
    labels = input_ids.clone()
    attention_mask = torch.ones_like(input_ids, dtype=torch.bool)

    effective_optimizer = torch.optim.SGD(
        effective_batch_model.parameters(),
        lr=0.05,
    )
    accumulated_optimizer = torch.optim.SGD(
        accumulated_model.parameters(),
        lr=0.05,
    )

    effective_optimizer.zero_grad(set_to_none=True)
    effective_output = effective_batch_model(
        input_ids=input_ids,
        labels=labels,
        attention_mask=attention_mask,
    )
    assert effective_output.loss is not None

    effective_output.loss.backward()
    effective_optimizer.step()

    microbatches = [
        (
            input_ids[index : index + 1],
            labels[index : index + 1],
            attention_mask[index : index + 1],
        )
        for index in range(input_ids.shape[0])
    ]

    run_optimization_window(
        accumulated_model,
        accumulated_optimizer,
        microbatches,
        max_grad_norm=float("inf"),
    )

    effective_state = effective_batch_model.state_dict()
    accumulated_state = accumulated_model.state_dict()

    assert effective_state.keys() == accumulated_state.keys()

    for name, expected in effective_state.items():
        torch.testing.assert_close(
            accumulated_state[name],
            expected,
            rtol=1e-5,
            atol=1e-6,
            msg=lambda message: f"{name}: {message}",
        )
