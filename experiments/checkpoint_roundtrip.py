import copy
import tempfile
from pathlib import Path

import torch

from minimind_repro.config import MiniMindConfig
from minimind_repro.model import MiniMindForCausalLM
from minimind_repro.train import run_optimization_window

TOTAL_UPDATES = 40
CHECKPOINT_STEP = 20


def build_model() -> MiniMindForCausalLM:
    config = MiniMindConfig(
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=16,
        max_position_embeddings=8,
        intermediate_size=32,
        dropout=0.0,
    )
    return MiniMindForCausalLM(config)


def build_optimizer(model: MiniMindForCausalLM) -> torch.optim.AdamW:
    return torch.optim.AdamW(
        model.parameters(),
        lr=0.02,
        weight_decay=0.0,
    )


def train_updates(
    model: MiniMindForCausalLM,
    optimizer: torch.optim.AdamW,
    microbatch: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    updates: int,
) -> None:
    model.train()

    for _ in range(updates):
        run_optimization_window(
            model,
            optimizer,
            [microbatch],
            max_grad_norm=1.0,
        )


def observe_loss(
    model: MiniMindForCausalLM,
    microbatch: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> float:
    input_ids, labels, attention_mask = microbatch
    model.eval()

    with torch.no_grad():
        output = model(
            input_ids=input_ids,
            labels=labels,
            attention_mask=attention_mask,
        )

    if output.loss is None:
        raise RuntimeError("model must return a loss for observation")

    return output.loss.item()


def max_model_difference(
    left: MiniMindForCausalLM,
    right: MiniMindForCausalLM,
) -> float:
    differences = [
        (left_tensor - right_tensor).abs().max().item()
        for left_tensor, right_tensor in zip(
            left.state_dict().values(),
            right.state_dict().values(),
            strict=True,
        )
    ]
    return max(differences, default=0.0)


def adam_steps(optimizer: torch.optim.AdamW) -> list[int]:
    return sorted(
        {int(state["step"].item()) for state in optimizer.state.values() if "step" in state}
    )


def max_adam_moment_difference(
    left: torch.optim.AdamW,
    right: torch.optim.AdamW,
) -> float:
    left_states = left.state_dict()["state"]
    right_states = right.state_dict()["state"]
    differences = []

    for parameter_id in left_states:
        for moment_name in ("exp_avg", "exp_avg_sq"):
            difference = (
                left_states[parameter_id][moment_name] - right_states[parameter_id][moment_name]
            )
            differences.append(difference.abs().max().item())

    return max(differences, default=0.0)


def main() -> None:
    torch.manual_seed(17)

    initial_model = build_model()
    continuous_model = copy.deepcopy(initial_model)
    interrupted_model = copy.deepcopy(initial_model)

    continuous_optimizer = build_optimizer(continuous_model)
    interrupted_optimizer = build_optimizer(interrupted_model)

    input_ids = torch.tensor([[1, 5, 6, 7, 2]])
    labels = input_ids.clone()
    attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
    microbatch = (input_ids, labels, attention_mask)

    print("comparison: continuous_40 vs checkpoint_at_20_then_resume_to_40")
    print("checkpoint_fields: ['global_step', 'model', 'optimizer']")
    print("dropout:", initial_model.config.dropout)
    print("scheduler: disabled")

    train_updates(
        continuous_model,
        continuous_optimizer,
        microbatch,
        TOTAL_UPDATES,
    )
    train_updates(
        interrupted_model,
        interrupted_optimizer,
        microbatch,
        CHECKPOINT_STEP,
    )

    checkpoint = {
        "global_step": CHECKPOINT_STEP,
        "model": interrupted_model.state_dict(),
        "optimizer": interrupted_optimizer.state_dict(),
    }

    first_adam_state = next(iter(checkpoint["optimizer"]["state"].values()))
    print("adam_state_fields:", sorted(first_adam_state))
    print("adam_steps_at_save:", adam_steps(interrupted_optimizer))

    with tempfile.TemporaryDirectory() as temporary_directory:
        checkpoint_path = Path(temporary_directory) / "checkpoint.pt"
        torch.save(checkpoint, checkpoint_path)

        resumed_model = build_model()
        resumed_optimizer = build_optimizer(resumed_model)
        restored = torch.load(checkpoint_path, weights_only=True)

        resumed_model.load_state_dict(restored["model"])
        resumed_optimizer.load_state_dict(restored["optimizer"])
        resumed_step = restored["global_step"]

    print("restored_global_step:", resumed_step)
    print("adam_steps_after_load:", adam_steps(resumed_optimizer))

    train_updates(
        resumed_model,
        resumed_optimizer,
        microbatch,
        TOTAL_UPDATES - resumed_step,
    )

    continuous_loss = observe_loss(continuous_model, microbatch)
    resumed_loss = observe_loss(resumed_model, microbatch)
    model_difference = max_model_difference(continuous_model, resumed_model)
    adam_moment_difference = max_adam_moment_difference(
        continuous_optimizer,
        resumed_optimizer,
    )
    continuous_steps = adam_steps(continuous_optimizer)
    resumed_steps = adam_steps(resumed_optimizer)

    print(f"continuous_final_loss={continuous_loss:.9f}")
    print(f"resumed_final_loss={resumed_loss:.9f}")
    print(f"max_model_parameter_abs_diff={model_difference:.10f}")
    print(f"max_adam_moment_abs_diff={adam_moment_difference:.10f}")
    print("continuous_adam_steps:", continuous_steps)
    print("resumed_adam_steps:", resumed_steps)
    print("model_states_match:", model_difference == 0.0)
    print("adam_states_match:", adam_moment_difference == 0.0 and continuous_steps == resumed_steps)


if __name__ == "__main__":
    main()
