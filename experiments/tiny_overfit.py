import torch

from minimind_repro.config import MiniMindConfig
from minimind_repro.model import MiniMindForCausalLM
from minimind_repro.train import run_optimization_window

OBSERVED_STEPS = {1, 2, 5, 10, 20, 30, 40}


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


def main() -> None:
    torch.manual_seed(17)

    model = build_model()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.02,
        weight_decay=0.0,
    )

    input_ids = torch.tensor([[1, 5, 6, 7, 2]])
    labels = input_ids.clone()
    attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
    microbatch = (input_ids, labels, attention_mask)

    print("input_ids:", input_ids[0].tolist())
    print("next_token_targets:", labels[0, 1:].tolist())
    print("dropout:", model.config.dropout)
    print("optimizer: AdamW(lr=0.02, weight_decay=0.0)")

    first_loss: float | None = None

    model.train()
    for step in range(1, 41):
        loss = run_optimization_window(
            model,
            optimizer,
            [microbatch],
            max_grad_norm=1.0,
        )

        if first_loss is None:
            first_loss = loss
        if step in OBSERVED_STEPS:
            print(f"step={step:02d} loss_before_update={loss:.6f}")

    model.eval()
    with torch.no_grad():
        output = model(
            input_ids=input_ids,
            labels=labels,
            attention_mask=attention_mask,
        )

    if output.loss is None:
        raise RuntimeError("model must return a loss for the final observation")
    if first_loss is None:
        raise RuntimeError("the training loop did not run")

    final_loss = output.loss.item()
    predictions = output.logits[0, :-1].argmax(dim=-1).tolist()
    targets = labels[0, 1:].tolist()

    print(f"final_loss_after_40_updates={final_loss:.6f}")
    print("next_token_predictions:", predictions)
    print("loss_decreased:", final_loss < first_loss)
    print("predictions_match_targets:", predictions == targets)


if __name__ == "__main__":
    main()
