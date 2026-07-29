from collections.abc import Sequence

import torch
from torch import Tensor
from torch.nn.utils import clip_grad_norm_
from torch.optim import Optimizer

from minimind_repro.model import MiniMindForCausalLM

Microbatch = tuple[Tensor, Tensor, Tensor]


def run_optimization_window(
    model: MiniMindForCausalLM,
    optimizer: Optimizer,
    microbatches: Sequence[Microbatch],
    *,
    max_grad_norm: float,
) -> float:
    if not microbatches:
        raise ValueError("microbatches must not be empty")

    supervised_token_counts = [labels[..., 1:].ne(-100).sum() for _, labels, _ in microbatches]

    if any(count.item() == 0 for count in supervised_token_counts):
        raise ValueError("each microbatch must contain supervised tokens")

    total_supervised_tokens = torch.stack(supervised_token_counts).sum()
    weighted_losses: list[Tensor] = []

    optimizer.zero_grad(set_to_none=True)

    for (
        input_ids,
        labels,
        attention_mask,
    ), supervised_tokens in zip(
        microbatches,
        supervised_token_counts,
        strict=True,
    ):
        output = model(
            input_ids=input_ids,
            labels=labels,
            attention_mask=attention_mask,
        )

        if output.loss is None:
            raise RuntimeError("model must return a loss during training")

        raw_loss = output.loss
        loss_weight = supervised_tokens.to(dtype=raw_loss.dtype) / total_supervised_tokens

        weighted_loss = raw_loss * loss_weight
        weighted_losses.append(weighted_loss.detach())
        weighted_loss.backward()

    clip_grad_norm_(
        model.parameters(),
        max_grad_norm,
    )
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    return torch.stack(weighted_losses).sum().item()
