from collections.abc import Sequence

import torch
from torch import Tensor


def build_pretrain_example(
    token_ids: Sequence[int],
    *,
    bos_token_id: int,
    eos_token_id: int,
    pad_token_id: int,
    max_length: int,
    ignore_index: int = -100,
) -> tuple[Tensor, Tensor, Tensor]:
    if max_length < 2:
        raise ValueError("max_length must leave room for BOS and EOS")

    content_ids = list(token_ids[: max_length - 2])
    sequence = [
        bos_token_id,
        *content_ids,
        eos_token_id,
    ]

    padding_length = max_length - len(sequence)

    input_ids = torch.tensor(
        sequence + [pad_token_id] * padding_length,
        dtype=torch.long,
    )
    attention_mask = torch.tensor(
        [True] * len(sequence) + [False] * padding_length,
        dtype=torch.bool,
    )

    labels = input_ids.clone()
    labels.masked_fill_(~attention_mask, ignore_index)

    return input_ids, labels, attention_mask


def build_sft_example(
    token_ids: Sequence[int],
    supervised_spans: Sequence[tuple[int, int]],
    *,
    pad_token_id: int,
    max_length: int,
    ignore_index: int = -100,
) -> tuple[Tensor, Tensor, Tensor]:
    if max_length <= 0:
        raise ValueError("max_length must be positive")

    for start, end in supervised_spans:
        if not 0 <= start <= end <= len(token_ids):
            raise ValueError("supervised spans must be within token_ids")

    sequence = list(token_ids[:max_length])
    sequence_length = len(sequence)
    padding_length = max_length - sequence_length

    input_ids = torch.tensor(
        sequence + [pad_token_id] * padding_length,
        dtype=torch.long,
    )
    attention_mask = torch.tensor(
        [True] * sequence_length + [False] * padding_length,
        dtype=torch.bool,
    )

    labels = torch.full_like(input_ids, ignore_index)

    for start, end in supervised_spans:
        clipped_end = min(end, sequence_length)

        if start < clipped_end:
            labels[start:clipped_end] = input_ids[start:clipped_end]

    return input_ids, labels, attention_mask
