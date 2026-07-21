import torch

from minimind_repro.data import build_pretrain_example, build_sft_example


def test_pretrain_masks_actual_padding_when_pad_matches_eos():
    input_ids, labels, attention_mask = build_pretrain_example(
        [10, 11],
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=2,
        max_length=6,
    )

    torch.testing.assert_close(input_ids, torch.tensor([1, 10, 11, 2, 2, 2]))
    torch.testing.assert_close(labels, torch.tensor([1, 10, 11, 2, -100, -100]))
    torch.testing.assert_close(
        attention_mask,
        torch.tensor([True, True, True, True, False, False]),
    )


def test_pretrain_truncation_reserves_bos_and_eos():
    input_ids, labels, attention_mask = build_pretrain_example(
        [10, 11, 12, 13, 14],
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
        max_length=4,
    )

    torch.testing.assert_close(input_ids, torch.tensor([1, 10, 11, 2]))
    torch.testing.assert_close(labels, input_ids)
    assert attention_mask.all()


def test_sft_keeps_context_visible_but_only_supervises_assistant_spans():
    conversation = [1, 10, 11, 20, 21, 2, 10, 12, 20, 22, 2]

    input_ids, labels, attention_mask = build_sft_example(
        conversation,
        [(4, 6), (9, 11)],
        pad_token_id=0,
        max_length=13,
    )

    torch.testing.assert_close(
        input_ids,
        torch.tensor([1, 10, 11, 20, 21, 2, 10, 12, 20, 22, 2, 0, 0]),
    )
    torch.testing.assert_close(
        labels,
        torch.tensor([-100, -100, -100, -100, 21, 2, -100, -100, -100, 22, 2, -100, -100]),
    )
    torch.testing.assert_close(
        attention_mask,
        torch.tensor([True] * 11 + [False, False]),
    )


def test_sft_clips_supervision_to_truncated_sequence():
    conversation = [1, 10, 11, 20, 21, 2, 10, 12, 20, 22, 2]

    _, labels, attention_mask = build_sft_example(
        conversation,
        [(4, 6), (9, 11)],
        pad_token_id=0,
        max_length=10,
    )

    supervised_indices = (labels != -100).nonzero().flatten()
    torch.testing.assert_close(supervised_indices, torch.tensor([4, 5, 9]))
    assert attention_mask.all()
