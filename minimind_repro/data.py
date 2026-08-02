from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from torch import Tensor
from torch.utils.data import Dataset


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


class JsonlDataset(Dataset[dict[str, Any]]):
    """Small dependency-free JSONL dataset with worker-safe lazy reads."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"JSONL file does not exist: {self.path}")

        self._offsets: list[tuple[int, int]] = []
        with self.path.open("rb") as file:
            for line_number, line in enumerate(file, start=1):
                if line.strip():
                    self._offsets.append((file.tell() - len(line), line_number))
        self._file: Any | None = None

    def __len__(self) -> int:
        return len(self._offsets)

    def _open_file(self) -> Any:
        if self._file is None:
            self._file = self.path.open("rb")
        return self._file

    def _read_record(self, index: int) -> dict[str, Any]:
        offset, line_number = self._offsets[index]
        file = self._open_file()
        file.seek(offset)
        try:
            record = json.loads(file.readline())
        except json.JSONDecodeError as error:
            raise ValueError(f"invalid JSON at {self.path}:{line_number}") from error
        if not isinstance(record, dict):
            raise ValueError(f"JSONL record is not an object at {self.path}:{line_number}")
        return record

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self._read_record(index)

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_file"] = None
        return state

    def __del__(self) -> None:
        file = getattr(self, "_file", None)
        if file is not None:
            file.close()


def _tokenize_without_special_tokens(tokenizer: Any, text: str) -> list[int]:
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def _pad_ids(
    token_ids: Sequence[int],
    *,
    max_length: int,
    pad_token_id: int,
) -> list[int]:
    return list(token_ids[:max_length]) + [pad_token_id] * max(0, max_length - len(token_ids))


class PretrainDataset(JsonlDataset):
    def __init__(
        self,
        path: str | Path,
        tokenizer: Any,
        *,
        max_length: int = 512,
    ) -> None:
        super().__init__(path)
        if max_length < 2:
            raise ValueError("max_length must leave room for BOS and EOS")
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor, Tensor]:
        record = self._read_record(index)
        text = record.get("text")
        if not isinstance(text, str):
            raise ValueError(f"pretrain record {index} must contain string field 'text'")
        token_ids = _tokenize_without_special_tokens(self.tokenizer, text)
        return build_pretrain_example(
            token_ids,
            bos_token_id=self.tokenizer.bos_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            pad_token_id=self.tokenizer.pad_token_id,
            max_length=self.max_length,
        )


def _parse_json_field(
    value: Any,
    *,
    field_name: str,
    message_index: int,
) -> Any:
    if value is None or not isinstance(value, str):
        return value

    try:
        return json.loads(value)
    except json.JSONDecodeError as error:
        raise ValueError(
            f"message {message_index} field {field_name!r} is not valid JSON"
        ) from error


def _normalize_conversations(
    conversations: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], Any | None]:
    if not isinstance(conversations, list):
        raise ValueError("conversations must be a list")

    normalized: list[dict[str, Any]] = []
    tools: Any | None = None

    allowed_roles = {"system", "user", "assistant", "tool"}

    for message_index, message in enumerate(conversations):
        if not isinstance(message, dict):
            raise ValueError(f"conversation message {message_index} must be an object")

        role = message.get("role")
        if role not in allowed_roles:
            raise ValueError(f"conversation message {message_index} has unsupported role: {role!r}")

        item = dict(message)

        if "tools" in item:
            if role != "system":
                raise ValueError(f"only system messages may contain tools: message {message_index}")

            parsed_tools = _parse_json_field(
                item["tools"],
                field_name="tools",
                message_index=message_index,
            )

            if not isinstance(parsed_tools, list):
                raise ValueError(f"message {message_index} field 'tools' must decode to a list")

            if tools is not None and tools != parsed_tools:
                raise ValueError("multiple system messages contain different tools")

            tools = parsed_tools
            item["tools"] = parsed_tools

        if "tool_calls" in item:
            if role != "assistant":
                raise ValueError(
                    f"only assistant messages may contain tool_calls: message {message_index}"
                )

            parsed_tool_calls = _parse_json_field(
                item["tool_calls"],
                field_name="tool_calls",
                message_index=message_index,
            )

            if not isinstance(parsed_tool_calls, list):
                raise ValueError(
                    f"message {message_index} field 'tool_calls' must decode to a list"
                )

            item["tool_calls"] = parsed_tool_calls

        normalized.append(item)

    return normalized, tools


def _render_conversations(
    tokenizer: Any,
    conversations: list[dict[str, Any]],
) -> str:
    if not hasattr(tokenizer, "apply_chat_template"):
        raise ValueError("tokenizer must provide apply_chat_template for conversation data")

    normalized, tools = _normalize_conversations(conversations)

    return tokenizer.apply_chat_template(
        normalized,
        tokenize=False,
        add_generation_prompt=False,
        tools=tools,
    )


def _assistant_loss_mask(tokenizer: Any, input_ids: Sequence[int], max_length: int) -> list[int]:
    bos_id = _tokenize_without_special_tokens(tokenizer, f"{tokenizer.bos_token}assistant\n")
    eos_id = _tokenize_without_special_tokens(tokenizer, f"{tokenizer.eos_token}\n")
    mask = [0] * len(input_ids)
    cursor = 0
    while cursor < len(input_ids):
        if list(input_ids[cursor : cursor + len(bos_id)]) == bos_id:
            start = cursor + len(bos_id)
            end = start
            while end < len(input_ids):
                if list(input_ids[end : end + len(eos_id)]) == eos_id:
                    break
                end += 1
            for position in range(start, min(end + len(eos_id), max_length)):
                mask[position] = 1
            cursor = end + len(eos_id) if end < len(input_ids) else len(input_ids)
        else:
            cursor += 1
    return mask


class SFTDataset(JsonlDataset):
    def __init__(
        self,
        path: str | Path,
        tokenizer: Any,
        *,
        max_length: int = 768,
    ) -> None:
        super().__init__(path)
        if max_length <= 0:
            raise ValueError("max_length must be positive")
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor, Tensor]:
        record = self._read_record(index)
        conversations = record.get("conversations")
        if not isinstance(conversations, list):
            raise ValueError(f"SFT record {index} must contain 'conversations'")
        prompt = _render_conversations(self.tokenizer, conversations)
        token_ids = _tokenize_without_special_tokens(self.tokenizer, prompt)
        token_ids = _pad_ids(
            token_ids,
            max_length=self.max_length,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        attention_mask = torch.tensor(
            [token_id != self.tokenizer.pad_token_id for token_id in token_ids],
            dtype=torch.bool,
        )
        labels = torch.full((self.max_length,), -100, dtype=torch.long)
        loss_mask = _assistant_loss_mask(self.tokenizer, token_ids, self.max_length)
        labels[torch.tensor(loss_mask, dtype=torch.bool)] = torch.tensor(
            token_ids,
            dtype=torch.long,
        )[torch.tensor(loss_mask, dtype=torch.bool)]
        return torch.tensor(token_ids, dtype=torch.long), labels, attention_mask


def _build_dpo_sequence(
    tokenizer: Any,
    conversations: list[dict[str, Any]],
    *,
    max_length: int,
) -> tuple[Tensor, Tensor, Tensor]:
    prompt = _render_conversations(tokenizer, conversations)
    token_ids = _pad_ids(
        _tokenize_without_special_tokens(tokenizer, prompt),
        max_length=max_length,
        pad_token_id=tokenizer.pad_token_id,
    )
    loss_mask = _assistant_loss_mask(tokenizer, token_ids, max_length)
    input_ids = torch.tensor(token_ids, dtype=torch.long)
    return input_ids[:-1], input_ids[1:], torch.tensor(loss_mask[1:], dtype=torch.bool)


class DPODataset(JsonlDataset):
    def __init__(
        self,
        path: str | Path,
        tokenizer: Any,
        *,
        max_length: int = 1024,
    ) -> None:
        super().__init__(path)
        if max_length < 2:
            raise ValueError("max_length must leave one position for shifted labels")
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        record = self._read_record(index)
        chosen = record.get("chosen")
        rejected = record.get("rejected")
        if not isinstance(chosen, list) or not isinstance(rejected, list):
            raise ValueError(f"DPO record {index} must contain chosen/rejected lists")
        chosen_ids, chosen_labels, chosen_mask = _build_dpo_sequence(
            self.tokenizer,
            chosen,
            max_length=self.max_length,
        )
        rejected_ids, rejected_labels, rejected_mask = _build_dpo_sequence(
            self.tokenizer,
            rejected,
            max_length=self.max_length,
        )
        return {
            "x_chosen": chosen_ids,
            "y_chosen": chosen_labels,
            "mask_chosen": chosen_mask,
            "x_rejected": rejected_ids,
            "y_rejected": rejected_labels,
            "mask_rejected": rejected_mask,
        }
