"""Build reproducibility manifests for MiniMind data and source state."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def _git_output(repo_root: Path, *args: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=repo_root,
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def git_state(repo_root: Path) -> dict[str, Any]:
    status = _git_output(repo_root, "status", "--porcelain")
    diff = _git_output(repo_root, "diff", "--binary")
    return {
        "head": _git_output(repo_root, "rev-parse", "HEAD"),
        "worktree_dirty": bool(status),
        "tracked_status": status.splitlines() if status else [],
        "untracked_paths": [
            line[3:] for line in (status.splitlines() if status else []) if line.startswith("?? ")
        ],
        "tracked_diff_sha256": (hashlib.sha256(diff.encode("utf-8")).hexdigest() if diff else None),
    }


def _count_text_tokens(tokenizer: Any, text: str) -> int:
    encoded = tokenizer(text, add_special_tokens=False)
    return len(encoded["input_ids"])


def _count_record_tokens(tokenizer: Any, record: dict[str, Any]) -> int:
    if isinstance(record.get("text"), str):
        return _count_text_tokens(tokenizer, record["text"])

    conversations = record.get("conversations")
    if isinstance(conversations, list):
        if hasattr(tokenizer, "apply_chat_template"):
            try:
                encoded = tokenizer.apply_chat_template(
                    conversations,
                    tokenize=True,
                    add_generation_prompt=False,
                )
                return len(encoded)
            except (TypeError, ValueError):
                pass
        return sum(
            _count_text_tokens(tokenizer, message.get("content", ""))
            for message in conversations
            if isinstance(message, dict) and isinstance(message.get("content"), str)
        )

    total = 0
    for key in ("chosen", "rejected"):
        messages = record.get(key)
        if isinstance(messages, list):
            if hasattr(tokenizer, "apply_chat_template"):
                try:
                    encoded = tokenizer.apply_chat_template(
                        messages,
                        tokenize=True,
                        add_generation_prompt=False,
                    )
                    total += len(encoded)
                    continue
                except (TypeError, ValueError):
                    pass
            total += sum(
                _count_text_tokens(tokenizer, message.get("content", ""))
                for message in messages
                if isinstance(message, dict) and isinstance(message.get("content"), str)
            )
    return total


def summarize_jsonl(path: Path, tokenizer: Any | None = None) -> dict[str, Any]:
    record_count = 0
    malformed_lines: list[int] = []
    top_level_keys: Counter[str] = Counter()
    token_count = 0

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                malformed_lines.append(line_number)
                continue
            if not isinstance(record, dict):
                malformed_lines.append(line_number)
                continue
            record_count += 1
            top_level_keys.update(record.keys())
            if tokenizer is not None:
                token_count += _count_record_tokens(tokenizer, record)

    summary: dict[str, Any] = {
        "path": path.name,
        "bytes": path.stat().st_size,
        "records": record_count,
        "top_level_keys": sorted(top_level_keys),
        "malformed_lines": malformed_lines,
    }
    if tokenizer is not None:
        summary["token_count"] = token_count
    return summary


def build_data_manifest(
    *,
    repo_root: Path,
    dataset_root: Path,
    tokenizer: Any | None = None,
) -> dict[str, Any]:
    files = sorted(dataset_root.rglob("*.jsonl"))
    if not files:
        raise FileNotFoundError(f"no JSONL files found below {dataset_root}")

    return {
        "manifest_version": 2,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "source": git_state(repo_root),
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
        },
        "dataset_root": str(dataset_root),
        "token_count_mode": "enabled" if tokenizer is not None else "disabled",
        "files": [summarize_jsonl(path, tokenizer) for path in files],
    }
