"""Create a visible manifest for real MiniMind JSONL data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from minimind_repro.manifest import build_data_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        required=True,
        help="directory containing the real JSONL files",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("out/manifests/data_manifest.json"),
        help="manifest output path",
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        help="optional tokenizer directory for token counts",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    dataset_root = args.dataset_root.resolve()
    if not dataset_root.is_dir():
        raise SystemExit(f"dataset directory does not exist: {dataset_root}")

    tokenizer = None
    if args.tokenizer is not None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)

    manifest = build_data_manifest(
        repo_root=repo_root,
        dataset_root=dataset_root,
        tokenizer=tokenizer,
    )
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"manifest: {output}")
    for summary in manifest["files"]:
        token_suffix = f", tokens={summary['token_count']}" if "token_count" in summary else ""
        print(
            f"{summary['path']}: records={summary['records']}, "
            f"bytes={summary['bytes']}{token_suffix}, "
            f"malformed={len(summary['malformed_lines'])}"
        )


if __name__ == "__main__":
    main()
