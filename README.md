# MiniMind-Repro

Hands-on reproduction of the [MiniMind](https://github.com/jingyaogong/minimind) training pipeline — model architecture, pretraining, SFT, and post-training — built from an empty repository.

## Environment

### Requirements

- **Python 3.13** — on Windows, use the [python.org](https://www.python.org/downloads/) installer (uv-managed Python builds may fail to launch on some Windows setups)
- **[uv](https://docs.astral.sh/uv/)** — dependency and environment management
- **CPU is enough locally** — architecture work and forward-pass verification run on CPU; actual training targets a rented CUDA GPU (single RTX 3090/4090 class)

### Setup

```bash
git clone https://github.com/Anle-He/minimind-repro
cd minimind-repro
uv sync
```

`uv sync` creates `.venv` and installs everything, including dev tools. Note that the single `torch` dependency resolves to the CPU build on Windows and the CUDA build on Linux (PyPI wheel defaults), so the same `pyproject.toml` works both locally and on a cloud GPU instance with no extra index configuration.

### Code quality

```bash
uv run ruff format --check .
uv run ruff check .
```

### Data & outputs

- `dataset/` — training data (jsonl, downloaded separately; download links will be added when the data pipeline lands)
- `out/` — checkpoints, logs, exported weights

Both directories are created on demand and git-ignored.
