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

### Data manifest

Before a server run, prepare a visible manifest for the real JSONL inputs. This does not start training or create a Git commit; it records file sizes, record counts, schema keys, malformed lines, optional token counts, and the current source `HEAD`/worktree state. It does not hash the large data files.

```powershell
uv run python .\experiments\prepare_data_manifest.py `
  --dataset-root .\dataset
```

The default output is `out/manifests/data_manifest.json`. This first pass does not tokenize the full files. Add `--tokenizer .\minimind_repro\tokenizer` only when token counts are needed to freeze a training configuration. Download this manifest together with the training logs and checkpoints.

### Single-device stage runner

After the data manifest and sample audit are complete, the visible runner can execute a real-data Pretrain or SFT stage. It writes a run manifest, JSONL metrics, and an atomic checkpoint for each epoch.

```powershell
uv run python .\experiments\train_stage.py `
  --stage pretrain `
  --data-path .\dataset\pretrain_t2t_mini.jsonl `
  --output-dir .\out\runs\pretrain-baseline
```

Do not use a fixed single sample as the stage input. This runner is intentionally single-device and dense-only for the first baseline; DPO and public evaluation are separate P0 work items.
