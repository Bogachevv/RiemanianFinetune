# LoRA meets Riemannion

[![arXiv](https://img.shields.io/badge/arXiv-2507.12142-b31b1b.svg)](https://arxiv.org/abs/2507.12142v2)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Official LLM implementation for **LoRA meets Riemannion: Muon Optimizer for
Parametrization-independent Low-Rank Adapters**. Riemannion optimizes LoRA
updates directly on the fixed-rank matrix manifold, removing the ambiguity of
the factorization while retaining the memory efficiency of low-rank adapters.

The paper also reports diffusion-model experiments. This repository contains
the **LLM training, initialization, and evaluation code only**.

## Installation

The reference environment uses Python 3.12, PyTorch 2.6, and CUDA 12.4.
[uv](https://docs.astral.sh/uv/) is the recommended environment manager.

```bash
git clone https://github.com/Bogachevv/RiemanianFinetune.git
cd RiemanianFinetune
pipx install uv
uv sync
```

The examples use the gated
[`meta-llama/Meta-Llama-3-8B-Instruct`](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct)
and
[`meta-llama/Llama-3.2-1B-Instruct`](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct)
checkpoints. Request access on Hugging Face and authenticate locally:

```bash
uv run hf auth login
```

Training Llama 3 8B requires a CUDA GPU with enough memory for the selected
batch size. Reduce the per-device batch sizes in the example configs when
necessary.

## Quick start

First, build the commonsense-reasoning dataset used by the examples:

```bash
uv run python dataset_generation/generate_common_reasoning.py \
  dataset_generation/config.yaml \
  datasets/common_reasoning
```

Then run either of the rank-32 configurations:

```bash
./examples/llama-3-8b/riemannion/run.sh
```

```bash
./examples/llama-3-8b/lora/run.sh
```

Both examples execute `FINETUNE` followed by `INFERENCE`, save the adapter and
trainer checkpoints under `artifacts/examples/`, and write test predictions as
Parquet. External experiment tracking is disabled in the example configs.
See [`examples/README.md`](examples/README.md) for the exact outputs and the
equivalent CLI commands, including lower-scale Llama 3.2 1B runs.

For a lower-scale run, use the Llama 3.2 1B examples:

```bash
./examples/llama-3.2-1b/lora/run.sh
./examples/llama-3.2-1b/riemannion/run.sh
```

### Rank convention

The LoRA example uses `LoRA_config.r: 32`. Riemannion represents a rank-`r`
manifold point and its tangent direction using doubled factors, so its PEFT
configuration stores `LoRA_config.r: 64` for an **effective adapter rank of
32**. The doubled value is an implementation detail, not a rank mismatch.
The Llama 3.2 1B examples use effective rank 16: stored rank 16 for LoRA and
stored rank 32 for Riemannion.

## Repository layout

```text
.
├── dataset_generation/       Dataset download and prompt construction
├── examples/                 Portable LoRA/Riemannion configs and notebooks
├── runs/                     Experiment templates and parameter grids
├── scripts/                  Repository-level utilities
├── src/
│   ├── initializers/         LoRA initialization and BackPropRSVD/LOI
│   ├── loggers/              Optional Comet and Weights & Biases callbacks
│   ├── optimizers/           Riemannion and comparison optimizers
│   ├── cli.py                Command-line interface
│   ├── data_preparation.py   Loading processed DatasetDict objects
│   ├── eval.py               Batched deterministic text generation
│   ├── finetune.py           TRL trainer and optimizer construction
│   ├── model_loader.py       Transformers/PEFT model construction
│   └── run_experiment.py     Configuration-driven task dispatcher
├── pyproject.toml
└── run.py                    Backward-compatible CLI entry point
```

The primary flow is:

```text
YAML config
  -> load tokenizer, base model, and PEFT adapter
  -> load a processed Hugging Face DatasetDict from disk
  -> execute tasks in config.tasks order
  -> save adapter/checkpoints and Parquet predictions
```

## Experiment configuration

Run any materialized YAML config with either entry point:

```bash
uv run riemannion path/to/config.yaml
# equivalent
uv run python run.py path/to/config.yaml
```

Important top-level sections are:

| Section | Purpose |
| --- | --- |
| `tasks` | Ordered list of `INITIALIZE`, `FINETUNE`, `VALIDATE`, and/or `INFERENCE` |
| `adapter_config` | PEFT strategy, checkpoint paths, target modules, and LoRA initialization |
| `optimizer_config` | Custom optimizer and its hyperparameters; absent for standard AdamW LoRA |
| `trainer_config` | Arguments forwarded to TRL `SFTConfig` |
| `evaluation_config` | Generation batch size, split count, token limit, and output path |

`VALIDATE` and `INFERENCE` use the same generation code but different dataset
splits: `VALIDATE` predicts the `validation` split, while `INFERENCE` predicts
the `test` split. The integer substituted into `{0}` in `dump_path` is the
task's zero-based position in `tasks`.

### Generating experiment configs

Experiment directories contain:

- `base_config.yml`: a YAML template with placeholders such as `SEED_HERE` and
  `CFG_NO_HERE`;
- `params.json`: one replacement dictionary per run;
- `generate_configs.py`: a local compatibility generator.

The `final/` grids normally contain five parameter dictionaries and therefore
produce `config_1.yaml` through `config_5.yaml`. These configs usually differ
only by random seed. Initialization experiments may also substitute a path to
weights generated in an earlier initialization stage.

Use the repository-level generator from any working directory:

```bash
uv run python scripts/generate_configs.py \
  runs/Llama-3-8b-optimizers/Riemannion-WD-r32/final

uv run python scripts/generate_configs.py \
  runs/Llama-3-8b-optimizers/LoRA-r32/final
```

Generated `config_*.yaml` files are intentionally ignored by git: the tracked
template and parameter grid are the reproducible source of truth. To render
them elsewhere without touching the experiment directory, pass
`--output-dir /path/to/output`.

After generation, run a specific seed with, for example:

```bash
uv run python run.py \
  runs/Llama-3-8b-optimizers/Riemannion-WD-r32/final/config_1.yaml
```

## Dataset generation

Dataset generators download source datasets from the Hugging Face Hub, apply
the selected model's chat template, and save a `datasets.DatasetDict` with
`save_to_disk`. Consequently, dataset generation requires network access and
access to the tokenizer configured in `dataset_generation/config.yaml`.

### Commonsense reasoning

```bash
uv run python dataset_generation/generate_common_reasoning.py \
  dataset_generation/config.yaml \
  datasets/common_reasoning
```

The combined benchmark contains BoolQ, PIQA, SIQA, HellaSwag, WinoGrande,
ARC-Easy, ARC-Challenge, and OpenBookQA. Their training splits are combined;
10% of each training split is held out with seed 42 for `validation`. The
original validation splits are combined as `test`, following the evaluation
setup in the paper.

The normalized columns are:

| Column | Meaning |
| --- | --- |
| `task` | Source benchmark name |
| `text` | Complete chat-formatted training sample including the answer |
| `text_wa_answer` | Generation prompt with the answer removed |
| `correct_answer` | Canonical answer used for downstream scoring |

To generate only one task, add `--select`, for example:

```bash
uv run python dataset_generation/generate_common_reasoning.py \
  dataset_generation/config.yaml datasets/boolq --select BoolQ
```

### MMLU and multilingual MMLU

```bash
# MMLU, zero-shot
uv run python dataset_generation/generate_MMLU.py \
  dataset_generation/config.yaml datasets/mmlu MMLU 0

# MMMLU using the languages listed in dataset_generation/config.yaml
uv run python dataset_generation/generate_MMLU.py \
  dataset_generation/config.yaml datasets/mmmlu MMMLU 0
```

MMLU retains the source metadata and adds chat-formatted `text`; evaluation
splits also receive `text_wa_answer`. The optional final positional argument is
the number of MMLU development examples used for few-shot prompting. MMMLU is
currently restricted to zero-shot prompting.

## Inference output format

Inference results are stored as Apache Parquet files using
`pandas.DataFrame.to_parquet`.

Each file contains all columns from the selected dataset split plus:

| Column | Type | Meaning |
| --- | --- | --- |
| `model_pred` | Parquet struct | Transformers generation result, normally containing `generated_text` |

Read and normalize predictions as follows:

```python
import pandas as pd

predictions = pd.read_parquet(
    "artifacts/examples/riemannion-wd-r32/predictions_task-1.parquet"
)
predictions["prediction_text"] = predictions["model_pred"].map(
    lambda result: result["generated_text"]
)

print(predictions[["task", "correct_answer", "prediction_text"]].head())
```

## Checkpoints and artifacts

For the portable examples, each run directory contains:

```text
artifacts/examples/<run-name>/
├── adapter/                  Final PEFT adapter and tokenizer files
├── checkpoints/              Intermediate Trainer checkpoints
├── initialization/           Saved initial adapter, when configured
└── predictions_task-1.parquet
```

Datasets, artifacts, generated configs, and model weights are excluded from
version control. Keep `base_config.yml` and `params.json` when publishing a new
experiment grid.

## Citation

```bibtex
@article{bogachev2025lora,
  title={LoRA meets Riemannion: Muon Optimizer for Parametrization-independent Low-Rank Adapters},
  author={Bogachev, Vladimir and Aletov, Vladimir and Molozhavenko, Alexander and Bobkov, Denis and Soboleva, Vera and Alanov, Aibek and Rakhuba, Maxim},
  journal={arXiv preprint arXiv:2507.12142},
  year={2025}
}
```

## License

This project is released under the [MIT License](LICENSE).
