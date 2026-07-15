# LLM examples

This directory contains portable configurations derived from the first seed of
the final optimizer grids.

### Llama 3 8B, effective rank 32

- `llama-3-8b/lora/config.yaml`: standard LoRA;
- `llama-3-8b/riemannion/config.yaml`: Riemannion with weight decay.

### Llama 3.2 1B, effective rank 16

- `llama-3.2-1b/lora/config.yaml`: standard LoRA;
- `llama-3.2-1b/riemannion/config.yaml`: Riemannion with weight decay.

All configurations use seed `23654`, target all attention and MLP projection
layers, and run `FINETUNE` followed by `INFERENCE` on the processed
commonsense-reasoning dataset. Paths are relative to the repository root and
experiment tracking is disabled.

Prepare the environment and dataset as described in the root README, then run:

```bash
./examples/llama-3-8b/lora/run.sh
./examples/llama-3-8b/riemannion/run.sh

# Lower-scale Llama 3.2 1B examples
./examples/llama-3.2-1b/lora/run.sh
./examples/llama-3.2-1b/riemannion/run.sh
```

The equivalent commands are:

```bash
uv run python run.py examples/llama-3-8b/lora/config.yaml
uv run python run.py examples/llama-3-8b/riemannion/config.yaml
uv run python run.py examples/llama-3.2-1b/lora/config.yaml
uv run python run.py examples/llama-3.2-1b/riemannion/config.yaml
```

Results are written below `artifacts/examples/`. Since inference is the second
task in each config, `{0}` in `dump_path` is replaced by `1`, giving
`predictions_task-1.parquet` in the corresponding run directory.

For Riemannion, PEFT stores doubled factors of size `2r`. Therefore the
8B Riemannion config uses `LoRA_config.r: 64` to represent effective rank 32,
and the 1B config uses `LoRA_config.r: 32` to represent effective rank 16.

The two notebooks in this directory illustrate initialization and optimization
internals. They are not required for the command-line examples.

After both 8B runs finish, open `evaluate_predictions.ipynb` to load their
Parquet artifacts and build overall and per-task accuracy tables.
