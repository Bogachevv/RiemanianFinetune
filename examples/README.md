# LLM examples

This directory contains portable rank-32 configurations derived from the first
seed of the final Llama 3 8B optimizer grids:

- `lora/config.yaml`: standard LoRA with AdamW;
- `riemannion/config.yaml`: Riemannion with weight decay.

Both use seed `23654`, target all attention and MLP projection layers, and run
`FINETUNE` followed by `INFERENCE` on the processed commonsense-reasoning
dataset. Paths are relative to the repository root and experiment tracking is
disabled.

Prepare the environment and dataset as described in the root README, then run:

```bash
./examples/lora/run.sh
./examples/riemannion/run.sh
```

The equivalent commands are:

```bash
uv run python run.py examples/lora/config.yaml
uv run python run.py examples/riemannion/config.yaml
```

Results are written below `artifacts/examples/<run-name>/`. Since inference is
the second task in each config, `{0}` in `dump_path` is replaced by `1`, giving
`predictions_task-1.parquet`.

For Riemannion, PEFT stores doubled factors of size `2r`. Therefore the
Riemannion config uses `LoRA_config.r: 64` to represent effective rank 32.

The two notebooks in this directory illustrate initialization and optimization
internals. They are not required for the command-line examples.

After both runs finish, open `evaluate_predictions.ipynb` to load their
Parquet artifacts and build overall and per-task accuracy tables.
