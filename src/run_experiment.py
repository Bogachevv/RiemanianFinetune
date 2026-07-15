"""Configuration-driven training and inference workflow."""

from __future__ import annotations

from enum import Enum
from pathlib import Path

import numexpr
from omegaconf import OmegaConf

from . import data_preparation, eval, finetune, model_loader


class Task(Enum):
    INFERENCE = 1
    FINETUNE = 2
    VALIDATE = 3
    INITIALIZE = 4


def run_initialize(config, model, tokenizer, train_dataset, val_dataset=None):
    max_shard_size = config.get("save_shard_size", "5GB")
    print(f"Max shard size: {max_shard_size}")

    trainer = finetune.get_initialization_trainer(
        config, model, tokenizer, train_dataset, val_dataset
    )
    trainer.train()

    output_path = Path(config.adapter_config.peft_pretrained_path)
    output_path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_path, max_shard_size=max_shard_size)
    tokenizer.save_pretrained(output_path)


def run_finetune(config, model, tokenizer, train_dataset, val_dataset):
    max_shard_size = config.get("save_shard_size", "5GB")
    print(f"Max shard size: {max_shard_size}")

    trainer = finetune.get_trainer(config, model, tokenizer, train_dataset, val_dataset)
    trainer.train()

    if config.adapter_config.get("merge_tuned", False):
        model = model.merge_and_unload(progressbar=True, safe_merge=True)

    output_path = Path(config.adapter_config.peft_pretrained_path)
    output_path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_path, max_shard_size=max_shard_size)
    tokenizer.save_pretrained(output_path)


def run_inference(config, pipeline, test_dataset, task_idx=None, path=None):
    predictions = eval.make_preds(config, pipeline, test_dataset)

    output_template = config.evaluation_config.get("dump_path") if path is None else path
    if not output_template:
        raise ValueError("evaluation_config.dump_path must be set for inference")

    task_idx = 0 if task_idx is None else task_idx
    output_path = Path(str(output_template).format(task_idx))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_parquet(output_path, index=False)
    print(f"Saved {len(predictions)} predictions to {output_path}")


def run_tasks(config):
    tokenizer = model_loader.load_tokenizer(config)
    model = model_loader.get_peft(config, model_loader.load_model(config))
    dataset = data_preparation.load_dataset(config)

    for index, task in enumerate(config.tasks):
        print(f"Running task {index}: {task}")
        task = Task[task] if isinstance(task, str) else task

        if task is Task.INFERENCE:
            pipeline = model_loader.get_pipeline(config, model, tokenizer)
            run_inference(config, pipeline, dataset["test"], task_idx=index)
        elif task is Task.VALIDATE:
            pipeline = model_loader.get_pipeline(config, model, tokenizer)
            run_inference(config, pipeline, dataset["validation"], task_idx=index)
        elif task is Task.FINETUNE:
            run_finetune(config, model, tokenizer, dataset["train"], dataset["validation"])
        elif task is Task.INITIALIZE:
            run_initialize(config, model, tokenizer, dataset["train"], dataset["validation"])
        else:
            raise ValueError(f"Unsupported task: {task}")


def run(cfg_path: str | Path):
    OmegaConf.register_new_resolver(
        "eval", lambda expression: numexpr.evaluate(expression).item(), replace=True
    )
    run_tasks(OmegaConf.load(cfg_path))
