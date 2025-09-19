import model_loader
import data_preparation
import eval
import finetune
import datasets

from omegaconf import OmegaConf
from enum import Enum
import numexpr


def get_text_len(item, tokenizer) -> dict:
    text = item['text']
    tokens = tokenizer(item, padding=False, truncation=False)

    return {'text_len': len(tokens)}


def prepare_ds_for_bench(ds: datasets.Dataset, tokenizer) -> datasets.Dataset:
    ds = ds.map(get_text_len, fn_kwargs={'tokenizer': tokenizer})
    ds = ds.sort(column_names='text_len', reverse=True, keep_in_memory=True)

    return ds


def benchmark_initialize(config, model, tokenizer, train_dataset, val_dataset=None):
    max_shard_size = config.get('save_shard_size', '5GB')
    print(f"Max shard size: {max_shard_size}")
    
    trainer = finetune.get_initialization_trainer(config, model, tokenizer, train_dataset, val_dataset)
    trainer.train()


def benchmark_finetune(config, model, tokenizer, train_dataset, val_dataset):
    max_shard_size = config.get('save_shard_size', '5GB')
    print(f"Max shard size: {max_shard_size}")
    
    trainer = finetune.get_trainer(config, model, tokenizer, train_dataset, val_dataset)
    trainer.train()


def run(cfg_path: str):
    OmegaConf.register_new_resolver('eval', lambda expr: numexpr.evaluate(expr).item(), replace=True)
    config = OmegaConf.load(cfg_path)

    run_tasks(config)
