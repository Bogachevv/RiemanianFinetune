import model_loader
import data_preparation
import eval
import finetune
import datasets
import transformers
import tqdm

from omegaconf import OmegaConf
from enum import Enum
import numexpr


def get_text_len(item, tokenizer) -> dict:
    text = item['text']
    tokens = tokenizer(item, padding=False, truncation=False)

    return {'text_len': len(tokens)}


def warmup_ds(ds: datasets.Dataset, use_tqdm: bool = True) -> None:
    ds_iter = tqdm.tqdm(ds) if use_tqdm else ds

    for _ in ds_iter:
        pass


def prepare_ds_for_bench(ds: datasets.Dataset, tokenizer) -> datasets.Dataset:
    ds = ds.map(get_text_len, fn_kwargs={'tokenizer': tokenizer})
    ds = ds.sort(column_names='text_len', reverse=True, keep_in_memory=True)

    warmup_ds(ds)

    return ds


def warmup_trainer(trainer: transformers.Trainer, warmup_steps: int) -> None:
    if warmup_steps == 0:
        return

    num_train_epochs = trainer.args.num_train_epochs
    max_steps = trainer.args.max_steps

    trainer.args.num_train_epochs = None
    trainer.args.max_steps = warmup_steps

    print(f"Running warmup for {warmup_steps} steps")
    trainer.train()

    trainer.args.num_train_epochs = num_train_epochs
    trainer.args.max_steps = max_steps


# def benchmark_initialize(config, model, tokenizer, train_dataset, val_dataset=None):    
#     trainer = finetune.get_initialization_trainer(config, model, tokenizer, train_dataset, val_dataset)
#     trainer.train()


def benchmark_finetune(config, model, tokenizer, train_dataset):
    train_dataset = prepare_ds_for_bench(train_dataset, tokenizer)
    
    trainer = finetune.get_trainer(config, model, tokenizer, train_dataset, None)
    
    warmup_steps = config.get('warmup_steps', 0)
    warmup_trainer(trainer=trainer, warmup_steps=warmup_steps)
    
    trainer.train()


def run(cfg_path: str):
    OmegaConf.register_new_resolver('eval', lambda expr: numexpr.evaluate(expr).item(), replace=True)
    config = OmegaConf.load(cfg_path)

    tokenizer = model_loader.load_tokenizer(config)
    model = model_loader.load_model(config)
    model = model_loader.get_peft(config, model)
    dataset = data_preparation.load_dataset(config)

    benchmark_finetune(
        config=config,
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset['train']
    )
