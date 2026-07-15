import torch
from torch import nn
import torch.nn.functional as F

import transformers
from trl import SFTConfig, SFTTrainer, DataCollatorForCompletionOnlyLM
from .loggers import load_lora_logger, load_riemannianlora_logger

from omegaconf import OmegaConf
import re
from typing import Union, Optional

import peft
import peft.tuners
import peft.tuners.lora
from peft.tuners.lora import LoraLayer

from .initializers.optimal_projection import RSVD
from .optimizers.LoRADoneRite import LoRARite
from .optimizers.LoraQR import LoraQR
from .optimizers.Muon import Muon
from .optimizers.NoOptimizer import NoOptimizer
from .optimizers.PseudoAdaGrad import PseudoAdaGrad
from .optimizers.RPreconditioned import RPrecAdamW
from .optimizers.RiemannianLoRA import RiemannianLora, RiemannianSGD, Riemannion


def get_LoRA_plus(optimizer_config, model) -> tuple[torch.optim.Optimizer, dict]:
    """
    :return: optimizer_cls_and_kwargs for Trainer
    """

    lora_A_lr = optimizer_config['lr']
    lora_B_lr = lora_A_lr * optimizer_config['B_lr_scale']
    
    filter_re = re.compile(f'lora_A')
    lora_A_params = {
        "params": [
            param for name, param in model.named_parameters() if (param.requires_grad and filter_re.findall(name))
        ],
        "lr": lora_A_lr,
    }

    filter_re = re.compile(f'lora_B')
    lora_B_params = {
        "params": [
            param for name, param in model.named_parameters() if (param.requires_grad and filter_re.findall(name))
        ],
        "lr": lora_B_lr,
    }

    param_groups = [lora_A_params, lora_B_params]

    optimizer = torch.optim.AdamW
    optim_kwargs = {'params': param_groups}
    return optimizer, optim_kwargs


def get_Riemannian_LoRA(optimizer_config: dict, model) -> tuple[torch.optim.Optimizer, dict]:
    """
    :return: optimizer_cls_and_kwargs for Trainer
    """

    param_groups = []
    adapter_name = 'default'

    for name, layer in model.named_modules():
        if not isinstance(layer, LoraLayer):
            continue

        lora_A = layer.lora_A[adapter_name].weight
        lora_B = layer.lora_B[adapter_name].weight

        lora_A = ('lora_A.weight', lora_A)
        lora_B = ('lora_B.weight', lora_B)
        
        param_groups.append({
            "params": [lora_A, lora_B]
        })
    
    optim_kwargs = optimizer_config.copy()
    optim_kwargs['params'] = param_groups

    return RiemannianLora, optim_kwargs


def get_Riemannian_SGD(optimizer_config: dict, model) -> tuple[torch.optim.Optimizer, dict]:
    _, optim_kwargs = get_Riemannian_LoRA(optimizer_config, model)

    return RiemannianSGD, optim_kwargs


def get_Riemannion(optimizer_config: dict, model) -> tuple[torch.optim.Optimizer, dict]:
    _, optim_kwargs = get_Riemannian_LoRA(optimizer_config, model)

    return Riemannion, optim_kwargs



def get_pseudo_adagrad(optimizer_config: dict, model) -> tuple[torch.optim.Optimizer, dict]:
    param_groups = []
    adapter_name = 'default'

    for name, layer in model.named_modules():
        if not isinstance(layer, LoraLayer):
            continue

        lora_A = layer.lora_A[adapter_name].weight
        lora_B = layer.lora_B[adapter_name].weight

        lora_A = ('lora_A.weight', lora_A)
        lora_B = ('lora_B.weight', lora_B)
        
        param_groups.append({
            "params": [lora_A, lora_B]
        })
    
    optim_kwargs = optimizer_config.copy()
    optim_kwargs['params'] = param_groups

    return PseudoAdaGrad, optim_kwargs


def get_muon(optimizer_config: dict, model) -> tuple[torch.optim.Optimizer, dict]:
    optim_kwargs = optimizer_config.copy()
    optim_kwargs['muon_params'] = (p for p in model.parameters() if p.requires_grad == True)

    return Muon, optim_kwargs


def get_LoRA_RITE(optimizer_config: dict, model) -> tuple[torch.optim.Optimizer, dict]:
    params = []
    adapter_name = 'default'

    for name, layer in model.named_modules():
        if not isinstance(layer, LoraLayer):
            continue

        lora_A = layer.lora_A[adapter_name].weight
        lora_B = layer.lora_B[adapter_name].weight

        params.append(lora_A)
        params.append(lora_B)
    
    optim_kwargs = optimizer_config.copy()
    optim_kwargs['params'] = params

    return LoRARite, optim_kwargs


def get_RPrecAdamW(optimizer_config: dict, model) -> tuple[torch.optim.Optimizer, dict]:
    params = []
    adapter_name = 'default'

    for name, layer in model.named_modules():
        if not isinstance(layer, LoraLayer):
            continue

        lora_A = layer.lora_A[adapter_name].weight
        lora_B = layer.lora_B[adapter_name].weight

        params.append(lora_A)
        params.append(lora_B)
    
    optim_kwargs = optimizer_config.copy()
    optim_kwargs['params'] = params

    return RPrecAdamW, optim_kwargs


def get_optimizer_cls_and_kwargs(config, model) -> Optional[tuple[torch.optim.Optimizer, dict]]:
    name2optim = {
        'LoRA_plus': get_LoRA_plus,
        'LoRA_RITE': get_LoRA_RITE,
        'LoRA_Riemanian': get_Riemannian_LoRA,
        'SGD_Riemannian': get_Riemannian_SGD,
        'Riemannion': get_Riemannion,
        'PseudoAdaGrad': get_pseudo_adagrad,
        'Muon': get_muon,
        'RPrecAdamW': get_RPrecAdamW,
    }

    optimizer_config = config.get('optimizer_config', None)
    if optimizer_config is None:
        return None
    
    optim_name = optimizer_config['optim']
    
    if optim_name not in name2optim:
        raise ValueError(f"Unknown optimizer name: {optim_name}. Supported: {name2optim.keys()}")
    configurator = name2optim[optim_name]

    optim_kwargs = dict(optimizer_config)
    del optim_kwargs['optim'] # remove optimizer name from kwargs

    optim_cls, optim_kwargs = configurator(optim_kwargs, model)

    print(
        f"Running with custom optimizer: {optim_cls}\nWith kwargs:\n\t", 
        '\n\t'.join(map(
            lambda itm: f"{itm[0]}: {itm[1]}",
            optim_kwargs.items()
        ))
    )

    return optim_cls, optim_kwargs


def get_trainer(config, model, tokenizer, train_dataset, val_dataset):
    training_args = SFTConfig(
        **OmegaConf.to_object(config.trainer_config),
    )

    optimizer_cls_and_kwargs = get_optimizer_cls_and_kwargs(config, model)
    
    if config.get('val_ds_size', None):
        if config.get('val_ds_seed', None) is not None:
            val_dataset = val_dataset.shuffle(config.val_ds_seed)
        
        val_dataset = val_dataset.select(
            range(config.val_ds_size)
        )
        
    # response_template = '<|start_header_id|>assistant<|end_header_id|>'
    response_template = config.get('response_template', '<|start_header_id|>assistant<|end_header_id|>')

    print(f"WARNING: Collator response_template is fixed to {response_template}")
    collator = DataCollatorForCompletionOnlyLM(response_template, tokenizer=tokenizer)

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        optimizer_cls_and_kwargs=optimizer_cls_and_kwargs,
        data_collator=collator,
    )

    report_to = config.get('report_to', 'wandb')

    if config.get('detailed_lora_logs', False):
        lora_callback_cls = load_lora_logger(report_to)
        lora_callback = lora_callback_cls(model, config)
        trainer.add_callback(lora_callback)
    
    if config.get('detailed_riemannian_logs', False):
        riemannian_callback_cls = load_riemannianlora_logger(report_to)
        riemannian_callback = riemannian_callback_cls(model, config, consistency_check=False)
        trainer.add_callback(riemannian_callback)
    
    if config.get('lora_qr', False):
        qr_callback = LoraQR(model=model, active_adapter='default')
        trainer.add_callback(qr_callback)

    return trainer

def get_initialization_trainer(config, model, tokenizer, train_dataset, val_dataset):
    training_args = SFTConfig(
        **OmegaConf.to_object(config.trainer_config),
    )

    optimizer_cls_and_kwargs = (NoOptimizer, {})
    
    init_config = config.init_config
    target_rank = init_config['target_rank']
    q = init_config['q']
    batch_size = init_config['batch_size']
    is_riemannian = init_config['is_riemannian']

    # response_template = '<|start_header_id|>assistant<|end_header_id|>'
    response_template = config.get('response_template', '<|start_header_id|>assistant<|end_header_id|>')

    print(f"WARNING: Collator response_template is fixed to {response_template}")
    collator = DataCollatorForCompletionOnlyLM(response_template, tokenizer=tokenizer)

    train_dataset = train_dataset.shuffle(42).select(range(batch_size))
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        optimizer_cls_and_kwargs=optimizer_cls_and_kwargs,
        data_collator=collator,
    )

    init_callback = RSVD(
        model=model,
        target_rank=target_rank,
        q=q,
        is_riemannian=is_riemannian,
    )
    trainer.add_callback(init_callback)

    return trainer
