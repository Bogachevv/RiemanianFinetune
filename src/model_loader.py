import torch
from torch import nn
import torch.nn.functional as F

import transformers
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers import pipeline
from transformers.modeling_utils import load_sharded_checkpoint
from peft import get_peft_model, PeftConfig, LoraConfig, PeftModel, TaskType

from initializers.LoRA_init import hash_tensor, drop_init_args, init_LoRA, save_initialization, split_to_zero, galora_normalize

from omegaconf import OmegaConf
import re


def get_dtype(config):
    torch_dtype = torch.float32
    if config.fp16:
        torch_dtype = torch.float16
    if config.bf16:
        torch_dtype = torch.bfloat16 # The flag bf16 overrides the flag fp16
    
    return torch_dtype


def load_tokenizer(config):
    tokenizer = AutoTokenizer.from_pretrained(
        config.model_name, 
        **OmegaConf.to_object(config.tokenizer_config)
    )
    tokenizer.pad_token = tokenizer.eos_token

    return tokenizer


def load_model(config):
    torch_dtype = get_dtype(config)

    model = AutoModelForCausalLM.from_pretrained(
        config.model_name,
        device_map='auto',
        torch_dtype=torch_dtype,
    )

    return model


def get_total_parameters(model):
    return sum(p.numel() for p in model.parameters())


def get_trainable_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def print_num_trainable(model):
    total_params = get_total_parameters(model)
    trainable_params = get_trainable_parameters(model)
    frac = (float(trainable_params) / total_params) * 100
    
    print(f"trainable: {trainable_params}  |  total: {total_params}  |  trainable(%): {frac:.6f}")


def _get_peft_new(config, model):
    init_args = {}
    ft_strategy = config.adapter_config.ft_strategy
        
    if ft_strategy == 'LoRA':
        adapter_config = OmegaConf.to_object(config.adapter_config.LoRA_config)
        init_args, adapter_config = drop_init_args(adapter_config)

        adapter_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            inference_mode=not config.adapter_config.peft_is_trainable, 
            **adapter_config,
        )
    else:
        raise ValueError('Incorrect FT type')

    model = get_peft_model(model, adapter_config)
    
    print(f"Init args: {init_args}")
    LoRA_hash = init_LoRA(adapter_config, init_args, model)
    print(f"Hashsums for LoRA layers:")
    for layer_name, layer_hash in LoRA_hash.items():
        print(f"\t{layer_name}: {layer_hash}")

    save_initialization(init_args, model)
    model.print_trainable_parameters()

    return model


def _get_peft_pretrained(config, model):
    adapter_pth = config.adapter_config.peft_init_path

    model_adapter = PeftModel.from_pretrained(
        model=model,
        model_id=adapter_pth,
        is_trainable=config.adapter_config.peft_is_trainable,
    )

    adapter_config = OmegaConf.to_object(config.adapter_config.LoRA_config)
    init_args, adapter_config = drop_init_args(adapter_config)
    print(f"Running with init_args:")
    for arg_name, arg_val in init_args.items():
        print(f"{arg_name}={arg_val}")

    if init_args.get('galora_normalize', False):
        gamma = init_args.get('galora_gamma', 16.0)
        galora_normalize(model_adapter, gamma=gamma)

    if init_args.get('split2zero', False):
        split_to_zero(model_adapter, config.adapter_config.LoRA_config)

    return model_adapter


def get_peft(config, model):
    if config.adapter_config.ft_strategy == 'none':
        return model

    if config.adapter_config.peft_pretrained:
        return _get_peft_pretrained(config, model)
    else:
        return _get_peft_new(config, model)


def get_pipeline(config, model, tokenizer):
    torch_dtype = get_dtype(config)

    pl = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        torch_dtype=torch_dtype
    )

    return pl
