import torch
from torch import nn
import torch.nn.functional as F

import transformers
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers import pipeline
from transformers.modeling_utils import load_sharded_checkpoint
from peft import get_peft_model, PeftConfig, LoraConfig, PeftModel, TaskType
from peft.tuners.tuners_utils import check_target_module_exists

from omegaconf import OmegaConf
import re
from typing import Literal

__all__ = ['hash_tensor', 'init_LoRA', 'drop_init_args', 'split_to_zero']


@torch.no_grad()
def hash_tensor(tensor):
    return hash(tuple(tensor.reshape(-1).tolist()))


@torch.no_grad()
def _init_kaiming(init_args, model, factor: Literal['A', 'B']):
    if factor == 'A':
        kaiming_pattern = re.compile(r'.lora_A$')
        zero_pattern = re.compile(r'.lora_B$')
    elif factor == 'B':
        kaiming_pattern = re.compile(r'.lora_B$')
        zero_pattern = re.compile(r'.lora_A$')
    else:
        raise ValueError(f'Incorrect {factor=}')
    
    seed = init_args.get('init_seed', 42)
    if torch.cuda.is_available():
        g = torch.cuda.manual_seed_all(seed)
    else:
        g = torch.manual_seed(seed)

    for layer_name, layer in model.named_modules():
        if kaiming_pattern.findall(layer_name):
            # initialize A the same way as the default for nn.Linear and B to zero
            # https://github.com/microsoft/LoRA/blob/a0a92e0f26c067cf94747bdbf1ce73793fa44d19/loralib/layers.py#L124
            nn.init.kaiming_uniform_(layer.default.weight, a=5 ** 0.5, generator=g)
        elif zero_pattern.findall(layer_name):
            nn.init.zeros_(layer.default.weight)


@torch.no_grad()
def _init_st(init_args, model, factor: Literal['A', 'B', 'both']):
    if factor == 'A':
        st_pattern = re.compile(r'.lora_A$')
        zero_pattern = re.compile(r'.lora_B$')
    elif factor == 'B':
        st_pattern = re.compile(r'.lora_B$')
        zero_pattern = re.compile(r'.lora_A$')
    elif factor == 'both':
        st_pattern = re.compile(r'.lora_[AB]$')
        zero_pattern = None
    else:
        raise ValueError(f'Incorrect {factor=}')
    
    seed = init_args.get('init_seed', 42)
    if torch.cuda.is_available():
        g = torch.cuda.manual_seed_all(seed)
    else:
        g = torch.manual_seed(seed)

    for layer_name, layer in model.named_modules():
        if st_pattern.findall(layer_name):
            nn.init.orthogonal_(layer.default.weight, gain=1, generator=g)
        elif (zero_pattern is not None) and zero_pattern.findall(layer_name):
            nn.init.zeros_(layer.default.weight)


@torch.no_grad()
def _init_riemannian(init_args, model):
    lora_A_pattern = re.compile(r'.lora_A$')
    lora_B_pattern = re.compile(r'.lora_B$')

    seed = init_args.get('init_seed', 42)
    if torch.cuda.is_available():
        g = torch.cuda.manual_seed_all(seed)
    else:
        g = torch.manual_seed(seed)

    for layer_name, layer in model.named_modules():
        if lora_A_pattern.findall(layer_name):
            r, m = layer['default'].weight.shape
            r = r // 2

            A_params = layer['default'].weight.new_empty(size=(r, m))
            nn.init.orthogonal_(A_params, gain=1.0, generator=g)
            A_params = torch.cat([A_params, torch.zeros_like(A_params)], dim=0)

            layer['default'].weight.copy_(A_params)
        elif lora_B_pattern.findall(layer_name):
            n, r = layer['default'].weight.shape
            r = r // 2

            B_gain_npwr = init_args.get('B_gain_npwr', None)
            B_gain_rpwr = init_args.get('B_gain_rpwr', None)
            B_gain_mult = init_args.get('B_gain_mult', 1.0)
            gain = B_gain_mult

            if B_gain_npwr is not None:
                gain = gain * (n ** B_gain_npwr)
            if B_gain_rpwr is not None:
                gain = gain * (r ** B_gain_rpwr)
            print(f"Riemannian initialization gain for {layer_name} is {gain=:3.3e}")

            B_params = layer['default'].weight.new_empty(size=(n, r))
            nn.init.orthogonal_(B_params, gain=1.0, generator=g)
            B_params = torch.cat([B_params * gain, B_params], dim=1)

            layer['default'].weight.copy_(B_params)


@torch.no_grad()
def normalize_riemannian(init_args, model):
    lora_A_pattern = re.compile(r'.lora_A$')
    lora_B_pattern = re.compile(r'.lora_B$')

    for layer_name, layer in model.named_modules():
        if lora_B_pattern.findall(layer_name):
            n, r = layer['default'].weight.shape
            r = r // 2
            B_params = layer['default'].weight # (n, 2r)

            B_gain_npwr = init_args.get('B_gain_npwr', None)
            B_gain_rpwr = init_args.get('B_gain_rpwr', None)
            B_gain_mult = init_args.get('B_gain_mult', 1.0)
            gain = B_gain_mult

            if B_gain_npwr is not None:
                gain = gain * (n ** B_gain_npwr)
            if B_gain_rpwr is not None:
                gain = gain * (r ** B_gain_rpwr)
            print(f"Riemannian normalization gain for {layer_name} is {gain=:3.3e}")

            B_params[:, :r] *= gain
            layer['default'].weight.copy_(B_params)


def _freeze_A(init_args, model):
    A_pattern = re.compile(r'.lora_A$')
    for layer_name, layer in model.named_modules():
        if A_pattern.findall(layer_name):
            layer.default.weight.requires_grad_(False)


def _freeze_B(init_args, model):
    B_pattern = re.compile(r'.lora_B$')
    for layer_name, layer in model.named_modules():
        if B_pattern.findall(layer_name):
            layer.default.weight.requires_grad_(False)


@torch.no_grad()
def _split_layer_to_zero(lora_layer: nn.Module, adapter_name: str = 'default'):
    W_0 = lora_layer.base_layer.weight
    lora_A = lora_layer.lora_A[adapter_name].weight
    lora_B = lora_layer.lora_B[adapter_name].weight

    scaling = lora_layer.scaling[adapter_name]
    dW = scaling * (lora_B @ lora_A)
    new_W = W_0 - dW
    W_0.copy_(new_W)


@torch.no_grad()
def split_to_zero(model: nn.Module, lora_config):
    print(f"Splitting weights to zero: W = (W_0 - LoRA) + LoRA")

    for module_name, module in model.named_modules():
        if not check_target_module_exists(lora_config, module_name): continue

        _split_layer_to_zero(module)


@torch.no_grad()
def _get_LoRA_hashsums(init_args, model) -> dict[str, int]:
    name_pattern = re.compile(r'.lora_[AB]$')
    hashsums = {}

    for layer_name, layer in model.named_modules():
        if name_pattern.findall(layer_name):
            hashsums[layer_name] = hash_tensor(layer.default.weight)
    
    return hashsums


@torch.no_grad()
def init_LoRA(adapter_config, init_args, model) -> dict[str, int]:
    '''
        Init LoRA weights

        :return: Hashsums for all LoRA layers
    '''

    if 'init_strategy' in init_args:
        strategy = init_args['init_strategy']
        print(f"Initializing LoRA with {strategy}")
        if strategy == 'kaiming_A':
            _init_kaiming(init_args, model, factor='A')
        elif strategy == 'kaiming_B':
            _init_kaiming(init_args, model, factor='B')
        elif strategy == 'orthogonal_A':
            _init_st(init_args, model, factor='A')
        elif strategy == 'orthogonal_B':
            _init_st(init_args, model, factor='B')
        elif strategy == 'orthogonal_both':
            _init_st(init_args, model, factor='both')
        elif strategy == 'riemannian':
            _init_riemannian(init_args, model)
        else:
            raise ValueError(f'Incorrect {strategy=}')
    
    if 'freeze' in init_args:
        freeze = init_args['freeze']
        print(f"Freezing the factor {freeze}")
        if freeze == 'A':
            _freeze_A(freeze, model)
        elif freeze == 'B':
            _freeze_B(freeze, model)

    hashsums = _get_LoRA_hashsums(init_args, model)

    if init_args.get('split2zero', False):
        split_to_zero(model, adapter_config)

    return hashsums


def save_initialization(init_args, model: PeftModel) -> None:
    if 'save_initialization_pth' not in init_args:
        return
    
    path = init_args['save_initialization_pth']
    print(f"Storing initializaion in {path}")
    model.save_pretrained(path)


def drop_init_args(adapter_config) -> tuple[dict, dict]:
    '''
        :return tuple[dict, dict]: init_args, adapter_config
    '''
    args_to_drop = ('init_strategy', 'freeze', 'init_seed', 'save_initialization_pth', 'split2zero', 'B_gain_npwr', 'B_gain_rpwr', 'B_gain_mult')
    init_args = {}

    for arg in args_to_drop:
        if arg not in adapter_config: continue
        
        init_args[arg] = adapter_config[arg]
        del adapter_config[arg]

    return init_args, adapter_config
