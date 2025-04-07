import torch
from torch import nn
import torch.nn.functional as F

import transformers
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers import pipeline
from transformers.modeling_utils import load_sharded_checkpoint
from peft import get_peft_model, PeftConfig, LoraConfig, PeftModel, TaskType

from omegaconf import OmegaConf
import re
from typing import Literal, Optional


def _get_adapter_weights(lora_names: list[str], weights_path: Optional[str] = None) -> list[float]:
    if weights_path is not None:
        raise NotImplementedError("Only uniform adapter weights is implemented yet")
    else:
        num_adapters = len(lora_names)
        return list(torch.full((num_adapters, ), fill_value=1/num_adapters))


def merge_loras(model, config, lora_pths: list[str], lora_names: Optional[list[str]] = None, merged_name: Optional[str] = None, combination_type: str = 'cat'):
    lora_names = [f'LoRA-{i+1}' for i in range(lora_pths)] if lora_names is None else lora_names
    merged_name = 'LoRA-merged' if merged_name is None else merged_name
    assert len(lora_names) == len(lora_pths), f"Incorrect lora_names: {len(lora_names)=}\t{len(lora_pths)=}"

    if len(lora_pths) == 0:
        raise ValueError("Empty path list")
    
    print(f"Loading adapters...")
    lora_pth, lora_name = lora_pths[0], lora_names[0]
    model_adapter = PeftModel.from_pretrained(model, lora_pth, adapter_name=lora_name)

    for lora_pth, lora_name in zip(lora_pths[1:], lora_names[1:]):
        model_adapter.load_adapter(lora_pth, adapter_name=lora_name)

    print(f"Model with loaded adapters:\n{model_adapter}\n\n")

    print(f"Merging adapters...")
    
    adapter_weights = _get_adapter_weights(lora_names, weights_path=None)
    print(f"Adapter weights:")
    for lora_name, adapter_weight in zip(lora_names, adapter_weights):
        print(f"\t{lora_name:12}\t{adapter_weight:.4f}")
    print()

    model_adapter.add_weighted_adapter(
        adapters = lora_names,
        weights = [1/5 for i in range(1, 5+1)],
        adapter_name = merged_name,
        combination_type = combination_type,
    )

    for lora_name in lora_names:
        model_adapter.delete_adapter(lora_name)

    print(f"Model with merged adapter:\n{model_adapter}\n\n")

    return model_adapter
