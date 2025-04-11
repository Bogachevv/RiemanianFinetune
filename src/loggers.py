import torch
from torch import nn
import torch.nn.functional as F

from transformers import TrainingArguments, Trainer, TrainerState, TrainerControl, TrainerCallback
from transformers.integrations import WandbCallback
from peft import get_peft_model, LoraConfig, TaskType, PeftModel, PeftConfig

import wandb
import re
from omegaconf import OmegaConf


class LoRAWandbLogger(WandbCallback):
    def __init__(self, model: PeftModel, config):
        super().__init__()

        self.model = model
    
        target_modules = config.adapter_config.target_modules
        self.module_re = re.compile('|'.join(re.escape(e) for e in target_modules))
        self.layer_re = re.compile('\.\d+')
        self.factor_re = re.compile('lora_[A,B]')

    def _parse_layer_name(self, name: str) -> tuple[int, str, str]:
        """
        :return: layer num, module name, lora factor
        """
        module_name = self.module_re.findall(name)[0]
        layer_no = self.layer_re.findall(name)[0]
        factor =  self.factor_re.findall(name)[0]

        return int(layer_no[1:]), module_name, factor

    @torch.no_grad()
    def on_optimizer_step(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        """
        Event called after the optimizer step but before gradients are zeroed out. Useful for monitoring gradients.
        """
        global_step = state.global_step
        if global_step % state.logging_steps != 0:
            return
        
        model = self.model
        gradients = {}
        weights = {}
        
        for name, param in model.named_parameters():
            if not param.requires_grad: 
                continue

            layer_no, module_name, factor = self._parse_layer_name(name)
            log_name = f'{factor}/layer_{layer_no}.{module_name}'
            
            grad_norm = torch.linalg.norm(param.grad).item()
            weight_norm = torch.linalg.norm(param).item()

            gradients[f'grad_{log_name}'] = grad_norm
            weights[f'weight_{log_name}'] = weight_norm

        wandb.log(gradients, global_step)
        wandb.log(weights, global_step)
