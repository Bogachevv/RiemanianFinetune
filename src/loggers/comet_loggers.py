import torch
from torch import nn
import torch.nn.functional as F

from transformers import TrainingArguments, Trainer, TrainerState, TrainerControl, TrainerCallback
from transformers.integrations import CometCallback
from peft import get_peft_model, LoraConfig, TaskType, PeftModel, PeftConfig

import peft
import peft.tuners
import peft.tuners.lora
from peft.tuners.lora import LoraLayer

from RiemannianLoRA import FixedRank

import comet_ml
import re
from omegaconf import OmegaConf


class LoRACometLogger(CometCallback):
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
        
        CUR_EXP = comet_ml.get_running_experiment()

        for name, param in model.named_parameters():
            if not param.requires_grad: 
                continue

            layer_no, module_name, factor = self._parse_layer_name(name)
            log_name = f'{factor}/layer_{layer_no}.{module_name}'
            
            grad_norm = torch.linalg.norm(param.grad).item()
            weight_norm = torch.linalg.norm(param).item()

            gradients[f'grad_{log_name}'] = grad_norm
            weights[f'weight_{log_name}'] = weight_norm

        CUR_EXP.log_metrics(gradients, global_step)
        CUR_EXP.log_metrics(weights, global_step)


class RiemannianLoRACometLogger(CometCallback):
    def __init__(self, model: PeftModel, config, consistency_check: bool = False):
        super().__init__()

        self.model = model
    
        target_modules = config.adapter_config.target_modules
        self.module_re = re.compile('|'.join(re.escape(e) for e in target_modules))
        self.layer_re = re.compile('\.\d+')
        self.consistency_check = consistency_check
        self.manifolds = {}

        print(f"RiemannianLoRA logger enabled, {consistency_check=}")

    def _parse_layer_name(self, name: str) -> tuple[int, str]:
        """
        :return: layer num, module name, lora factor
        """
        module_name = self.module_re.findall(name)[0]
        layer_no = self.layer_re.findall(name)[0]

        return int(layer_no[1:]), module_name

    # get_deltas cloned from RiemannianLoRA
    @torch.no_grad()
    def get_deltas(self, A, B, manifold: FixedRank) -> tuple[list, list]:
        # A = (A_l, 0)
        # B = (B, B_r)
        
        dot_A = A.grad.T  # (m, 2*r)
        dot_B = B.grad.T  # (2*r, n)

        r = manifold.r
        dot_A = dot_A[:, r:]
        dot_B = dot_B[:r, :]
        
        A = A.T[:, :r]
        B = B.T[:r, :]
        point = [A, B]
        
        vec = manifold.euclidian_to_reimanian(
            point=point,
            vec=[dot_A, dot_B]
        )

        return point, vec

    @torch.no_grad()
    def check_consistency(self, A, B, manifold: FixedRank) -> tuple[float, float, float, float]:
        r = manifold.r

        A_weight: torch.Tensor = A.T[:, :r]
        B_weight: torch.Tensor = B.T[:r, :]
        
        A_compl = A.T[:, r:]
        B_compl = B.T[r:, :]

        r_eye = torch.eye(r, device=A_weight.device, dtype=A_weight.dtype)
        B_qr = torch.linalg.qr(B_weight.T).Q.T

        A_weight_res = torch.linalg.norm(A_weight.T @ A_weight - r_eye).item()
        B_compl_res  = torch.linalg.norm(B_compl @ B_compl.T - r_eye).item()
        A_compl_res  = torch.linalg.norm(A_compl).item()
        B_weight_res = torch.linalg.norm(B_qr @ B_qr.T - B_compl @ B_compl.T)

        return A_weight_res, B_weight_res, A_compl_res, B_compl_res

    @torch.no_grad()
    def on_optimizer_step(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        """
        Event called after the optimizer step but before gradients are zeroed out. Useful for monitoring gradients.
        """
        global_step = state.global_step
        if global_step % state.logging_steps != 0:
            return
        
        model = self.model
        A_norms = {}
        B_norms = {}
        dot_A_norms = {}
        dot_B_norms = {}

        A_weight_res_dict = {}
        B_weight_res_dict = {}
        A_compl_res_dict = {}
        B_compl_res_dict = {}

        CUR_EXP = comet_ml.get_running_experiment()

        for module_name, module in self.model.named_modules():
            if not isinstance(module, LoraLayer):
                continue
            
            A = module.lora_A['default'].weight
            B = module.lora_B['default'].weight
            r = A.shape[0] // 2

            if module_name not in self.manifolds:
                self.manifolds[module_name] = FixedRank(r=r)
            manifold = self.manifolds[module_name]

            point, grad_vec = self.get_deltas(A, B, manifold=manifold)
            if self.consistency_check:
                A_weight_res, B_weight_res, A_compl_res, B_compl_res = self.check_consistency(A, B, manifold)
                
                A_weight_res_dict[f'A_weight_res/{module_name}'] = A_weight_res
                B_weight_res_dict[f'B_weight_res/{module_name}'] = B_weight_res
                A_compl_res_dict[f'A_compl_res/{module_name}'] = A_compl_res
                B_compl_res_dict[f'B_compl_res/{module_name}'] = B_compl_res

            A, B = point
            dot_A, dot_B = grad_vec
            
            layer_no, weight_name = self._parse_layer_name(module_name)
            log_name = f'layer_{layer_no}.{weight_name}'

            A_norms[f'weight_lora_A/{log_name}'] = torch.linalg.norm(A).item()
            B_norms[f'weight_lora_B/{log_name}'] = torch.linalg.norm(B).item()

            dot_A_norms[f'grad_lora_A/{log_name}'] = torch.linalg.norm(dot_A).item()
            dot_B_norms[f'grad_lora_B/{log_name}'] = torch.linalg.norm(dot_B).item()

        CUR_EXP.log_metrics(A_norms, global_step)
        CUR_EXP.log_metrics(B_norms, global_step)
        CUR_EXP.log_metrics(dot_A_norms, global_step)
        CUR_EXP.log_metrics(dot_B_norms, global_step)

        if self.consistency_check:
            CUR_EXP.log_metrics(A_weight_res_dict, global_step)
            CUR_EXP.log_metrics(B_weight_res_dict, global_step)
            CUR_EXP.log_metrics(A_compl_res_dict, global_step)
            CUR_EXP.log_metrics(B_compl_res_dict, global_step)
