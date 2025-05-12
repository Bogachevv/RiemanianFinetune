import torch
from torch import nn

from transformers import TrainingArguments, Trainer, TrainerState, TrainerControl, TrainerCallback
from peft import get_peft_model, LoraConfig, TaskType, PeftModel, PeftConfig

import peft
import peft.tuners
import peft.tuners.lora
from peft.tuners.lora import LoraLayer


def get_layer(model, name):
    layer = model
    for attr in name.split("."):
        layer = getattr(layer, attr)
    return layer


def set_layer(model, name, layer):
    try:
        attrs, name = name.rsplit(".", 1)
        model = get_layer(model, attrs)
    except ValueError:
        pass
    setattr(model, name, layer)


class RSVD(TrainerCallback):
    def __init__(self, model: PeftModel, target_rank: int, q: int = 0, is_riemannian: bool = False,  *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.step_no = 0
        self.q = q
        self.model = model
        self.target_rank = target_rank
        self.is_riemannian = is_riemannian

    def __str__(self):
        return f"RSVD(target_rank={self.target_rank}, q={self.q})"

    def __repr__(self):
        return f"RSVD(target_rank={self.target_rank}, q={self.q})"

    @torch.no_grad()
    def _to_riemannian(self, A, B) -> tuple:
        A_zero = torch.zeros_like(A)
        B_orth = torch.linalg.qr(B).Q

        new_A = torch.cat([A, A_zero], dim=0)
        new_B = torch.cat([B, B_orth], dim=1)

        return new_A, new_B

    @torch.no_grad()
    def set_new_lora(self, A, B, module: LoraLayer):
        # A ~ (r, m), B ~ (n, r)

        active_adapter = module.active_adapter[0]
        lora_A: nn.Linear = module.lora_A[active_adapter]
        lora_B: nn.Linear = module.lora_B[active_adapter]

        in_features = lora_A.in_features
        out_features = lora_B.out_features
        r = 2 * self.target_rank if self.is_riemannian else self.target_rank

        new_lora_A = nn.Linear(in_features, r, bias=False, device=A.device)
        new_lora_B = nn.Linear(r, out_features, bias=False, device=B.device)

        if self.is_riemannian:
            A, B = self._to_riemannian(A, B)

        new_lora_A.weight.data.copy_(A)
        new_lora_B.weight.data.copy_(B)

        set_layer(module.lora_A, active_adapter, new_lora_A)
        set_layer(module.lora_B, active_adapter, new_lora_B)


    @torch.no_grad()
    def step1(self):
        print("Running step 1")
        
        for module_name, module in self.model.named_modules():
            if not isinstance(module, LoraLayer):
                continue

            active_adapter = module.active_adapter[0]

            lora_A = module.lora_A[active_adapter].weight
            lora_B = module.lora_B[active_adapter].weight

            if self.step_no % 2 == 0:
                Y = lora_B.grad
            else:
                Y = lora_A.grad.T

            Q, R = torch.linalg.qr(Y)
            Q = Q / (Q.shape[0] ** 0.5)
            
            if self.step_no % 2 == 0:
                lora_B.data.copy_(Q) # check transpose
                lora_A.data.zero_()
                # lora_B.requires_grad_(False)
                # lora_A.requires_grad_(True)
            else:
                lora_A.data.copy_(Q.T)
                lora_B.data.zero_()
                # lora_A.requires_grad_(False)
                # lora_B.requires_grad_(True)
    
    @torch.no_grad()
    def step2(self):
        print("Running step 2")
        
        for module_name, module in self.model.named_modules():
            if not isinstance(module, LoraLayer):
                continue

            active_adapter = module.active_adapter[0]

            lora_A = module.lora_A[active_adapter].weight
            lora_B = module.lora_B[active_adapter].weight

            Z = lora_A.grad
            const = lora_B.shape[0] ** 0.5

            U_hat, S, Vt = torch.linalg.svd(Z, full_matrices=False)
            # S = S * const  # uncomment if using S
            
            # DEBUG: \|U\|_2 = 1 / sqrt(d), uncomment following line to get \|U\|_2 = 1
            # U_hat = U_hat * const

            U = lora_B.data @ U_hat # check transpose

            r = self.target_rank
            self.set_new_lora(A=Vt[r:2*r, :], B=U[:, :r], module=module)


    @torch.no_grad()
    def on_pre_optimizer_step(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        if self.step_no < self.q * 2 + 1:
            self.step1()
        elif self.step_no == self.q * 2 + 1:
            self.step2()
        else:
            raise RuntimeError(f"Too much steps: {self.step_no=}")
        
        self.step_no += 1
