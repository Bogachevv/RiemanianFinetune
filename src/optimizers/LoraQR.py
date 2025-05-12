import torch
from transformers import TrainingArguments, Trainer, TrainerState, TrainerControl, TrainerCallback
from peft import get_peft_model, LoraConfig, TaskType, PeftModel, PeftConfig

import peft
import peft.tuners
import peft.tuners.lora
from peft.tuners.lora import LoraLayer


class LoraQR(TrainerCallback):
    def __init__(self, model: PeftModel, active_adapter: str = 'default'):
        super().__init__()

        self.model = model
        self.active_adapter = active_adapter

    @torch.no_grad()
    def on_optimizer_step(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        """
        Event called after the optimizer step but before gradients are zeroed out. Useful for monitoring gradients.
        """
        for module_name, module in self.model.named_modules():
            if not isinstance(module, LoraLayer):
                continue

            lora_A = module.lora_A[self.active_adapter]
            lora_B = module.lora_B[self.active_adapter]

            A = lora_A.weight
            B = lora_B.weight
            
            Q, R = torch.linalg.qr(A.T)
        
            new_A = Q.T
            new_B = B @ R.T

            lora_A.weight.copy_(new_A)
            lora_B.weight.copy_(new_B)
        
        return control
