import torch
from torch import nn
import torch.nn.functional as F
import torch.profiler

from transformers import TrainingArguments, Trainer, TrainerState, TrainerControl, TrainerCallback
from peft import get_peft_model, LoraConfig, TaskType, PeftModel, PeftConfig

import peft
import peft.tuners
import peft.tuners.lora
from peft.tuners.lora import LoraLayer


import re
from omegaconf import OmegaConf


class StepProfilerCallback(TrainerCallback):
    def __init__(self, profiler: torch.profiler.profile):
        super().__init__()

        self.profiler = profiler

    def on_step_begin(self, args, state, control, **kwargs):
        self.profiler.start_trace()

        return control

    def on_step_end(self, args, state, control, **kwargs):
        self.profiler.stop_trace()

        return control


class OptimProfilerCallback(TrainerCallback):
    def __init__(self, profiler: torch.profiler.profile):
        super().__init__()

        self.profiler = profiler

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        # Event called before the optimizer step but after gradient clipping.

        self.profiler.start_trace()

    def on_optimizer_step(self, args, state, control, **kwargs):
        # Event called after the optimizer step but before gradients are zeroed out.

        self.profiler.stop_trace()
