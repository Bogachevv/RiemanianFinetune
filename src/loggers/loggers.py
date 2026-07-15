from typing import Literal


def load_lora_logger(logger_name: Literal['wandb', 'comet_ml']):
    if logger_name == 'wandb':
        print(f"Loading LoRAWandbLogger...")
        from .wandb_loggers import LoRAWandbLogger as LoRALogger
    elif logger_name == 'comet_ml':
        print(f"Loading LoRACometLogger...")
        from .comet_loggers import LoRACometLogger as LoRALogger
    else:
        raise ValueError(f"Incorrect {logger_name=}. Supported: wandb, comet_ml")
    
    return LoRALogger
    

def load_riemannianlora_logger(logger_name: Literal['wandb', 'comet_ml']):
    if logger_name == 'wandb':
        print(f"Loading RiemannianLoRAWandbLogger...")
        from .wandb_loggers import RiemannianLoRAWandbLogger as RiemannianLoRALogger
    elif logger_name == 'comet_ml':
        print(f"Loading RiemannianLoRACometLogger...")
        from .comet_loggers import RiemannianLoRACometLogger as RiemannianLoRALogger
    else:
        raise ValueError(f"Incorrect {logger_name=}. Supported: wandb, comet_ml")
    
    return RiemannianLoRALogger
