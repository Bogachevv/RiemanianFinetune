import torch
from torch.optim import Optimizer
import torch.nn as nn

import numpy as np


class PseudoAdaGrad(Optimizer):
    def __init__(self, param_groups, **defaults):
        lr = defaults.get('lr', 0.001)
        beta = defaults.get('beta', [0.9, 0.999])
        super().__init__(param_groups, {'lr' : lr, 'beta': beta})
        
    @torch.no_grad()
    def apply_momentum(self, vec: list, state: dict, beta: list) -> list:
        if 'momentum' not in state:
            state['momentum'] = [vec[0] * (1-beta[0]), vec[1] * (1-beta[0])]
            state['second_momentum'] = [torch.norm(vec[0])**2 * (1-beta[1]) , torch.norm(vec[1])**2 * (1-beta[1])]
            return [state['momentum'][0] / (np.sqrt(state['second_momentum'][0]) + 1e-8), state['momentum'][1] / (np.sqrt(state['second_momentum'][1]) + 1e-8)]
        
        state['momentum'] = [state['momentum'][0] * beta[0] + (1-beta[0]) * vec[0],
                             state['momentum'][1] * beta[0] + (1-beta[0]) * vec[1]]
        
        state['second_momentum'] = [state['second_momentum'][0] * beta[1] +  torch.norm(vec[0])**2 * (1-beta[1]), state['second_momentum'][1] * beta[1] + torch.norm(vec[1])**2 * (1-beta[1])]
        
        return [state['momentum'][0] / (np.sqrt(state['second_momentum'][0]) + 1e-8), state['momentum'][1] / (np.sqrt(state['second_momentum'][1]) + 1e-8)] 
    
    @torch.no_grad()
    def step(self, closure=None):
        for group_idx, group in enumerate(self.param_groups):
            A_idx = group['param_names'].index('lora_A.weight')
            B_idx = group['param_names'].index('lora_B.weight')
            
            A = group['params'][A_idx]
            B = group['params'][B_idx]
            
            lr = group['lr']
            beta = group['beta']
            
            state = self.state[A]
            if len(state) == 0:
                state['step'] = 0

            grad_vec = [A.grad, B.grad]

            step_vec = self.apply_momentum(
                vec=grad_vec,
                state=state,
                beta=beta
            )
            
            new_A = A - lr * step_vec[0]
            new_B = B - lr * step_vec[1]
            
            group['params'][A_idx].copy_(new_A)
            group['params'][B_idx].copy_(new_B)
            state['step'] += 1
