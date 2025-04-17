import torch


class NoOptimizer(torch.optim.Optimizer):
    def __init__(self, params, defaults=None):
        defaults = dict() if defaults is None else defaults
        super().__init__(params, defaults)

    def step(self, *args, **kwargs):
        """
        Does nothing
        """
        pass
