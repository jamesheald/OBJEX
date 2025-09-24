import torch
import torch.nn as nn
import torch.nn.functional as F

class MaskedDropout(nn.Module):
    def __init__(self, p=0.5):
        super().__init__()
        self.p = p

    def forward(self, x, mask=None):
        if self.p == 0 or not self.training:
            return x
        if mask is None:
            raise RuntimeError("Mask must be provided during forward pass")
        # Assume mask is broadcastable to x
        return x * mask