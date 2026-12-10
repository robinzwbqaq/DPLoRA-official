"""Dynamic branch aggregation from Section 3.3."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class DPLoRALinear(nn.Module):
    """Apply independent weighted sums of down and up projections."""

    def __init__(self, base: nn.Linear, rank: int, branches: int, scale: float = 1.0,
                 dropout: float = 0.0):
        super().__init__()
        if not 1 <= rank <= min(base.in_features, base.out_features):
            raise ValueError(f"Invalid rank {rank} for {base.in_features} -> {base.out_features}")
        if branches < 1 or not math.isfinite(scale) or scale <= 0 or not 0 <= dropout < 1:
            raise ValueError("Expected positive branches and scale, and 0 <= dropout < 1")
        self.base = base.requires_grad_(False)
        self.rank = rank
        self.branches = branches
        self.scale = scale
        self.dropout = nn.Dropout(dropout)
        options = {"device": base.weight.device, "dtype": torch.float32}
        self.down = nn.Parameter(torch.empty(branches, rank, base.in_features, **options))
        self.up = nn.Parameter(torch.empty(branches, base.out_features, rank, **options))
        self.logits = nn.Parameter(torch.zeros(2, branches, **options))
        nn.init.normal_(self.down, std=1 / rank)
        # Distinguish up branches while keeping the initial residual near zero.
        with torch.no_grad():
            self.up.normal_(std=1 / rank)
            self.up.sub_(self.up.mean(dim=0))

    def importance(self):
        """Normalize both banks under the shared budget of Eq. (A.13)."""
        return self.logits.float().flatten().softmax(0).reshape_as(self.logits)

    def factors(self):
        scores = self.importance()
        active = scores >= 1 / (2 * self.branches)
        weights = scores.masked_fill(~active, 0.0)
        if self.training:
            # Only gate scores receive a straight-through gradient below the threshold.
            weights = weights + (scores - scores.detach()).masked_fill(active, 0.0)
        with torch.autocast(device_type=self.down.device.type, enabled=False):
            down = (weights[0, :, None, None] * self.down).sum(dim=0)
            up = (weights[1, :, None, None] * self.up).sum(dim=0)
        return down, up * self.scale

    def forward(self, inputs):
        down, up = self.factors()
        result = self.base(inputs)
        residual = F.linear(F.linear(inputs.to(down.dtype), down), up)
        return result + self.dropout(residual).to(result.dtype)


def inject(model: nn.Module, targets: list[str], rank: int, branches: int,
           scale: float = 1.0, dropout: float = 0.0):
    """Freeze the model and replace linear layers identified by path suffix."""
    modules = {
        name: module for name, module in model.named_modules()
        if isinstance(module, nn.Linear)
        and any(name == target or name.endswith("." + target) for target in targets)
    }
    if not modules:
        raise ValueError(f"No linear modules matched {targets}")
    model.requires_grad_(False)
    for name, module in modules.items():
        parent, _, child = name.rpartition(".")
        layer = DPLoRALinear(module, rank, branches, scale, dropout).train(module.training)
        setattr(model.get_submodule(parent), child, layer)
    return model
