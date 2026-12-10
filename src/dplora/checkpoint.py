"""Save and load branch checkpoints and re-parameterized rank-r adapters."""

import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F

from .layers import DPLoRALinear


class CompactLinear(nn.Module):
    def __init__(self, base, down, up):
        super().__init__()
        self.base = base
        self.register_buffer("down", down.to(device=base.weight.device))
        self.register_buffer("up", up.to(device=base.weight.device))

    def forward(self, inputs):
        result = self.base(inputs)
        residual = F.linear(F.linear(inputs.to(self.down.dtype), self.down), self.up)
        return result + residual.to(result.dtype)


def _replace(model, name, layer):
    parent, _, child = name.rpartition(".")
    setattr(model.get_submodule(parent), child, layer)


@torch.no_grad()
def save_adapters(models, directory, *, compact=False):
    """Save a mapping of component names to DPLoRA-equipped models."""
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    spec, state = {}, {}
    for component, model in models.items():
        spec[component] = {}
        for name, layer in model.named_modules():
            if not isinstance(layer, DPLoRALinear):
                continue
            spec[component][name] = {
                "rank": layer.rank, "branches": layer.branches,
                "scale": layer.scale, "dropout": layer.dropout.p,
            }
            keys = ("down", "up") if compact else ("down", "up", "logits")
            values = layer.factors() if compact else (layer.down, layer.up, layer.logits)
            for key, value in zip(keys, values):
                state[f"{component}.{name}.{key}"] = value.detach().cpu().contiguous()
        if not spec[component]:
            raise ValueError(f"No DPLoRA layers in {component}")
    save_file(state, path / "adapter.safetensors")
    (path / "adapter.json").write_text(
        json.dumps({"version": 1, "compact": compact, "components": spec}, indent=2) + "\n",
        encoding="utf-8",
    )


@torch.no_grad()
def load_adapters(models, directory, *, merge=False):
    """Restore branch state or attach compact factors to the original base."""
    path = Path(directory)
    spec = json.loads((path / "adapter.json").read_text(encoding="utf-8"))
    if spec["version"] != 1 or models.keys() != spec["components"].keys():
        raise ValueError("Checkpoint version or component names do not match")
    state = load_file(path / "adapter.safetensors")
    for component, model in models.items():
        model.requires_grad_(False)
        for name, options in spec["components"][component].items():
            base = model.get_submodule(name)
            if not isinstance(base, nn.Linear):
                raise ValueError(f"Expected a base linear layer at {component}.{name}")
            prefix = f"{component}.{name}."
            down, up = (state[prefix + key] for key in ("down", "up"))
            if not spec["compact"]:
                layer = DPLoRALinear(base, **options)
                logits = state[prefix + "logits"]
                tensors = (down, up, logits)
                if any(value.shape != param.shape for value, param in zip(
                    tensors, (layer.down, layer.up, layer.logits),
                )):
                    raise ValueError(f"Branch shape mismatch at {component}.{name}")
                layer.down.copy_(down)
                layer.up.copy_(up)
                layer.logits.copy_(logits)
                if not merge:
                    layer.train(model.training)
                    _replace(model, name, layer)
                    continue
                down, up = layer.factors()
            expected = options["rank"]
            if down.shape != (expected, base.in_features) or up.shape != (base.out_features, expected):
                raise ValueError(f"Factor shape mismatch at {component}.{name}")
            if merge:
                delta = up.to(base.weight.device).float() @ down.to(base.weight.device).float()
                base.weight.copy_(base.weight.float() + delta)
            else:
                _replace(model, name, CompactLinear(base, down, up))
    return models
