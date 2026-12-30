from __future__ import annotations

import math

import torch
from torch import nn


class LoRALinear(nn.Module):
    def __init__(self, linear: nn.Linear, rank: int = 4, alpha: int = 8):
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.rank = rank
        self.scale = alpha / rank
        self.weight = nn.Parameter(linear.weight.data.clone(), requires_grad=False)
        self.bias = (
            nn.Parameter(linear.bias.data.clone(), requires_grad=False)
            if linear.bias is not None else None
        )
        self.lora_A = nn.Parameter(torch.zeros(rank, self.in_features))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, x):
        return (
            nn.functional.linear(x, self.weight, self.bias)
            + (x @ self.lora_A.T @ self.lora_B.T) * self.scale
        )


def inject_lora(model, device, rank: int = 4, alpha: int = 8) -> int:
    injected = 0
    for name, module in list(model.named_modules()):
        if not (name.startswith("model.encoder") or
                name.startswith("model.decoder")):
            continue
        if not (name.endswith(".query") or name.endswith(".value")):
            continue
        if not isinstance(module, nn.Linear):
            continue
        parts = name.split(".")
        parent = model
        for part in parts[:-1]:
            parent = getattr(parent, part)
        setattr(parent, parts[-1], LoRALinear(module, rank, alpha).to(device))
        injected += 1

    for parameter in model.parameters():
        parameter.requires_grad = False
    for name, parameter in model.named_parameters():
        if "lora_A" in name or "lora_B" in name:
            parameter.requires_grad = True
    return injected


def reset_lora_b_only(model) -> int:
    """Historical sequential protocol: zero B; deliberately retain A."""
    count = 0
    for name, parameter in model.named_parameters():
        if "lora_B" in name:
            parameter.data.zero_()
            count += 1
    return count
