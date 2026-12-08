"""DINO visual actuators and binomial foresight prediction."""
from __future__ import annotations
from typing import Iterable
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

class LoRALinear(nn.Module):
    def __init__(self, linear: nn.Linear, rank: int):
        super().__init__()
        self.base = linear.requires_grad_(False)
        self.a = nn.Linear(linear.in_features, rank, bias=False)
        self.b = nn.Linear(rank, linear.out_features, bias=False)
        nn.init.zeros_(self.b.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.b(self.a(x))

class Vision(nn.Module):
    """Frozen patch encoder for PPO or a rank-8 adapter encoder for Foresight."""
    def __init__(self, variant: str, *, lora_rank: int = 0, local_only: bool = False):
        super().__init__()
        self.variant = variant
        self.channel = 32 if variant == "tiny-smoke" else 384
        self.grid = 4 if variant == "tiny-smoke" else 16
        self.adapted = []
        self.register_buffer("rgb_mean", torch.tensor([.485,.456,.406]).reshape(1,3,1,1), persistent=False)
        self.register_buffer("rgb_std", torch.tensor([.229,.224,.225]).reshape(1,3,1,1), persistent=False)
        if variant == "tiny-smoke":
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(2026)
                self.conv = nn.Conv2d(3, self.channel, 1).requires_grad_(False)
            self.adapter = LoRALinear(nn.Linear(self.channel, self.channel, bias=False), lora_rank) if lora_rank else None
            if self.adapter is not None:
                nn.init.eye_(self.adapter.base.weight)
            return
        from transformers import AutoModel
        self.backbone = AutoModel.from_pretrained(variant, local_files_only=local_only).requires_grad_(False)
        if self.backbone.config.hidden_size != 384 or self.backbone.config.patch_size != 14:
            raise ValueError("Expected DINOv2-S/14 features")
        if lora_rank:
            for name, module in list(self.backbone.named_modules()):
                if isinstance(module, nn.Linear) and name.rsplit(".", 1)[-1] in {"query", "key", "value"}:
                    parent, field = name.rsplit(".", 1)
                    setattr(self.backbone.get_submodule(parent), field, LoRALinear(module, lora_rank))
                    self.adapted.append(name)
            if not self.adapted:
                raise ValueError("No attention projection found for DINOv2 LoRA")

    def forward(self, rgb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = rgb.movedim(-1, 1).float() / 255.
        if self.variant == "tiny-smoke":
            z = self.conv(F.adaptive_avg_pool2d(x, self.grid))
            tokens = z.flatten(2).transpose(1, 2)
            cls = tokens.mean(1)
            return (self.adapter(cls) if self.adapter else cls), z
        x = F.interpolate(x, (224, 224), mode="bilinear", align_corners=False)
        tokens = self.backbone(pixel_values=(x - self.rgb_mean) / self.rgb_std).last_hidden_state
        patch = tokens[:, -self.grid**2:].transpose(1, 2).reshape(-1, self.channel, self.grid, self.grid)
        return tokens[:, 0], patch

class Foresight(nn.Module):
    def __init__(self, vision: Vision):
        super().__init__()
        self.vision = vision
        width = vision.channel
        self.view_tags = nn.Parameter(torch.zeros(1, 2, width))
        self.attn = nn.MultiheadAttention(width, 4, batch_first=True)
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(2 * width, 1)

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        b, views, *shape = rgb.shape
        if views != 2:
            raise ValueError("The predictor requires fixed and wrist images")
        cls, _ = self.vision(rgb.reshape(b * views, *shape))
        z = cls.reshape(b, views, -1) + self.view_tags
        z = self.norm(z + self.attn(z, z, z, need_weights=False)[0])
        return self.head(z.flatten(1)).squeeze(-1)

    @torch.inference_mode()
    def value(self, rgb: np.ndarray) -> float:
        device = next(self.parameters()).device
        t = torch.from_numpy(np.array(rgb, copy=True))[None].to(device)
        return float(self(t).sigmoid().item())

def binomial_nll(logits: torch.Tensor, successes: torch.Tensor, trials: torch.Tensor) -> torch.Tensor:
    # Omit the constant log binomial coefficient. Keep integer count weighting.
    return (successes * F.softplus(-logits) + (trials-successes) * F.softplus(logits)).mean()

class Residual(nn.Module):
    def __init__(self, channels: int, grid: int, hidden: int = 256):
        super().__init__()
        self.hidden = hidden
        self.conv = nn.Sequential(nn.Conv2d(channels, 12, 3, padding=1), nn.ReLU())
        self.rnn = nn.LSTM(12 * grid * grid, hidden, num_layers=2, batch_first=True)
        self.body = nn.Sequential(nn.Linear(hidden, 512), nn.ReLU(), nn.Linear(512, 256), nn.ReLU(),
                                  nn.Linear(256, 128), nn.ReLU())
        self.mean = nn.Linear(128, 7)
        self.critic = nn.Linear(128, 1)
        self.log_std = nn.Parameter(torch.full((7,), -2.))
        nn.init.zeros_(self.mean.weight)
        nn.init.zeros_(self.mean.bias)

    def forward(self, x: torch.Tensor, state=None):
        b, t, c, h, w = x.shape
        z = self.conv(x.reshape(b * t, c, h, w)).reshape(b, t, -1)
        z, nxt = self.rnn(z, state)
        z = self.body(z)
        return self.mean(z), self.critic(z).squeeze(-1), nxt

    def distribution(self, mean: torch.Tensor):
        return torch.distributions.Normal(mean, self.log_std.clamp(-5., 1.).exp())
