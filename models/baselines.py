"""Primary reference models, Explicit Binary Cascade baselines, and Two-Stage Loss."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class _CLIPToImageNetNorm(nn.Module):
    """Convert CLIP-normalized tensors back to ImageNet normalization cleanly."""

    def __init__(self):
        super().__init__()
        self.register_buffer("clip_mean", torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1))
        self.register_buffer("clip_std", torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1))
        self.register_buffer("in_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("in_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x * self.clip_std + self.clip_mean - self.in_mean) / self.in_std


class CLIPJoint(nn.Module):
    """Frozen CLIP ViT-B/16 embeddings [F1, F2, |F2 - F1|] mapped to C^2 transition logits."""

    def __init__(self, clip_visual: nn.Module, num_classes: int, feature_dim: int = 512):
        super().__init__()
        self.visual = clip_visual.float()
        for param in self.visual.parameters():
            param.requires_grad = False
        self.num_classes = num_classes
        self.net = nn.Sequential(
            nn.Linear(feature_dim * 3, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(512, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(512, num_classes * num_classes),
        )

    def forward(self, im1: torch.Tensor, im2: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            f1 = self.visual(im1)
            f2 = self.visual(im2)
        return self.net(torch.cat([f1, f2, torch.abs(f2 - f1)], dim=1))


class ResNet50FT(nn.Module):
    """End-to-end ResNet50 with Independent Bi-Temporal Classification marginal heads."""

    def __init__(self, num_classes: int, pretrained: bool = True):
        super().__init__()
        weights = models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        resnet = models.resnet50(weights=weights)
        self.encoder = nn.Sequential(*list(resnet.children())[:-1])
        self.norm = _CLIPToImageNetNorm()
        self.proj = nn.Sequential(nn.Linear(2048 * 4, 512), nn.LayerNorm(512), nn.GELU(), nn.Dropout(0.3))
        self.head_t1 = nn.Linear(512, num_classes)
        self.head_t2 = nn.Linear(512, num_classes)

    def forward(self, im1: torch.Tensor, im2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        f1 = self.encoder(self.norm(im1)).flatten(1)
        f2 = self.encoder(self.norm(im2)).flatten(1)
        h = self.proj(torch.cat([f1, f2, torch.abs(f2 - f1), f1 * f2], dim=1))
        return self.head_t1(h), self.head_t2(h)


class SiameseResNet18FT(nn.Module):
    """Adapted FC-Siam-Diff: Siamese ResNet18 + GAP + |F2 - F1| with Independent Bi-Temporal heads."""

    def __init__(self, num_classes: int, frozen: bool = False, pretrained: bool = True):
        super().__init__()
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        resnet = models.resnet18(weights=weights)
        self.encoder = nn.Sequential(*list(resnet.children())[:-2])
        if frozen:
            for param in self.encoder.parameters():
                param.requires_grad = False
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.norm = _CLIPToImageNetNorm()

        def make_head() -> nn.Sequential:
            return nn.Sequential(
                nn.Linear(512 * 3, 512),
                nn.LayerNorm(512),
                nn.GELU(),
                nn.Dropout(0.3),
                nn.Linear(512, num_classes),
            )

        self.head_t1 = make_head()
        self.head_t2 = make_head()

    def _extract(self, x: torch.Tensor) -> torch.Tensor:
        return self.gap(self.encoder(self.norm(x))).flatten(1)

    def forward(self, im1: torch.Tensor, im2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        f1 = self._extract(im1)
        f2 = self._extract(im2)
        fused = torch.cat([f1, f2, torch.abs(f2 - f1)], dim=1)
        return self.head_t1(fused), self.head_t2(fused)


class CLIPExplicitCascade(nn.Module):
    """Explicit Binary Cascade matching CLIP-Joint semantic trunk plus a BCE change gate."""

    def __init__(self, clip_visual: nn.Module, num_classes: int, feature_dim: int = 512):
        super().__init__()
        self.visual = clip_visual.float()
        for param in self.visual.parameters():
            param.requires_grad = False
        self.trunk = nn.Sequential(
            nn.Linear(feature_dim * 3, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(512, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.2),
        )
        self.bin_head = nn.Linear(512, 1)
        self.trans_head = nn.Linear(512, num_classes * num_classes)

    def forward(self, im1: torch.Tensor, im2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            f1 = self.visual(im1)
            f2 = self.visual(im2)
        h = self.trunk(torch.cat([f1, f2, torch.abs(f2 - f1)], dim=1))
        return self.bin_head(h).squeeze(-1), self.trans_head(h)


class ResNet50ExplicitCascade(nn.Module):
    """Explicit Binary Cascade matching ResNet50-FT semantic trunk plus a BCE change gate."""

    def __init__(self, num_classes: int, pretrained: bool = True):
        super().__init__()
        weights = models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        resnet = models.resnet50(weights=weights)
        self.encoder = nn.Sequential(*list(resnet.children())[:-1])
        self.norm = _CLIPToImageNetNorm()
        self.proj = nn.Sequential(nn.Linear(2048 * 4, 512), nn.LayerNorm(512), nn.GELU(), nn.Dropout(0.3))
        self.bin_head = nn.Linear(512, 1)
        self.head_t1 = nn.Linear(512, num_classes)
        self.head_t2 = nn.Linear(512, num_classes)

    def forward(self, im1: torch.Tensor, im2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        f1 = self.encoder(self.norm(im1)).flatten(1)
        f2 = self.encoder(self.norm(im2)).flatten(1)
        h = self.proj(torch.cat([f1, f2, torch.abs(f2 - f1), f1 * f2], dim=1))
        return self.bin_head(h).squeeze(-1), self.head_t1(h), self.head_t2(h)


def compute_two_stage_loss(
    outputs: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    y1: torch.Tensor,
    y2: torch.Tensor,
    num_classes: int,
    joint: bool,
    lambda_ts: float = 1.0,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Training-time Two-Stage Loss control: CE + lambda * BCE(P_chg, I[y1 != y2])."""
    y_chg = (y1 != y2).float()
    if joint:
        logits = outputs if isinstance(outputs, torch.Tensor) else outputs[0]
        ce_loss = F.cross_entropy(logits, y1 * num_classes + y2)
        mask_chg = torch.tensor(
            [a != b for a in range(num_classes) for b in range(num_classes)],
            device=logits.device,
            dtype=torch.bool,
        )
        probs = torch.softmax(logits / temperature, dim=-1)
        p_chg = probs[:, mask_chg].sum(dim=-1).clamp(1e-6, 1.0 - 1e-6)
    else:
        l1, l2 = outputs  # type: ignore[misc]
        ce_loss = F.cross_entropy(l1, y1) + F.cross_entropy(l2, y2)
        p1 = torch.softmax(l1 / temperature, dim=-1)
        p2 = torch.softmax(l2 / temperature, dim=-1)
        p_chg = (1.0 - (p1 * p2).sum(dim=-1)).clamp(1e-6, 1.0 - 1e-6)

    return ce_loss + float(lambda_ts) * F.binary_cross_entropy(p_chg, y_chg)
