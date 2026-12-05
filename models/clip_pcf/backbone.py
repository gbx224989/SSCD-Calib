"""Frozen CLIP ViT-B/16 feature extractor and temporal difference encoding."""

from __future__ import annotations

import torch
import torch.nn as nn


class StableTripleDiffFeatures(nn.Module):
    """Triple temporal difference encoder combining signed, |diff|, and squared terms."""

    def __init__(self, feature_dim: int = 512, use_log: bool = False):
        super().__init__()
        self.use_log = use_log
        self.ln_squared = nn.LayerNorm(feature_dim)
        self.diff_proj = nn.Sequential(
            nn.Linear(feature_dim * 3, feature_dim),
            nn.LayerNorm(feature_dim),
            nn.GELU(),
            nn.Dropout(0.1),
        )

    def forward(self, feat_t1: torch.Tensor, feat_t2: torch.Tensor) -> torch.Tensor:
        diff_signed = feat_t2 - feat_t1
        diff_unsigned = torch.abs(diff_signed)
        diff_squared = diff_signed**2
        if self.use_log:
            diff_squared = torch.log1p(diff_squared)
        diff_squared = torch.clamp(self.ln_squared(diff_squared), -5.0, 5.0)
        return self.diff_proj(torch.cat([diff_signed, diff_unsigned, diff_squared], dim=-1))


class CLIPBackbone(nn.Module):
    """Frozen CLIP ViT-B/16 visual encoder and FP32 text transformer backbone."""

    def __init__(self, clip_model: nn.Module, feature_dim: int = 512, use_triple_diff: bool = True):
        super().__init__()
        self.visual_encoder = clip_model.visual.float()
        for param in self.visual_encoder.parameters():
            param.requires_grad = False

        self.text_encoder = clip_model.transformer.float()
        self.ln_final = clip_model.ln_final.float()
        self.positional_embedding = clip_model.positional_embedding
        self.text_projection = nn.Parameter(clip_model.text_projection.detach().float().clone())
        self.text_proj = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.LayerNorm(feature_dim),
            nn.GELU(),
            nn.Dropout(0.1),
        )

        if use_triple_diff:
            self.diff_module: nn.Module = StableTripleDiffFeatures(feature_dim)
        else:
            self.diff_module = nn.Sequential(
                nn.Linear(feature_dim * 2, feature_dim),
                nn.LayerNorm(feature_dim),
                nn.GELU(),
                nn.Dropout(0.1),
            )
        self.use_triple_diff = use_triple_diff

    @torch.no_grad()
    def extract_visual_and_diff(
        self, image_t1: torch.Tensor, image_t2: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Extract frozen CLIP image embeddings for (T1, T2) and temporal difference."""
        feat_t1 = self.visual_encoder(image_t1)
        feat_t2 = self.visual_encoder(image_t2)
        if self.use_triple_diff:
            diff_feat = self.diff_module(feat_t1, feat_t2)
        else:
            d_s = feat_t2 - feat_t1
            diff_feat = self.diff_module(torch.cat([d_s, torch.abs(d_s)], dim=-1))
        return feat_t1, feat_t2, diff_feat

    def encode_visual_frozen(self, image_t1: torch.Tensor, image_t2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute frozen image embeddings without tracking gradients through ViT-B/16."""
        with torch.no_grad():
            return self.visual_encoder(image_t1), self.visual_encoder(image_t2)

    def encode_bitemporal_with_diff(
        self, image_t1: torch.Tensor, image_t2: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Extract frozen visual features and differentiable temporal difference features."""
        feat_t1, feat_t2 = self.encode_visual_frozen(image_t1, image_t2)
        if self.use_triple_diff:
            diff_feat = self.diff_module(feat_t1, feat_t2)
        else:
            d_s = feat_t2 - feat_t1
            diff_feat = self.diff_module(torch.cat([d_s, torch.abs(d_s)], dim=-1))
        return feat_t1, feat_t2, diff_feat

    def encode_text_prompts(self, prompt_embeds: torch.Tensor) -> torch.Tensor:
        """Encode candidate pair prompt embeddings and extract EOS-aligned features."""
        bsz, seq_len, dim = prompt_embeds.shape
        target_len = self.positional_embedding.shape[0]
        eff_len = min(seq_len, target_len)
        if seq_len < target_len:
            pad = torch.zeros(bsz, target_len - seq_len, dim, device=prompt_embeds.device, dtype=prompt_embeds.dtype)
            prompt_embeds = torch.cat([prompt_embeds, pad], dim=1)
        else:
            prompt_embeds = prompt_embeds[:, :target_len, :]

        x = prompt_embeds + self.positional_embedding[:target_len].unsqueeze(0)
        x = self.text_encoder(x.permute(1, 0, 2)).permute(1, 0, 2)
        x = self.ln_final(x)
        text_feat = x[:, eff_len - 1, :]
        with torch.autocast(device_type=text_feat.device.type, enabled=False):
            projected = text_feat.float() @ self.text_projection
        return self.text_proj(projected)
