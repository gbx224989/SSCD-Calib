"""CLIP-PCF main model assembly, ranking objective, and C x C matrix evaluation."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import CLIPBackbone
from .fusion import MultimodalFusionBlock
from .prompt_head import PromptLearner, TemporalBranchClassifier


class CLIPPCF(nn.Module):
    """CLIP-PCF: non-additive C x C Joint Transition Scoring model.

    For each candidate transition pair (q1, q2), candidate-conditioned multimodal
    fusion produces S_{q1, q2} = L1^{(q1, q2)}[q1] + L2^{(q1, q2)}[q2].
    """

    def __init__(
        self,
        clip_model: nn.Module,
        scene_classes: Sequence[str],
        tokenize_fn,
        feature_dim: int = 512,
        n_ctx: int = 16,
        n_mamba_layers: int = 2,
        dropkey_rate: float = 0.10,
        num_sub_tokens: int = 8,
        num_kv_tokens: int = 4,
        use_triple_diff: bool = True,
        use_mamba: bool = True,
    ):
        super().__init__()
        self.scene_classes = list(scene_classes)
        self.num_classes = len(self.scene_classes)

        self.backbone = CLIPBackbone(clip_model, feature_dim=feature_dim, use_triple_diff=use_triple_diff)
        self.prompt_learner = PromptLearner(
            clip_model=clip_model,
            classnames=self.scene_classes,
            tokenize_fn=tokenize_fn,
            n_ctx=n_ctx,
            ctx_init_template="a satellite image of",
            change_mode="interleaved",
        )
        self.fusion = MultimodalFusionBlock(
            feature_dim=feature_dim,
            n_layers=n_mamba_layers,
            num_sub_tokens=num_sub_tokens,
            num_kv_tokens=num_kv_tokens,
            dropkey_rate=dropkey_rate,
            use_mamba=use_mamba,
        )
        self.branch_t1 = TemporalBranchClassifier(feature_dim, feature_dim, self.num_classes)
        self.branch_t2 = TemporalBranchClassifier(feature_dim, feature_dim, self.num_classes)

    def forward_with_feats(
        self,
        image_t1: torch.Tensor,
        image_t2: torch.Tensor,
        cond_a: torch.Tensor,
        cond_b: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass conditioned on prompt pair ``(cond_a, cond_b)``, returning cached visual features."""
        feat_t1, feat_t2, diff_feat = self.backbone.encode_bitemporal_with_diff(image_t1, image_t2)
        text_prompts = self.prompt_learner.forward_change_pair(cond_a, cond_b)
        text_features = self.backbone.encode_text_prompts(text_prompts)
        fused = self.fusion(text_features, feat_t1, feat_t2, diff_feat)
        logits_t1 = self.branch_t1(fused, feat_t1)
        logits_t2 = self.branch_t2(fused, feat_t2)
        return logits_t1, logits_t2, feat_t1, feat_t2, diff_feat

    def forward(
        self,
        image_t1: torch.Tensor,
        image_t2: torch.Tensor,
        cond_a: Optional[torch.Tensor] = None,
        cond_b: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
        """If condition indices are provided, return (logits_t1, logits_t2); otherwise return full [B, C, C] matrix."""
        if cond_a is not None and cond_b is not None:
            l1, l2, *_ = self.forward_with_feats(image_t1, image_t2, cond_a, cond_b)
            return l1, l2
        return self.predict_all_pair_scores(image_t1, image_t2).view(-1, self.num_classes, self.num_classes)

    def score_pairs_from_feats(
        self,
        feat_t1: torch.Tensor,
        feat_t2: torch.Tensor,
        diff_feat: torch.Tensor,
        class_idx_a: torch.Tensor,
        class_idx_b: torch.Tensor,
    ) -> torch.Tensor:
        """Compute scalar pair scores S_{a,b} = L1[a] + L2[b] reusing visual embeddings."""
        text_prompts = self.prompt_learner.forward_change_pair(class_idx_a, class_idx_b)
        text_features = self.backbone.encode_text_prompts(text_prompts)
        fused = self.fusion(text_features, feat_t1, feat_t2, diff_feat)
        lt1 = self.branch_t1(fused, feat_t1)
        lt2 = self.branch_t2(fused, feat_t2)
        idx = torch.arange(feat_t1.size(0), device=feat_t1.device)
        return lt1[idx, class_idx_a] + lt2[idx, class_idx_b]

    @torch.no_grad()
    def predict_all_pair_scores(
        self, image_t1: torch.Tensor, image_t2: torch.Tensor, pairs_per_chunk: int = 50
    ) -> torch.Tensor:
        """Evaluate all C^2 ordered category pairs in chunks, returning [B, C*C] score matrix."""
        self.eval()
        bsz, dev = image_t1.shape[0], image_t1.device
        c = self.num_classes
        feat_t1, feat_t2, diff_feat = self.backbone.encode_bitemporal_with_diff(image_t1, image_t2)

        all_a = torch.arange(c, device=dev).repeat_interleave(c)
        all_b = torch.arange(c, device=dev).repeat(c)
        num_pairs = c * c
        all_scores = torch.empty(bsz, num_pairs, device=dev, dtype=torch.float32)

        for start in range(0, num_pairs, pairs_per_chunk):
            end = min(start + pairs_per_chunk, num_pairs)
            chunk_len = end - start
            ca, cb = all_a[start:end], all_b[start:end]

            ft1_exp = feat_t1.unsqueeze(1).expand(bsz, chunk_len, -1).reshape(bsz * chunk_len, -1)
            ft2_exp = feat_t2.unsqueeze(1).expand(bsz, chunk_len, -1).reshape(bsz * chunk_len, -1)
            diff_exp = diff_feat.unsqueeze(1).expand(bsz, chunk_len, -1).reshape(bsz * chunk_len, -1)
            idx_a = ca.unsqueeze(0).expand(bsz, -1).reshape(bsz * chunk_len)
            idx_b = cb.unsqueeze(0).expand(bsz, -1).reshape(bsz * chunk_len)

            text_prompts = self.prompt_learner.forward_change_pair(idx_a, idx_b)
            text_features = self.backbone.encode_text_prompts(text_prompts)
            fused = self.fusion(text_features, ft1_exp, ft2_exp, diff_exp)
            lt1 = self.branch_t1(fused, ft1_exp).view(bsz, chunk_len, c)
            lt2 = self.branch_t2(fused, ft2_exp).view(bsz, chunk_len, c)

            pidx = torch.arange(chunk_len, device=dev)
            all_scores[:, start:end] = lt1[:, pidx, ca] + lt2[:, pidx, cb]

        return all_scores

    def get_param_groups(self, lr_main: float = 1e-4, lr_prompt: float = 1e-3) -> List[Dict]:
        """Build optimizer parameter groups separating prompt learner from main network."""
        prompt_params = [p for p in self.prompt_learner.parameters() if p.requires_grad]
        prompt_ids = {id(p) for p in prompt_params}
        main_params = [p for p in self.parameters() if p.requires_grad and id(p) not in prompt_ids]
        return [
            {"params": main_params, "lr": lr_main},
            {"params": prompt_params, "lr": lr_prompt},
        ]


def compute_ranking_loss(
    model: CLIPPCF,
    feat_t1: torch.Tensor,
    feat_t2: torch.Tensor,
    diff_feat: torch.Tensor,
    label_t1: torch.Tensor,
    label_t2: torch.Tensor,
    num_classes: int,
    k_neg: int = 4,
    margin: float = 0.3,
) -> torch.Tensor:
    """Pairwise margin ranking loss separating true pair (y1, y2) from K sampled negatives."""
    bsz, dev = label_t1.shape[0], label_t1.device
    gt_scores = model.score_pairs_from_feats(feat_t1, feat_t2, diff_feat, label_t1, label_t2)

    neg_a = torch.randint(0, num_classes, (bsz, k_neg), device=dev)
    neg_b = torch.randint(0, num_classes, (bsz, k_neg), device=dev)
    same = (neg_a == label_t1.unsqueeze(1)) & (neg_b == label_t2.unsqueeze(1))
    neg_b = torch.where(same, (neg_b + 1) % num_classes, neg_b)

    ft1_k = feat_t1.unsqueeze(1).expand(bsz, k_neg, -1).reshape(bsz * k_neg, -1)
    ft2_k = feat_t2.unsqueeze(1).expand(bsz, k_neg, -1).reshape(bsz * k_neg, -1)
    diff_k = diff_feat.unsqueeze(1).expand(bsz, k_neg, -1).reshape(bsz * k_neg, -1)
    neg_scores = model.score_pairs_from_feats(ft1_k, ft2_k, diff_k, neg_a.reshape(-1), neg_b.reshape(-1))
    neg_scores = neg_scores.view(bsz, k_neg)
    return F.relu(margin - (gt_scores.unsqueeze(1) - neg_scores)).mean()


def create_clip_pcf(
    clip_model: nn.Module,
    scene_classes: Sequence[str],
    tokenize_fn,
    **kwargs,
) -> CLIPPCF:
    """Factory constructing CLIPPCF."""
    return CLIPPCF(clip_model=clip_model, scene_classes=scene_classes, tokenize_fn=tokenize_fn, **kwargs)
