"""Candidate-conditioned prompt learner, temporal branch heads, and prompt perturbation."""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence


class PromptLearner(nn.Module):
    """Learnable CoOp-style context prompts assembled for ordered category pairs (q1, q2)."""

    EOS_TOKEN_ID = 49407

    def __init__(
        self,
        clip_model: nn.Module,
        classnames: Sequence[str],
        tokenize_fn,
        n_ctx: int = 16,
        ctx_init_template: str = "a satellite image of",
        change_mode: str = "interleaved",
    ):
        super().__init__()
        self.classnames = [" ".join(c.replace("_", " ").split()) for c in classnames]
        self.n_cls = len(self.classnames)
        self.n_ctx = n_ctx
        self.change_mode = change_mode
        self.token_embedding = clip_model.token_embedding
        self.token_embedding.requires_grad_(False)
        ctx_dim = clip_model.ln_final.weight.shape[0]
        device = clip_model.token_embedding.weight.device

        ctx_vectors = self._init_ctx_from_template(tokenize_fn, ctx_init_template, ctx_dim, device)
        self.ctx = nn.Parameter(ctx_vectors.float())
        self._register_class_embeddings(tokenize_fn, device)

    def _init_ctx_from_template(
        self, tokenize_fn, template: str, ctx_dim: int, device: torch.device
    ) -> torch.Tensor:
        with torch.no_grad():
            tokenized = tokenize_fn([template]).to(device)
            embeds = self.token_embedding(tokenized).float()[0]
            eos = (tokenized[0] == self.EOS_TOKEN_ID).nonzero(as_tuple=True)[0]
            end = int(eos[0].item()) if len(eos) > 0 else min(self.n_ctx + 1, embeds.shape[0])
            embeds = embeds[1:end]

        if embeds.shape[0] >= self.n_ctx:
            return embeds[: self.n_ctx].clone()
        pad = torch.empty(self.n_ctx - embeds.shape[0], ctx_dim, device=device, dtype=torch.float32)
        nn.init.normal_(pad, std=0.02)
        return torch.cat([embeds, pad], dim=0)

    def _register_class_embeddings(self, tokenize_fn, device: torch.device) -> None:
        with torch.no_grad():
            tokenized = tokenize_fn(self.classnames).to(device)
            all_embeds = self.token_embedding(tokenized).float()
            valid: List[torch.Tensor] = []
            for i, tokens in enumerate(tokenized):
                eos = (tokens == self.EOS_TOKEN_ID).nonzero(as_tuple=True)[0]
                length = int(eos[0].item()) - 1 if len(eos) > 0 else len(tokens) - 1
                valid.append(all_embeds[i, 1 : length + 1, :])
            self.register_buffer("class_embeds_table", pad_sequence(valid, batch_first=True, padding_value=0.0))

            tok_to = tokenize_fn(["to"]).to(device)
            self.register_buffer("connector_to", self.token_embedding(tok_to).float()[0, 1, :])

    def forward_change_pair(self, class_idx_a: torch.Tensor, class_idx_b: torch.Tensor) -> torch.Tensor:
        """Assemble prompt token embeddings for batch of candidate pairs ``(class_idx_a, class_idx_b)``."""
        bsz = class_idx_a.shape[0]
        ctx = self.ctx.unsqueeze(0).expand(bsz, -1, -1)
        embeds_a = self.class_embeds_table[class_idx_a]
        embeds_b = self.class_embeds_table[class_idx_b]

        if self.change_mode == "interleaved":
            n1 = self.n_ctx // 3
            n2 = self.n_ctx // 3
            return torch.cat([ctx[:, :n1, :], embeds_a, ctx[:, n1 : n1 + n2, :], embeds_b, ctx[:, n1 + n2 :, :]], dim=1)
        if self.change_mode == "sequential":
            to_tok = self.connector_to.unsqueeze(0).unsqueeze(0).expand(bsz, 1, -1)
            return torch.cat([ctx, embeds_a, to_tok, embeds_b], dim=1)
        raise ValueError(f"Unsupported change_mode: {self.change_mode}")


class TemporalBranchClassifier(nn.Module):
    """Time-specific classification head modulating fused representation with F_t via FiLM."""

    def __init__(self, fused_dim: int = 512, temporal_dim: int = 512, num_classes: int = 10):
        super().__init__()
        self.gamma = nn.Sequential(nn.Linear(temporal_dim, fused_dim), nn.Tanh())
        self.beta = nn.Linear(temporal_dim, fused_dim)
        self.classifier = nn.Sequential(
            nn.Linear(fused_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes),
        )

    def forward(self, fused: torch.Tensor, temporal_feat: torch.Tensor) -> torch.Tensor:
        modulated = (1.0 + self.gamma(temporal_feat)) * fused + self.beta(temporal_feat)
        return self.classifier(modulated)


def apply_prompt_perturbation(
    label_t1: torch.Tensor,
    label_t2: torch.Tensor,
    num_classes: int,
    perturb_prob: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Replace ground-truth prompt pair with a distinct candidate pair at probability p."""
    if perturb_prob <= 0.0:
        return label_t1, label_t2
    bsz = label_t1.shape[0]
    dev = label_t1.device
    corrupt_mask = torch.rand(bsz, device=dev) < float(perturb_prob)
    rand_t1 = torch.randint(0, num_classes, (bsz,), device=dev)
    rand_t2 = torch.randint(0, num_classes, (bsz,), device=dev)
    same_as_gt = (rand_t1 == label_t1) & (rand_t2 == label_t2)
    rand_t2 = torch.where(same_as_gt, (rand_t2 + 1) % num_classes, rand_t2)
    cond_t1 = torch.where(corrupt_mask, rand_t1, label_t1)
    cond_t2 = torch.where(corrupt_mask, rand_t2, label_t2)
    return cond_t1, cond_t2
