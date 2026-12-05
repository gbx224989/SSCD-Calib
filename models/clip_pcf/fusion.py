"""Cross-attention, Residual Mamba, DropKey pooling, and Gated Temporal FiLM modules."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DropKeyAttention(nn.Module):
    """Multi-head cross-attention applying key dropout (DropKey) during training."""

    def __init__(self, embed_dim: int, num_heads: int = 8, dropout: float = 0.1, dropkey_rate: float = 0.1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.attn_dropout = nn.Dropout(dropout)
        self.dropkey = nn.Dropout(dropkey_rate)

    def forward(
        self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, n_q, dim = query.shape
        n_k = key.shape[1]
        q = self.q_proj(query).view(bsz, n_q, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(key).view(bsz, n_k, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(value).view(bsz, n_k, self.num_heads, self.head_dim).transpose(1, 2)
        if self.training:
            k = self.dropkey(k)
        scores = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim**0.5)
        weights = self.attn_dropout(F.softmax(scores, dim=-1))
        out = torch.matmul(weights, v).transpose(1, 2).contiguous().view(bsz, n_q, dim)
        return self.out_proj(out), weights


class DropKeyTextQueryAttentionPooling(nn.Module):
    """Pools fused multimodal tokens using candidate text prompt query attention."""

    def __init__(
        self,
        feature_dim: int = 512,
        num_heads: int = 8,
        dropout: float = 0.1,
        dropkey_rate: float = 0.1,
        use_gate: bool = True,
    ):
        super().__init__()
        self.use_gate = use_gate
        self.query_proj = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.LayerNorm(feature_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feature_dim, feature_dim),
            nn.LayerNorm(feature_dim),
        )
        if use_gate:
            self.gate = nn.Sequential(nn.Linear(feature_dim * 2, feature_dim), nn.Sigmoid())
        self.attention = DropKeyAttention(feature_dim, num_heads, dropout, dropkey_rate)

    def forward(self, sequence: torch.Tensor, text_features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        enhanced = self.query_proj(text_features)
        if self.use_gate:
            g = self.gate(torch.cat([text_features, enhanced], dim=-1))
            query = g * enhanced + (1.0 - g) * text_features
        else:
            query = enhanced
        pooled, weights = self.attention(query.unsqueeze(1), sequence, sequence)
        return pooled.squeeze(1), weights


class GatedFiLMLayer(nn.Module):
    """Gated Feature-wise Linear Modulation conditioned on candidate transition prompt."""

    def __init__(self, text_dim: int = 512, feature_dim: int = 512):
        super().__init__()
        self.gamma_gen = nn.Sequential(nn.Linear(text_dim, feature_dim), nn.Tanh())
        self.beta_gen = nn.Linear(text_dim, feature_dim)
        self.gate = nn.Sequential(nn.Linear(text_dim + feature_dim, feature_dim), nn.Sigmoid())

    def forward(self, features: torch.Tensor, text_embedding: torch.Tensor) -> torch.Tensor:
        gamma = self.gamma_gen(text_embedding)
        beta = self.beta_gen(text_embedding)
        modulated = (1.0 + gamma) * features + beta
        gate = self.gate(torch.cat([features, text_embedding], dim=-1))
        return gate * modulated + (1.0 - gate) * features


class QueryBasedDecomposer(nn.Module):
    """Expands a global feature vector into K diverse sub-tokens via cross-attention."""

    def __init__(self, feature_dim: int = 512, num_sub_tokens: int = 8, num_kv_tokens: int = 4, num_heads: int = 8):
        super().__init__()
        self.num_kv = num_kv_tokens
        self.queries = nn.Parameter(torch.randn(num_sub_tokens, feature_dim) * 0.02)
        self.kv_expand = nn.Sequential(nn.Linear(feature_dim, feature_dim * num_kv_tokens), nn.GELU())
        self.cross_attn = nn.MultiheadAttention(feature_dim, num_heads, batch_first=True)
        self.norm = nn.LayerNorm(feature_dim)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        bsz, dim = feat.shape
        q = self.queries.unsqueeze(0).expand(bsz, -1, -1)
        kv = self.kv_expand(feat).view(bsz, self.num_kv, dim)
        tokens, _ = self.cross_attn(q, kv, kv)
        return self.norm(tokens + q)


class MultiModalSequenceBuilder(nn.Module):
    """Decomposes T1, T2, diff, and text features into 4K typed multimodal tokens."""

    def __init__(self, feature_dim: int = 512, num_sub_tokens: int = 8, num_kv_tokens: int = 4):
        super().__init__()
        self.num_sub_tokens = num_sub_tokens
        self.decompose_t1 = QueryBasedDecomposer(feature_dim, num_sub_tokens, num_kv_tokens)
        self.decompose_t2 = QueryBasedDecomposer(feature_dim, num_sub_tokens, num_kv_tokens)
        self.decompose_diff = QueryBasedDecomposer(feature_dim, num_sub_tokens, num_kv_tokens)
        self.decompose_text = QueryBasedDecomposer(feature_dim, num_sub_tokens, num_kv_tokens)
        self.type_embeddings = nn.Parameter(torch.randn(4, feature_dim) * 0.02)
        self.pos_embed = nn.Parameter(torch.randn(1, 4 * num_sub_tokens, feature_dim) * 0.02)

    def forward(
        self,
        text_feat: torch.Tensor,
        feat_t1: torch.Tensor,
        feat_t2: torch.Tensor,
        diff_feat: torch.Tensor,
    ) -> torch.Tensor:
        seq = torch.cat(
            [
                self.decompose_t1(feat_t1),
                self.decompose_t2(feat_t2),
                self.decompose_diff(diff_feat),
                self.decompose_text(text_feat),
            ],
            dim=1,
        )
        type_emb = self.type_embeddings.unsqueeze(1).expand(4, self.num_sub_tokens, -1).reshape(1, 4 * self.num_sub_tokens, -1)
        return seq + type_emb + self.pos_embed


class MultimodalFusionBlock(nn.Module):
    """Fuses text, T1, T2, and difference features via Mamba (or Transformer fallback) + DropKey + FiLM."""

    def __init__(
        self,
        feature_dim: int = 512,
        n_layers: int = 2,
        num_sub_tokens: int = 8,
        num_kv_tokens: int = 4,
        dropkey_rate: float = 0.10,
        use_mamba: bool = True,
    ):
        super().__init__()
        self.seq_builder = MultiModalSequenceBuilder(feature_dim, num_sub_tokens, num_kv_tokens)
        self.pre_norm = nn.LayerNorm(feature_dim)

        blocks = []
        if use_mamba:
            try:
                from mamba_ssm import Mamba  # type: ignore

                blocks = [Mamba(d_model=feature_dim) for _ in range(n_layers)]
            except ImportError:
                use_mamba = False
        if not use_mamba:
            blocks = [
                nn.TransformerEncoderLayer(
                    d_model=feature_dim, nhead=8, dim_feedforward=2048, dropout=0.1, batch_first=True
                )
                for _ in range(n_layers)
            ]

        self.use_mamba = use_mamba
        self.blocks = nn.ModuleList(blocks)
        self.norms = nn.ModuleList([nn.LayerNorm(feature_dim) for _ in range(n_layers)])
        self.pooling = DropKeyTextQueryAttentionPooling(feature_dim, num_heads=8, dropout=0.1, dropkey_rate=dropkey_rate)
        self.film_layer = GatedFiLMLayer(feature_dim, feature_dim)

    def forward(
        self,
        text_features: torch.Tensor,
        feat_t1: torch.Tensor,
        feat_t2: torch.Tensor,
        diff_feat: torch.Tensor,
    ) -> torch.Tensor:
        x = self.pre_norm(self.seq_builder(text_features, feat_t1, feat_t2, diff_feat))
        for block, norm in zip(self.blocks, self.norms):
            x = norm(x + block(x))
        pooled, _ = self.pooling(x, text_features)
        return self.film_layer(pooled, text_features)
