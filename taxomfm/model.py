"""Taxonomy-aware encoder and compositional decoder for the public demo."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .taxonomy import CLS_NODE_ID, LEVELS, LEVEL_TO_ID, NUM_RELATIONS, DecoderTransition

class TaxonomyRelationBias(nn.Module):
    def __init__(self, num_relations: int, num_heads: int):
        super().__init__()
        self.emb = nn.Embedding(num_relations, num_heads)
        nn.init.zeros_(self.emb.weight)

    def forward(self, relation_ids: torch.Tensor) -> torch.Tensor:
        return self.emb(relation_ids).permute(0, 3, 1, 2).contiguous()


class RelationBiasedSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor, relation_bias: torch.Tensor) -> torch.Tensor:
        batch, width, dim = x.shape
        qkv = self.qkv(x).view(batch, width, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        logits = logits + relation_bias
        logits = logits.masked_fill(~attention_mask[:, None, None, :], -1e9)
        attn = self.dropout(F.softmax(logits, dim=-1))
        y = torch.matmul(attn, v).transpose(1, 2).contiguous().view(batch, width, dim)
        return self.out(y)


class TransformerBlock(nn.Module):
    def __init__(self, cfg: EncoderConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = RelationBiasedSelfAttention(cfg.d_model, cfg.n_heads, cfg.dropout)
        self.drop1 = nn.Dropout(cfg.dropout)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.ffn = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.dim_feedforward),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.dim_feedforward, cfg.d_model),
        )
        self.drop2 = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor, relation_bias: torch.Tensor) -> torch.Tensor:
        x = x + self.drop1(self.attn(self.ln1(x), attention_mask, relation_bias))
        x = x + self.drop2(self.ffn(self.ln2(x)))
        return x


class LevelAttentionPooling(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.score = nn.Linear(d_model, 1)

    def forward(self, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        logits = self.score(h).squeeze(-1).masked_fill(~mask, -1e9)
        weights = F.softmax(logits, dim=-1)
        pooled = torch.sum(h * weights.unsqueeze(-1), dim=1)
        empty = ~mask.any(dim=1)
        if empty.any():
            pooled = pooled.clone()
            pooled[empty] = 0.0
        return pooled


@dataclass
class EncoderConfig:
    num_nodes: int
    d_model: int = 512
    z_dim: int = 512
    n_heads: int = 8
    n_layers: int = 8
    dim_feedforward: int = 512
    dropout: float = 0.1


class TaxonomyAwareEncoder(nn.Module):
    def __init__(self, cfg: EncoderConfig):
        super().__init__()
        self.cfg = cfg
        self.node_emb = nn.Embedding(cfg.num_nodes, cfg.d_model, padding_idx=0)
        self.level_emb = nn.Embedding(len(LEVEL_TO_ID), cfg.d_model)
        self.state_emb = nn.Embedding(3, cfg.d_model)
        self.abundance_mlp = nn.Sequential(nn.Linear(1, 64), nn.GELU(), nn.Linear(64, cfg.d_model))
        self.rel_bias = TaxonomyRelationBias(NUM_RELATIONS, cfg.n_heads)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.final_ln = nn.LayerNorm(cfg.d_model)
        self.pool = LevelAttentionPooling(cfg.d_model)
        self.fusion = nn.Sequential(
            nn.Linear(cfg.d_model * 5, cfg.dim_feedforward),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.dim_feedforward, cfg.z_dim),
        )

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        node_ids = batch["node_ids"]
        level_ids = batch["level_ids"]
        hidden = (
            self.node_emb(node_ids)
            + self.level_emb(level_ids)
            + self.abundance_mlp(batch["abundance_feats"])
            + self.state_emb(batch["mask_flags"].clamp(0, 2))
        )
        relation_bias = self.rel_bias(batch["relation_ids"])
        valid = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        for block in self.blocks:
            hidden = block(hidden, batch["attention_mask"], relation_bias) * valid
        hidden = self.final_ln(hidden) * valid
        pooled_by_level = {
            "cls": self.pool(hidden, node_ids.eq(CLS_NODE_ID)),
        }
        for level in LEVELS:
            pooled_by_level[level] = self.pool(
                hidden,
                batch["attention_mask"] & level_ids.eq(LEVEL_TO_ID[level]),
            )
        pooled = [pooled_by_level["cls"], *(pooled_by_level[level] for level in LEVELS)]
        sample_embedding = self.fusion(torch.cat(pooled, dim=-1))
        return {
            "hidden_states": hidden,
            "sample_embedding": sample_embedding,
            **{f"pooled_{name}": value for name, value in pooled_by_level.items()},
        }


class TransitionModule(nn.Module):
    def __init__(self, spec: DecoderTransition, edge_type: int):
        super().__init__()
        self.name = spec.name
        self.child_level = spec.child_level
        self.parent_level = spec.parent_level
        self.num_parents = int(spec.num_parents)
        self.edge_type = int(edge_type)
        self.register_buffer("child_index", torch.as_tensor(spec.child_index, dtype=torch.long))
        self.register_buffer("parent_index", torch.as_tensor(spec.parent_index, dtype=torch.long))
        self.register_buffer("child_node_ids", torch.as_tensor(spec.child_node_ids, dtype=torch.long))
        self.register_buffer("parent_node_ids", torch.as_tensor(spec.parent_node_ids, dtype=torch.long))


class _HierarchyEdgeScorer(nn.Module):
    def __init__(self, z_dim: int, d_model: int, transitions: list[DecoderTransition]):
        super().__init__()
        self.root_emb = nn.Parameter(torch.empty(d_model))
        nn.init.normal_(self.root_emb, std=0.02)
        self.edge_emb = nn.Embedding(len(transitions), d_model)
        self.z_proj = nn.Linear(z_dim, d_model)
        self.parent_proj = nn.Linear(d_model, d_model, bias=False)
        self.child_proj = nn.Linear(d_model, d_model, bias=False)
        self.score = nn.Linear(d_model, 1, bias=False)
        self.transitions = nn.ModuleList(
            [TransitionModule(spec, edge_type=i) for i, spec in enumerate(transitions)]
        )

    def _scores(
        self,
        z: torch.Tensor,
        transition: TransitionModule,
        node_embedding: nn.Embedding,
    ) -> torch.Tensor:
        child = node_embedding(transition.child_node_ids)
        if transition.parent_level is None:
            parent = self.root_emb.unsqueeze(0).expand_as(child)
        else:
            parent = node_embedding(transition.parent_node_ids)
        edge = self.edge_emb.weight[transition.edge_type]
        hidden = torch.tanh(
            self.z_proj(z).unsqueeze(1)
            + self.parent_proj(parent).unsqueeze(0)
            + self.child_proj(child).unsqueeze(0)
            + edge.view(1, 1, -1)
        )
        return self.score(hidden).squeeze(-1)




def segment_log_softmax(scores, group, num_groups, active=None):
    """Normalize only reachable edges; empty parent groups have no arithmetic."""
    if active is None:
        active = torch.ones_like(group, dtype=torch.bool)
    # Wide sibling groups with many tiny terms lose mass under FP32 atomic
    # scatter accumulation. Normalize in FP64, then expose FP32 log values.
    work = scores.double()[:, active]
    ids = group[active].unsqueeze(0).expand(work.shape[0], -1)
    maximum = work.new_full((work.shape[0], num_groups), -torch.inf)
    maximum.scatter_reduce_(1, ids, work, reduce="amax", include_self=True)
    centered = work - maximum.gather(1, ids)
    sums = work.new_zeros((work.shape[0], num_groups))
    sums.scatter_add_(1, ids, centered.exp())
    values = centered - sums.gather(1, ids).log()
    output = scores.float().new_full(scores.shape, -torch.inf)
    output[:, active] = values.float()
    return output


class HierarchicalCompositionalDecoder(_HierarchyEdgeScorer):
    def __init__(self, z_dim, d_model, transitions):
        super().__init__(z_dim, d_model, transitions)
        # Exclude branches without a path to a species leaf.
        reachable = torch.ones(len(self.transitions[-1].child_index), dtype=torch.bool)
        for transition in reversed(self.transitions):
            active = reachable[transition.child_index]
            transition.register_buffer("active_edges", active, persistent=False)
            parents = torch.zeros(transition.num_parents, dtype=torch.bool)
            parents[transition.parent_index[active]] = True
            reachable = parents
        if not reachable.all():
            raise ValueError("Taxonomy has no reachable species from its root")

    def forward(self, z, node_embedding):
        log_profiles, log_conditional = {}, {}
        for t in self.transitions:
            scores = self._scores(z, t, node_embedding)
            log_q = segment_log_softmax(scores, t.parent_index, t.num_parents, t.active_edges)
            parent = scores.float().new_zeros((len(z), 1)) if t.parent_level is None else log_profiles[t.parent_level]
            child = log_q.new_full(log_q.shape, -torch.inf)
            child[:, t.child_index] = parent[:, t.parent_index] + log_q
            log_profiles[t.child_level] = child
            log_conditional[t.name] = log_q
        return {"log_profiles": log_profiles, "log_conditional": log_conditional,
                "profiles": {k: v.exp() for k, v in log_profiles.items()},
                "conditional": {k: v.exp() for k, v in log_conditional.items()}}


class TaxoMFM(nn.Module):
    def __init__(self, config: EncoderConfig, taxonomy):
        super().__init__()
        if config.num_nodes != taxonomy.num_nodes:
            raise ValueError("Encoder vocabulary size does not match the taxonomy")
        self.encoder = TaxonomyAwareEncoder(config)
        self.decoder = HierarchicalCompositionalDecoder(config.z_dim, config.d_model, taxonomy.transitions())

    def forward(self, batch):
        encoded = self.encoder(batch)
        return {**encoded, **self.decoder(encoded["sample_embedding"], self.encoder.node_emb)}


class FrozenEncoderMLP(nn.Module):
    """Keep the encoder fixed and in eval mode while training a two-layer head."""
    def __init__(self, encoder, output_dim: int, dropout: float = 0.2):
        super().__init__()
        self.encoder = encoder.requires_grad_(False)
        self.encoder.eval()
        width = encoder.cfg.z_dim
        self.head = nn.Sequential(nn.Linear(width, width), nn.GELU(),
                                  nn.Dropout(dropout), nn.Linear(width, output_dim))

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        return self

    def forward(self, batch):
        with torch.no_grad():
            embedding = self.encoder(batch)["sample_embedding"]
        return self.head(embedding)
