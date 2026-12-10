"""
Faithful implementation of GPT / nGPT Transformer block heads and contrastive/geometric objectives
matching EmpiricalCircumplexModel (ACL 2026), plus CrossEntropy and Dual-Geometry objectives.
"""
import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def justnorm(tensor: torch.Tensor, dim: int = -1, eps: float = 1e-12) -> torch.Tensor:
    denom = tensor.norm(p=2, dim=dim, keepdim=True).clamp_min(eps)
    return tensor / denom


def get_sinusoidal_embeddings(n_positions: int, dim: int, device: torch.device) -> torch.Tensor:
    position = torch.arange(n_positions, dtype=torch.float32, device=device).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32, device=device) * (-math.log(10000.0) / dim))
    sinusoidal_emb = torch.zeros((n_positions, dim), dtype=torch.float32, device=device)
    sinusoidal_emb[:, 0::2] = torch.sin(position * div_term)
    sinusoidal_emb[:, 1::2] = torch.cos(position * div_term)
    return sinusoidal_emb


def apply_rotary_position_embeddings(sinusoidal_pos: torch.Tensor, q: torch.Tensor, k: torch.Tensor):
    sin, cos = sinusoidal_pos.chunk(2, dim=-1)
    sin = sin.to(dtype=q.dtype)
    cos = cos.to(dtype=q.dtype)
    q_rot = torch.stack((-q[..., 1::2], q[..., ::2]), dim=-1)
    k_rot = torch.stack((-k[..., 1::2], k[..., ::2]), dim=-1)
    q_rot = torch.reshape(q_rot, q.shape[:-1] + (q.shape[-1] // 2, 2)) * torch.stack((cos, sin), dim=-1)
    k_rot = torch.reshape(k_rot, k.shape[:-1] + (k.shape[-1] // 2, 2)) * torch.stack((cos, sin), dim=-1)
    return torch.reshape(q_rot, q.shape), torch.reshape(k_rot, k.shape)


class RMSNorm(nn.Module):
    def __init__(self, embdim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(embdim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        xf = x.float()
        norm = torch.mean(xf * xf, dim=-1, keepdim=True)
        xnorm = xf * torch.rsqrt(norm + self.eps)
        return xnorm.to(dtype=dtype) * self.weight


class TransformerHeadBlock(nn.Module):
    """Exact match to official EmpiricalCircumplexModel nGPT_model.Block (GPT or nGPT)."""

    def __init__(self, n_embd: int, n_head: int, use_ngpt: bool = True, bias: bool = False):
        super().__init__()
        self.n_embd = n_embd
        self.n_head = n_head
        self.use_ngpt = use_ngpt
        base_scale = 1.0 / (n_embd ** 0.5)

        self.key = nn.Linear(n_embd, n_embd, bias=bias)
        self.query = nn.Linear(n_embd, n_embd, bias=bias)
        self.value = nn.Linear(n_embd, n_embd, bias=bias)
        self.att_c_proj = nn.Linear(n_embd, n_embd, bias=bias)

        self.c_fc = nn.Linear(n_embd, 2 * 4 * n_embd, bias=bias)
        self.silu = nn.SiLU()
        self.mlp_c_proj = nn.Linear(4 * n_embd, n_embd, bias=bias)

        if not use_ngpt:
            self.rmsnorm_att = RMSNorm(n_embd)
            self.rmsnorm_mlp = RMSNorm(n_embd)
        else:
            self.attn_alpha_init_value = 0.05
            self.attn_alpha_init_scaling = base_scale
            self.attn_alpha = nn.Parameter(torch.ones(n_embd) * self.attn_alpha_init_scaling)

            self.mlp_alpha_init_value = 0.05
            self.mlp_alpha_init_scaling = base_scale
            self.mlp_alpha = nn.Parameter(torch.ones(n_embd) * self.mlp_alpha_init_scaling)

            self.sqk_init_value = 1.0
            self.sqk_init_scaling = base_scale
            self.sqk = nn.Parameter(torch.ones(n_embd) * self.sqk_init_scaling)

            self.suv_init_value = 1.0
            self.suv_init_scaling = 1.0
            self.suv = nn.Parameter(torch.ones(2 * 4 * n_embd) * self.suv_init_scaling)

    @torch.no_grad()
    def normalize_weights(self):
        if not self.use_ngpt:
            return
        self.query.weight.data.copy_(justnorm(self.query.weight.data, dim=1))
        self.key.weight.data.copy_(justnorm(self.key.weight.data, dim=1))
        self.value.weight.data.copy_(justnorm(self.value.weight.data, dim=1))
        self.c_fc.weight.data.copy_(justnorm(self.c_fc.weight.data, dim=1))
        self.att_c_proj.weight.data.copy_(justnorm(self.att_c_proj.weight.data, dim=0))
        self.mlp_c_proj.weight.data.copy_(justnorm(self.mlp_c_proj.weight.data, dim=0))

    def forward(self, h: torch.Tensor, attention_mask: Optional[torch.Tensor] = None, return_intermediates: bool = False):
        B, T, C = h.size()
        head_dim = C // self.n_head

        hin = self.rmsnorm_att(h) if not self.use_ngpt else h
        q = self.query(hin).view(B, T, self.n_head, head_dim)
        k = self.key(hin).view(B, T, self.n_head, head_dim)
        v = self.value(hin).view(B, T, self.n_head, head_dim)

        sin_pos = get_sinusoidal_embeddings(T, head_dim, device=q.device)
        q, k = apply_rotary_position_embeddings(sin_pos, q.transpose(1, 2), k.transpose(1, 2))
        v = v.transpose(1, 2)

        if self.use_ngpt:
            sqk = (self.sqk * (self.sqk_init_value / self.sqk_init_scaling)).view(1, self.n_head, 1, head_dim)
            q = sqk * justnorm(q, dim=-1)
            k = sqk * justnorm(k, dim=-1)

        sqrt_head_dim = head_dim ** 0.5
        attn_mask = attention_mask.view(B, 1, 1, T).bool() if attention_mask is not None else None

        if self.use_ngpt:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, scale=sqrt_head_dim, is_causal=False)
        else:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)

        y = y.to(dtype=q.dtype).transpose(1, 2).contiguous().view(B, T, C)
        h_att = self.att_c_proj(y)

        if not self.use_ngpt:
            h_after_att = h + h_att
        else:
            lr = torch.abs(self.attn_alpha * (self.attn_alpha_init_value / self.attn_alpha_init_scaling))
            a_norm = justnorm(h, dim=-1)
            b_norm = justnorm(h_att, dim=-1)
            h_after_att = justnorm(a_norm + lr * (b_norm - a_norm), dim=-1)

        hin2 = self.rmsnorm_mlp(h_after_att) if not self.use_ngpt else h_after_att
        uv = self.c_fc(hin2)
        if self.use_ngpt:
            suv = self.suv * ((self.suv_init_value / self.suv_init_scaling) * (C ** 0.5))
            uv = suv * uv
        u, v_mlp = torch.chunk(uv, 2, dim=-1)
        h_mlp = self.mlp_c_proj(u * self.silu(v_mlp))

        if not self.use_ngpt:
            h_out = h_after_att + h_mlp
        else:
            lr = torch.abs(self.mlp_alpha * (self.mlp_alpha_init_value / self.mlp_alpha_init_scaling))
            a_norm = justnorm(h_after_att, dim=-1)
            b_norm = justnorm(h_mlp, dim=-1)
            h_out = justnorm(a_norm + lr * (b_norm - a_norm), dim=-1)

        if return_intermediates:
            return h_out, {"input": h, "attn": h_att, "after_attn": h_after_att, "mlp": h_mlp, "output": h_out}
        return h_out


def pool_hidden(h: torch.Tensor, attention_mask: torch.Tensor, pool_type: str) -> torch.Tensor:
    if pool_type == "cls":
        return h[:, 0]
    elif pool_type == "last":
        # Last non-padding token
        lengths = attention_mask.long().sum(dim=1) - 1
        lengths = lengths.clamp(min=0)
        return h[torch.arange(h.size(0), device=h.device), lengths]
    elif pool_type == "mean":
        mask = attention_mask.unsqueeze(-1).to(dtype=h.dtype)
        return (h * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
    else:
        raise ValueError(f"Unknown pool_type: {pool_type}")


def compute_sincere_loss(embeddings: torch.Tensor, labels: torch.Tensor, tau: float = 0.05) -> torch.Tensor:
    z = F.normalize(embeddings.float(), dim=1)
    B = z.size(0)
    lbls = labels.view(-1)
    sim = torch.matmul(z.float(), z.float().t()).float()
    logits = sim / tau
    self_mask = torch.eye(B, dtype=torch.bool, device=z.device)
    pos_mask = (lbls.unsqueeze(0) == lbls.unsqueeze(1)) & (~self_mask)
    neg_mask = (~pos_mask) & (~self_mask)
    if not pos_mask.any():
        return torch.zeros((), device=z.device, requires_grad=True)

    # Numerically stable log-sum-exp formulation matching official SINCERE (log_of_sum=False)
    # For each (i, j) in pos_mask: - (logits_ij - log(exp(logits_ij) + sum_{k in neg_i} exp(logits_ik)))
    neg_logits = logits.masked_fill(~neg_mask, float("-inf"))
    log_sum_exp_neg = torch.logsumexp(neg_logits, dim=1, keepdim=True)  # [B, 1]
    log_denom = torch.logaddexp(logits, log_sum_exp_neg)
    log_prob = logits - log_denom

    valid = pos_mask.any(dim=1)
    pos_v = pos_mask[valid]
    mean_log_prob_pos = (log_prob[valid] * pos_v).sum(dim=1) / pos_v.sum(dim=1)
    return -mean_log_prob_pos.mean()


def compute_softcse_loss(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    label_angles_deg: torch.Tensor,
    tau: float = 0.05,
) -> torch.Tensor:
    z = F.normalize(embeddings.float(), dim=1)
    B = z.size(0)
    lbls = labels.view(-1)
    sim = torch.matmul(z.float(), z.float().t()).float()
    logits = sim / tau

    self_mask = torch.eye(B, dtype=torch.bool, device=z.device)
    pos_mask = (lbls.unsqueeze(0) == lbls.unsqueeze(1)) & (~self_mask)
    neg_mask = (~pos_mask) & (~self_mask)
    if not pos_mask.any():
        return torch.zeros((), device=z.device, requires_grad=True)

    angles = label_angles_deg[lbls]
    diff = (angles.unsqueeze(1) - angles.unsqueeze(0)).abs()
    diff = torch.minimum(diff, 360.0 - diff)
    s = torch.cos(diff * (math.pi / 180.0)).float()

    w = torch.zeros_like(sim, dtype=torch.float32)
    w[neg_mask] = 1.0 - s[neg_mask]
    neg_counts = neg_mask.sum(dim=1, keepdim=True).clamp_min(1)
    sum_w = (w * neg_mask).sum(dim=1, keepdim=True).clamp_min(1e-8)
    w = w * (neg_counts / sum_w)

    # Numerically stable log(sum_{k in neg} w_ik * exp(logits_ik))
    log_w = torch.log(w.clamp_min(1e-12))
    neg_weighted_logits = (logits + log_w).masked_fill(~neg_mask, float("-inf"))
    log_sum_exp_neg = torch.logsumexp(neg_weighted_logits, dim=1, keepdim=True)
    log_denom = torch.logaddexp(logits, log_sum_exp_neg)
    log_prob = logits - log_denom

    valid = pos_mask.any(dim=1)
    pos_v = pos_mask[valid]
    mean_log_prob_pos = (log_prob[valid] * pos_v).sum(dim=1) / pos_v.sum(dim=1)
    return -mean_log_prob_pos.mean()


def compute_circular_cse_loss(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    label_angles_deg: torch.Tensor,
    margin: float = 0.0,
) -> torch.Tensor:
    z = F.normalize(embeddings.float(), dim=1)
    B = z.size(0)
    lbls = labels.view(-1)
    sim = torch.matmul(z.float(), z.float().t()).float()

    angles = label_angles_deg[lbls]
    diff = (angles.unsqueeze(1) - angles.unsqueeze(0)).abs()
    diff = torch.minimum(diff, 360.0 - diff)
    target = torch.cos(diff * (math.pi / 180.0))

    same = lbls.unsqueeze(1) == lbls.unsqueeze(0)
    dist = torch.abs(sim - target)
    loss_same = F.relu(dist - margin).pow(2)
    loss_diff = dist.pow(2)
    loss_mat = torch.where(same, loss_same, loss_diff)

    triu = torch.triu(torch.ones(B, B, dtype=torch.bool, device=z.device), diagonal=1)
    return loss_mat[triu].mean()


def compute_dual_geometry_loss(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    label_angles_deg: torch.Tensor,
    num_classes: int,
    alpha: float = 0.5,
    mode: str = "gram_mix",
    tau: float = 0.05,
) -> torch.Tensor:
    """
    Dual-Geometry objectives testing whether high-D discriminability and 2D circumplex geometry
    can coexist without the Seed Paper's structural trade-off.
    - mode == 'gram_mix': Target off-diagonal cosine = alpha * cos(dtheta) + (1 - alpha) * (-1 / (E - 1))
      (exact convex combination of rank-2 circumplex Gram + rank-(E-1) regular simplex Gram!)
    - mode == 'subspace_split': Explicit orthogonal subspace split:
      dims [0:2] trained with CircularCSE (rank-2 circumplex),
      dims [2:] trained with SINCERE (orthogonal high-D simplex),
      scaled by sqrt(alpha) and sqrt(1 - alpha) so unit sphere holds globally.
    """
    lbls = labels.view(-1)
    B = embeddings.size(0)
    if mode == "gram_mix":
        z = F.normalize(embeddings.float(), dim=1)
        sim = torch.matmul(z.float(), z.float().t()).float()
        angles = label_angles_deg[lbls]
        diff = (angles.unsqueeze(1) - angles.unsqueeze(0)).abs()
        diff = torch.minimum(diff, 360.0 - diff)
        cos_circ = torch.cos(diff * (math.pi / 180.0))
        simplex_off = -1.0 / max(num_classes - 1, 1)
        same = lbls.unsqueeze(1) == lbls.unsqueeze(0)
        target_off = alpha * cos_circ + (1.0 - alpha) * simplex_off
        target = torch.where(same, torch.ones_like(sim), target_off)
        triu = torch.triu(torch.ones(B, B, dtype=torch.bool, device=z.device), diagonal=1)
        return (sim[triu] - target[triu]).pow(2).mean()
    elif mode == "bivariate_circ":
        z = F.normalize(embeddings.float(), dim=1)
        sim = torch.matmul(z.float(), z.float().t()).float()
        angles = label_angles_deg[lbls]
        diff = (angles.unsqueeze(1) - angles.unsqueeze(0)).abs()
        diff = torch.minimum(diff, 360.0 - diff)
        cos_circ = torch.cos(diff * (math.pi / 180.0)).float()
        same = lbls.unsqueeze(1) == lbls.unsqueeze(0)
        # Non-negative Bivariate Cone Circumplex (Cacioppo-Russell synthesis):
        # Opposite (180 deg) -> 0.0 (orthogonal, no antipodal cancellation!), Adjacent -> 0.933*alpha, Same -> 1.0
        target_off = alpha * 0.5 * (1.0 + cos_circ)
        target = torch.where(same, torch.ones_like(sim), target_off)
        triu = torch.triu(torch.ones(B, B, dtype=torch.bool, device=z.device), diagonal=1)
        return (sim[triu] - target[triu]).pow(2).mean()
    elif mode == "subspace_split":
        z_circ = F.normalize(embeddings[:, :2].float(), dim=1)
        z_disc = F.normalize(embeddings[:, 2:].float(), dim=1)
        l_circ = compute_circular_cse_loss(z_circ, lbls, label_angles_deg, margin=0.0)
        l_disc = compute_sincere_loss(z_disc, lbls, tau=tau)
        return alpha * l_circ + (1.0 - alpha) * l_disc
    else:
        raise ValueError(f"Unknown dual geometry mode: {mode}")
