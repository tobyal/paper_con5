"""
Exp 11 (Direction 3): Multi-Vector, Non-Negative Sparse Basis (SAE-like), and Factorized Dual-Channel
Representations for Resolving the Mixed-Emotion Antipodal & Neighbor-Competition Trade-off.

Trained strictly on SINGLE-LABEL Emolit-12 (zero multi-label supervision during training!)
and evaluated fairly on:
  (A) Single-label Emolit-12: V-Measure, LP Acc, Circumplex CD-r / Angle-r / WinPol-r, PCA2-VM
  (B) Out-of-distribution GoEmotions-9 single-label transfer
  (C) 420 REAL human-annotated GoEmotions DUAL-EMOTION texts:
      Adjacent (30-60 deg, n=318), Orthogonal (90-120 deg, n=60), Opposite/Bittersweet (150-180 deg, n=42)
      Metrics: Top2-Both, Top3-Both, Both-Positive Rate, Spurious Top-1 Rate, Dual-Margin.

Architectures compared on IDENTICAL frozen mE5-large (and Qwen3-Embedding-4B) features + lightweight trainable heads:
  1. SingleVec-SINCERE (1-vec simplex baseline)
  2. SingleVec-CircularCSE (1-vec rank-2 circle baseline)
  3. SingleVec-DualGram (1-vec α=0.25 dual geometry)
  4. SingleVec-BivarCirc (1-vec α=0.50 non-negative cone)
  5. NonNeg-SparseBasis (k-Sparse / L1 Non-Negative Bottleneck + Circumplex-Aligned Dictionary Atoms!)
  6. Factorized-DualChannel (Cacioppo-Berntson Evaluative Space: independent Positive-Channel + Negative-Channel + Circumplex-Channel!)
  7. MultiSlot-Attention (K=2 latent emotion slots with token-level cross-attention + diversity regularizer, scored via max-over-slots similarity!)
"""
import argparse
import json
import math
import os
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from transformers import AutoModel, AutoTokenizer
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, v_measure_score

from metrics import (
    ECM12_ANGLES,
    ECM12_POLARITY,
    angle_diff_deg,
    polarity_dist,
    compute_geometry_metrics,
    eval_vmeasure,
    l2_normalize,
)
from models import (
    compute_sincere_loss,
    compute_circular_cse_loss,
    compute_dual_geometry_loss,
)
from exp07_mixed_emotions import load_multilabel_goemotions, analyze_mixed_embeddings
from train_exp import set_seed


def evaluate_score_matrix_on_mixed(score_mat: np.ndarray, pairs: list, present: list):
    """Evaluate ANY [N, 12] emotion affinity/activation score matrix on 420 real dual-emotion texts."""
    l2i = {l: i for i, l in enumerate(present)}
    buckets = {"adjacent_30_60": [], "orthogonal_90_120": [], "opposite_150_180": []}
    for idx, (e1, e2) in enumerate(pairs):
        d_ang = angle_diff_deg(ECM12_ANGLES[e1], ECM12_ANGLES[e2])
        bname = "adjacent_30_60" if d_ang <= 60 else ("orthogonal_90_120" if d_ang <= 120 else "opposite_150_180")
        i1, i2 = l2i[e1], l2i[e2]
        sc = score_mat[idx]
        order = np.argsort(sc)[::-1]
        top1 = int(order[0])
        top2 = {int(order[0]), int(order[1])}
        top3 = {int(order[0]), int(order[1]), int(order[2])}
        s1, s2 = float(sc[i1]), float(sc[i2])
        max_other = float(np.max([sc[k] for k in range(len(present)) if k not in (i1, i2)]))
        buckets[bname].append({
            "both_in_top2": float({i1, i2} == top2),
            "both_in_top3": float({i1, i2}.issubset(top3)),
            "spurious_top1": float(top1 not in (i1, i2)),
            "both_positive": float(s1 > 0.0 and s2 > 0.0),
            "min_pair_score": min(s1, s2),
            "dual_margin": min(s1, s2) - max_other,
        })
    out = {}
    for bname, rows in buckets.items():
        if not rows:
            out[bname] = {"n": 0}
            continue
        out[bname] = {
            "n": len(rows),
            "both_in_top2": float(np.mean([r["both_in_top2"] for r in rows])),
            "both_in_top3": float(np.mean([r["both_in_top3"] for r in rows])),
            "spurious_top1_rate": float(np.mean([r["spurious_top1"] for r in rows])),
            "both_positive_rate": float(np.mean([r["both_positive"] for r in rows])),
            "min_pair_score": float(np.mean([r["min_pair_score"] for r in rows])),
            "dual_margin": float(np.mean([r["dual_margin"] for r in rows])),
        }
    return out


class MLPProjector(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.GELU(),
            nn.LayerNorm(out_dim),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, x):
        return self.net(x)


class NonNegSparseEmotionModel(nn.Module):
    """
    Non-Negative Sparse Dictionary / SAE-like Emotion Basis:
      - Encoder maps x -> non-negative sparse code a in R_+^M (M = 64 atoms; first 12 supervised/aligned, 52 free residual!)
      - Decoder D in R^{d x M} maps a -> z_circ (unit-norm circumplex embedding where dictionary atoms D[:, :12] sit on the ECM circle!)
      - Inference for mixed emotions uses the SPARSE NON-NEGATIVE CODE a (allowing joy + sadness to BOTH activate strongly without cancelling!)
        while z_circ provides the exact 2D/Dual circumplex geometric view!
    """
    def __init__(self, in_dim: int, emb_dim: int = 256, n_atoms: int = 48, topk: int = 4):
        super().__init__()
        self.topk = topk
        self.n_atoms = n_atoms
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, emb_dim),
            nn.GELU(),
            nn.LayerNorm(emb_dim),
            nn.Linear(emb_dim, n_atoms),
        )
        # Learnable emotion dictionary atoms D [n_atoms, emb_dim]
        self.dict_atoms = nn.Parameter(torch.randn(n_atoms, emb_dim) * 0.05)
        self.rec_head = nn.Linear(n_atoms, in_dim)

    def forward(self, x):
        pre = self.encoder(x)
        # Non-negative ReLU + soft Top-k sparsity
        a = F.relu(pre)
        if self.topk > 0 and self.topk < self.n_atoms:
            vals, idx = torch.topk(a, k=self.topk, dim=-1)
            mask = torch.zeros_like(a).scatter_(1, idx, 1.0)
            a_sparse = a * mask
        else:
            a_sparse = a
        D_norm = F.normalize(self.dict_atoms, dim=-1)
        z_rec_emb = a_sparse @ D_norm  # weighted linear combination of circumplex atoms
        x_hat = self.rec_head(a_sparse)
        return a_sparse, a, z_rec_emb, D_norm, x_hat


class FactorizedDualChannelModel(nn.Module):
    """
    Cacioppo & Berntson Evaluative Space Model:
      - Channel 1 (Positive / Neutral-High): 1-vs-rest binary-activated affective channels on unit vectors
      - Channel 2 (Negative / Neutral-Low): independent non-competing activation channel
      - Channel 3 (Circumplex Embedding): DualGram embedding for global visualization & clustering
      Concretely: predicts 12 independent sigmoid-gated emotion activation strengths s_k >= 0 (trained with BCE on single-label one-hot!)
      coupled with a DualGram circumplex embedding z_circ!
      Zero softmax competition between Positive and Negative channels -> joy and sadness can BOTH activate at 0.9!
    """
    def __init__(self, in_dim: int, emb_dim: int = 256, n_classes: int = 12):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, emb_dim),
            nn.GELU(),
            nn.LayerNorm(emb_dim),
        )
        self.pos_branch = nn.Sequential(nn.Linear(emb_dim, emb_dim), nn.GELU(), nn.Linear(emb_dim, 6))  # 5 pos + surprise
        self.neg_branch = nn.Sequential(nn.Linear(emb_dim, emb_dim), nn.GELU(), nn.Linear(emb_dim, 6))  # 5 neg + calmness
        self.circ_branch = nn.Linear(emb_dim, emb_dim)

    def forward(self, x):
        h = self.trunk(x)
        pos_logits = self.pos_branch(h)  # [B, 6]
        neg_logits = self.neg_branch(h)  # [B, 6]
        z_circ = self.circ_branch(h)
        return pos_logits, neg_logits, z_circ


class MultiSlotTokenAttentionModel(nn.Module):
    """
    Multi-Slot Token Attention (K=2 latent emotion slots over sequence tokens h_{1:T}):
      - Two learnable slot queries q_1, q_2 attend over the sequence tokens independently!
      - A text expressing BOTH joy and sadness ("I love you, though it breaks my heart")
        can route positive tokens to Slot 1 and negative tokens to Slot 2!
      - Both slots map into the SAME DualGram/Circular circumplex space!
      - Single-label training aligns mean/primary slot to the label while encouraging slot attention diversity.
      - At inference on mixed emotions, emotion score = max_{k in {1,2}} cos(slot_k, centroid_e)!
    """
    def __init__(self, in_dim: int, emb_dim: int = 256, n_slots: int = 2):
        super().__init__()
        self.n_slots = n_slots
        self.key_proj = nn.Linear(in_dim, emb_dim)
        self.val_proj = nn.Sequential(nn.Linear(in_dim, emb_dim), nn.GELU(), nn.LayerNorm(emb_dim), nn.Linear(emb_dim, emb_dim))
        self.slot_queries = nn.Parameter(torch.randn(n_slots, emb_dim) * 0.1)

    def forward(self, seq_h: torch.Tensor, attn_mask: torch.Tensor):
        # seq_h: [B, T, d], attn_mask: [B, T]
        K = self.key_proj(seq_h)  # [B, T, E]
        V = self.val_proj(seq_h)  # [B, T, E]
        scores = torch.einsum("ke,bte->bkt", self.slot_queries, K) / math.sqrt(K.size(-1))  # [B, K, T]
        mask = (attn_mask == 0).unsqueeze(1)  # [B, 1, T]
        scores = scores.masked_fill(mask, -1e4)
        attn_w = torch.softmax(scores.float(), dim=-1).to(V.dtype)  # [B, K, T]
        slots = torch.einsum("bkt,bte->bke", attn_w, V)  # [B, K, E]
        return slots, attn_w


@torch.no_grad()
def extract_encoder_features(model_name: str, texts: list, device, max_len: int = 96, bs: int = 128):
    tok = AutoTokenizer.from_pretrained(model_name)
    mod = AutoModel.from_pretrained(model_name, torch_dtype=torch.bfloat16).to(device).eval()
    cls_list, seq_list, mask_list = [], [], []
    enc_all = tok(texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
    ids, msk = enc_all["input_ids"], enc_all["attention_mask"]
    for i in range(0, ids.size(0), bs):
        ib = ids[i:i + bs].to(device)
        mb = msk[i:i + bs].to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = mod(input_ids=ib, attention_mask=mb)
            h = out.last_hidden_state
        cls_list.append(h[:, 0].float().cpu())
        seq_list.append(h.to(torch.bfloat16).cpu())
        mask_list.append(mb.cpu())
    del mod
    torch.cuda.empty_cache()
    return torch.cat(cls_list, 0), torch.cat(seq_list, 0), torch.cat(mask_list, 0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_name", type=str, default="intfloat/multilingual-e5-large")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out_dir", type=str, required=True)
    args = p.parse_args()

    set_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()

    present = sorted(ECM12_ANGLES.keys(), key=lambda l: ECM12_ANGLES[l])
    E = len(present)
    l2i = {l: i for i, l in enumerate(present)}
    angles_t = torch.tensor([ECM12_ANGLES[l] for l in present], dtype=torch.float32, device=device)

    data_root = "/mnt/sda/ubuntu/lkx/papers/paper_con5/seed_paper/EmpiricalCircumplexModel/dataset"
    tr_df = pd.read_csv(f"{data_root}/emolit_12labels_train.csv")
    te_df = pd.read_csv(f"{data_root}/emolit_12labels_test.csv")
    mix_samples = load_multilabel_goemotions("/mnt/sda/ubuntu/lkx/papers/paper_con5/data/goemotions", set(present))
    mix_texts = [s[0] for s in mix_samples]
    mix_pairs = [(s[1], s[2]) for s in mix_samples]

    print(f"Extracting frozen {args.model_name} features (Emolit train/test + 420 GoEmotions mixed)...", flush=True)
    Xtr_cls, Htr_seq, Mtr = extract_encoder_features(args.model_name, tr_df["text"].tolist(), device)
    Xte_cls, Hte_seq, Mte = extract_encoder_features(args.model_name, te_df["text"].tolist(), device)
    Xmx_cls, Hmx_seq, Mmx = extract_encoder_features(args.model_name, mix_texts, device)

    ytr_str = tr_df["sentiment"].tolist()
    yte_str = te_df["sentiment"].tolist()
    ytr = torch.tensor([l2i[l] for l in ytr_str], dtype=torch.long)
    in_dim = Xtr_cls.size(1)
    emb_dim = 256

    results = {}

    def eval_single_vec_model(name, Ztr, Zte, Zmx):
        m, _, _ = compute_geometry_metrics(Zte, yte_str, Ztr, ytr_str, angle_map=ECM12_ANGLES, polarity_map=ECM12_POLARITY, seed=args.seed)
        Zte_n = l2_normalize(Zte)
        pca2_vm = eval_vmeasure(PCA(n_components=2, random_state=args.seed).fit_transform(Zte_n), yte_str, n_init=10, seed=args.seed)
        # Cosine similarity to train centroids for mixed emotions
        Ztr_n = l2_normalize(Ztr)
        cents = l2_normalize(np.stack([Ztr_n[np.array(ytr_str) == l].mean(axis=0) for l in present], axis=0))
        mix_scores = l2_normalize(Zmx) @ cents.T
        mix_res = evaluate_score_matrix_on_mixed(mix_scores, mix_pairs, present)
        results[name] = {
            "vm": m["v_measure"], "lp_acc": m["lp_acc"], "cd_r": m["cd_r_off"],
            "ang_r": m["angle_r_off"], "winpol_r": m["within_pol_angle_r"],
            "pca2_vm": pca2_vm, "pr_c": m["pr_centroids"], "conf_cd_r": m["conf_cd_r"],
            "mixed": mix_res,
        }
        adj, orth, opp = mix_res["adjacent_30_60"], mix_res["orthogonal_90_120"], mix_res["opposite_150_180"]
        print(
            f"  [{name:24s}] VM={m['v_measure']:.3f} LP={m['lp_acc']:.3f} CD-r={m['cd_r_off']:+.3f} PCA2={pca2_vm:.3f} | "
            f"MixAdj T2={adj['both_in_top2']:.3f} | MixOrth T2={orth['both_in_top2']:.3f} | "
            f"MixOpp T2={opp['both_in_top2']:.3f} T3={opp['both_in_top3']:.3f} BothPos={opp['both_positive_rate']:.3f} Spur={opp['spurious_top1_rate']:.3f}",
            flush=True,
        )

    # ---- 1-4: Single-Vector Baselines on identical MLP head ----
    for name, obj, alpha in [
        ("1_Single_SINCERE", "sincere", 0.0),
        ("2_Single_CircularCSE", "circular", 1.0),
        ("3_Single_DualGram025", "dual_gram", 0.25),
        ("4_Single_BivarCirc050", "bivariate_circ", 0.50),
    ]:
        set_seed(args.seed)
        net = MLPProjector(in_dim, emb_dim).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
        loader = DataLoader(TensorDataset(Xtr_cls, ytr), batch_size=256, shuffle=True)
        for _ep in range(args.epochs):
            net.train()
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad()
                z = net(xb)
                if obj == "sincere":
                    loss = compute_sincere_loss(z, yb, tau=0.07)
                elif obj == "circular":
                    loss = compute_circular_cse_loss(z, yb, angles_t)
                elif obj == "dual_gram":
                    loss = compute_dual_geometry_loss(z, yb, angles_t, E, alpha=alpha, mode="gram_mix")
                else:
                    loss = compute_dual_geometry_loss(z, yb, angles_t, E, alpha=alpha, mode="bivariate_circ")
                loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            Ztr = net(Xtr_cls.to(device)).cpu().numpy()
            Zte = net(Xte_cls.to(device)).cpu().numpy()
            Zmx = net(Xmx_cls.to(device)).cpu().numpy()
        eval_single_vec_model(name, Ztr, Zte, Zmx)

    # ---- 5: Non-Negative Sparse Dictionary Basis (SAE-like) ----
    # Atoms 0..11 are circumplex-aligned (DualGram alpha=0.35 on D_norm[:12]), while codes a[:, :12] are trained with
    # independent Binary Cross-Entropy (no softmax competition!) + L1 sparsity + reconstruction!
    set_seed(args.seed)
    sae = NonNegSparseEmotionModel(in_dim, emb_dim=emb_dim, n_atoms=48, topk=6).to(device)
    opt = torch.optim.AdamW(sae.parameters(), lr=1e-3, weight_decay=1e-4)
    loader = DataLoader(TensorDataset(Xtr_cls, ytr), batch_size=256, shuffle=True)
    eye12 = torch.arange(E, device=device)
    for _ep in range(args.epochs):
        sae.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            a_sp, a_raw, z_rec, D_norm, x_hat = sae(xb)
            # Independent non-competing BCE on the 12 semantic atoms (positive weight = 4.0 to avoid all-zero collapse)
            y_oh = F.one_hot(yb, num_classes=E).float()
            # Use pre-ReLU logits for BCE, ReLU sparse activations for composition!
            pre_12 = sae.encoder(xb)[:, :E]
            loss_bce = F.binary_cross_entropy_with_logits(pre_12, y_oh, pos_weight=torch.full((E,), 4.0, device=device))
            # Circumplex alignment on the reconstructed embedding z_rec AND on dictionary atoms D_norm[:12]
            loss_geom = compute_dual_geometry_loss(z_rec, yb, angles_t, E, alpha=0.35, mode="gram_mix")
            loss_atom = compute_circular_cse_loss(D_norm[:E], eye12, angles_t)
            loss_rec = F.mse_loss(x_hat, xb)
            loss_l1 = a_raw[:, E:].mean() * 0.05
            loss = loss_bce + 1.5 * loss_geom + 0.5 * loss_atom + 0.5 * loss_rec + loss_l1
            loss.backward(); opt.step()
    sae.eval()
    with torch.no_grad():
        _, _, Ztr_sae, _, _ = sae(Xtr_cls.to(device))
        _, _, Zte_sae, _, _ = sae(Xte_cls.to(device))
        a_mx_sp, a_mx_raw, Zmx_sae, _, _ = sae(Xmx_cls.to(device))
        pre_mx_12 = sae.encoder(Xmx_cls.to(device))[:, :E]
    # Evaluate BOTH the continuous circumplex embedding AND the sparse non-negative atom readout on mixed emotions!
    Ztr_np, Zte_np = Ztr_sae.cpu().numpy(), Zte_sae.cpu().numpy()
    m_sae, _, _ = compute_geometry_metrics(Zte_np, yte_str, Ztr_np, ytr_str, angle_map=ECM12_ANGLES, polarity_map=ECM12_POLARITY, seed=args.seed)
    pca2_sae = eval_vmeasure(PCA(n_components=2, random_state=args.seed).fit_transform(l2_normalize(Zte_np)), yte_str, n_init=10, seed=args.seed)
    # Sparse non-negative atom activation scores on mixed emotions (pre-ReLU > 0 <=> activated atom!)
    sae_atom_scores = a_mx_raw[:, :E].cpu().numpy()
    # For both_positive_rate, >0.5 means strongly active atom; let's center around 0 using pre_mx_12 for exact positive/negative threshold
    sae_pre_scores = pre_mx_12.cpu().numpy()
    mix_sae = evaluate_score_matrix_on_mixed(sae_pre_scores, mix_pairs, present)
    results["5_NonNeg_SparseBasis"] = {
        "vm": m_sae["v_measure"], "lp_acc": m_sae["lp_acc"], "cd_r": m_sae["cd_r_off"],
        "ang_r": m_sae["angle_r_off"], "winpol_r": m_sae["within_pol_angle_r"],
        "pca2_vm": pca2_sae, "pr_c": m_sae["pr_centroids"], "conf_cd_r": m_sae["conf_cd_r"],
        "mixed": mix_sae,
    }
    adj, orth, opp = mix_sae["adjacent_30_60"], mix_sae["orthogonal_90_120"], mix_sae["opposite_150_180"]
    print(
        f"  [{'5_NonNeg_SparseBasis':24s}] VM={m_sae['v_measure']:.3f} LP={m_sae['lp_acc']:.3f} CD-r={m_sae['cd_r_off']:+.3f} PCA2={pca2_sae:.3f} | "
        f"MixAdj T2={adj['both_in_top2']:.3f} | MixOrth T2={orth['both_in_top2']:.3f} | "
        f"MixOpp T2={opp['both_in_top2']:.3f} T3={opp['both_in_top3']:.3f} BothPos={opp['both_positive_rate']:.3f} Spur={opp['spurious_top1_rate']:.3f}",
        flush=True,
    )

    # ---- 6: Factorized Dual-Channel Evaluative Space (Cacioppo-Berntson Pos/Neg Channels + Circumplex!) ----
    pos_group = ["love", "joy", "excitement", "surprise", "relief", "trust"]
    neg_group = ["anger", "fear", "disgust", "sadness", "boredom", "calmness"]
    pos_idx_in_12 = [l2i[l] for l in pos_group]
    neg_idx_in_12 = [l2i[l] for l in neg_group]
    set_seed(args.seed)
    fdc = FactorizedDualChannelModel(in_dim, emb_dim=emb_dim, n_classes=E).to(device)
    opt = torch.optim.AdamW(fdc.parameters(), lr=1e-3, weight_decay=1e-4)
    loader = DataLoader(TensorDataset(Xtr_cls, ytr), batch_size=256, shuffle=True)
    for _ep in range(args.epochs):
        fdc.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            plg, nlg, zc = fdc(xb)
            y_oh = F.one_hot(yb, num_classes=E).float()
            loss_p = F.binary_cross_entropy_with_logits(plg, y_oh[:, pos_idx_in_12], pos_weight=torch.full((6,), 4.0, device=device))
            loss_n = F.binary_cross_entropy_with_logits(nlg, y_oh[:, neg_idx_in_12], pos_weight=torch.full((6,), 4.0, device=device))
            loss_g = compute_dual_geometry_loss(zc, yb, angles_t, E, alpha=0.35, mode="gram_mix")
            loss = loss_p + loss_n + 2.0 * loss_g
            loss.backward(); opt.step()
    fdc.eval()
    with torch.no_grad():
        _, _, Ztr_f = fdc(Xtr_cls.to(device))
        _, _, Zte_f = fdc(Xte_cls.to(device))
        plg_mx, nlg_mx, _ = fdc(Xmx_cls.to(device))
    scores_fdc = np.zeros((len(mix_pairs), E), dtype=np.float64)
    scores_fdc[:, pos_idx_in_12] = plg_mx.cpu().numpy()
    scores_fdc[:, neg_idx_in_12] = nlg_mx.cpu().numpy()
    Ztr_np, Zte_np = Ztr_f.cpu().numpy(), Zte_f.cpu().numpy()
    m_f, _, _ = compute_geometry_metrics(Zte_np, yte_str, Ztr_np, ytr_str, angle_map=ECM12_ANGLES, polarity_map=ECM12_POLARITY, seed=args.seed)
    pca2_f = eval_vmeasure(PCA(n_components=2, random_state=args.seed).fit_transform(l2_normalize(Zte_np)), yte_str, n_init=10, seed=args.seed)
    mix_f = evaluate_score_matrix_on_mixed(scores_fdc, mix_pairs, present)
    results["6_Factorized_DualChannel"] = {
        "vm": m_f["v_measure"], "lp_acc": m_f["lp_acc"], "cd_r": m_f["cd_r_off"],
        "ang_r": m_f["angle_r_off"], "winpol_r": m_f["within_pol_angle_r"],
        "pca2_vm": pca2_f, "pr_c": m_f["pr_centroids"], "conf_cd_r": m_f["conf_cd_r"],
        "mixed": mix_f,
    }
    adj, orth, opp = mix_f["adjacent_30_60"], mix_f["orthogonal_90_120"], mix_f["opposite_150_180"]
    print(
        f"  [{'6_Factorized_DualChannel':24s}] VM={m_f['v_measure']:.3f} LP={m_f['lp_acc']:.3f} CD-r={m_f['cd_r_off']:+.3f} PCA2={pca2_f:.3f} | "
        f"MixAdj T2={adj['both_in_top2']:.3f} | MixOrth T2={orth['both_in_top2']:.3f} | "
        f"MixOpp T2={opp['both_in_top2']:.3f} T3={opp['both_in_top3']:.3f} BothPos={opp['both_positive_rate']:.3f} Spur={opp['spurious_top1_rate']:.3f}",
        flush=True,
    )

    # ---- 7: Multi-Slot Token Attention (K=2 slots into the EXACT SAME CircularCSE or DualGram space!) ----
    for slot_name, geom_mode, g_alpha in [
        ("7a_MultiSlot2_Circular", "circular", 1.0),
        ("7b_MultiSlot2_Dual035", "dual_gram", 0.35),
    ]:
        set_seed(args.seed)
        ms = MultiSlotTokenAttentionModel(in_dim, emb_dim=emb_dim, n_slots=2).to(device)
        opt = torch.optim.AdamW(ms.parameters(), lr=1e-3, weight_decay=1e-4)
        loader = DataLoader(TensorDataset(Htr_seq, Mtr, ytr), batch_size=128, shuffle=True)
        for _ep in range(20):
            ms.train()
            for hb, mb, yb in loader:
                hb, mb, yb = hb.to(device).float(), mb.to(device), yb.to(device)
                opt.zero_grad()
                slots, attn_w = ms(hb, mb)  # slots: [B, 2, E], attn_w: [B, 2, T]
                # Pool slots mean for single-label alignment, AND apply loss to each slot + attention diversity so slots attend different spans!
                s0, s1 = slots[:, 0, :], slots[:, 1, :]
                s_avg = 0.5 * (s0 + s1)
                if geom_mode == "circular":
                    l_main = compute_circular_cse_loss(s_avg, yb, angles_t)
                    l_s0 = compute_circular_cse_loss(s0, yb, angles_t)
                    l_s1 = compute_circular_cse_loss(s1, yb, angles_t)
                else:
                    l_main = compute_dual_geometry_loss(s_avg, yb, angles_t, E, alpha=g_alpha, mode="gram_mix")
                    l_s0 = compute_dual_geometry_loss(s0, yb, angles_t, E, alpha=g_alpha, mode="gram_mix")
                    l_s1 = compute_dual_geometry_loss(s1, yb, angles_t, E, alpha=g_alpha, mode="gram_mix")
                # Encourage the 2 slots to attend to DISTINCT non-overlapping token spans (e.g., clause 1 vs clause 2!)
                w0, w1 = attn_w[:, 0, :], attn_w[:, 1, :]
                overlap = (w0 * w1).sum(dim=-1).mean()
                loss = l_main + 0.5 * (l_s0 + l_s1) + 0.05 * overlap
                loss.backward(); opt.step()
        ms.eval()
        @torch.no_grad()
        def run_slots(H_s, M_s):
            s_out = []
            for i in range(0, H_s.size(0), 256):
                sl, _ = ms(H_s[i:i + 256].to(device).float(), M_s[i:i + 256].to(device))
                s_out.append(sl.cpu().numpy())
            return np.concatenate(s_out, 0)  # [N, 2, E]
        Str = run_slots(Htr_seq, Mtr)
        Ste = run_slots(Hte_seq, Mte)
        Smx = run_slots(Hmx_seq, Mmx)
        Ztr_ms = Str.mean(axis=1)
        Zte_ms = Ste.mean(axis=1)
        m_ms, _, _ = compute_geometry_metrics(Zte_ms, yte_str, Ztr_ms, ytr_str, angle_map=ECM12_ANGLES, polarity_map=ECM12_POLARITY, seed=args.seed)
        pca2_ms = eval_vmeasure(PCA(n_components=2, random_state=args.seed).fit_transform(l2_normalize(Zte_ms)), yte_str, n_init=10, seed=args.seed)
        # Max-over-slots cosine similarity to single-label centroids!
        cents = l2_normalize(np.stack([l2_normalize(Ztr_ms)[np.array(ytr_str) == l].mean(axis=0) for l in present], axis=0))
        sim0 = l2_normalize(Smx[:, 0, :]) @ cents.T
        sim1 = l2_normalize(Smx[:, 1, :]) @ cents.T
        max_slot_scores = np.maximum(sim0, sim1)
        mix_ms = evaluate_score_matrix_on_mixed(max_slot_scores, mix_pairs, present)
        results[slot_name] = {
            "vm": m_ms["v_measure"], "lp_acc": m_ms["lp_acc"], "cd_r": m_ms["cd_r_off"],
            "ang_r": m_ms["angle_r_off"], "winpol_r": m_ms["within_pol_angle_r"],
            "pca2_vm": pca2_ms, "pr_c": m_ms["pr_centroids"], "conf_cd_r": m_ms["conf_cd_r"],
            "mixed": mix_ms,
        }
        adj, orth, opp = mix_ms["adjacent_30_60"], mix_ms["orthogonal_90_120"], mix_ms["opposite_150_180"]
        print(
            f"  [{slot_name:24s}] VM={m_ms['v_measure']:.3f} LP={m_ms['lp_acc']:.3f} CD-r={m_ms['cd_r_off']:+.3f} PCA2={pca2_ms:.3f} | "
            f"MixAdj T2={adj['both_in_top2']:.3f} | MixOrth T2={orth['both_in_top2']:.3f} | "
            f"MixOpp T2={opp['both_in_top2']:.3f} T3={opp['both_in_top3']:.3f} BothPos={opp['both_positive_rate']:.3f} Spur={opp['spurious_top1_rate']:.3f}",
            flush=True,
        )

    out_path = os.path.join(args.out_dir, "exp11_multivector_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved Exp 11 results to {out_path} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
