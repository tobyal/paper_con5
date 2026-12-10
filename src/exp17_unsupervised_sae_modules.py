"""
Exp 17 (Round 5, Main Focus A6, A8 + D):
True Unsupervised Overcomplete Top-K Sparse Autoencoder (SAE) & Causal Semantic Modules
on Qwen2.5-3B-Instruct (L30), inspired by Storks et al. (ACL 2026, SAE-Semantic-Modules).

Strictly fixes Round-4 audit points:
  - SAE is trained 100% UNSUPERVISED (pure L2 reconstruction + AuxK dead-latent revival,
    ZERO emotion labels!) on ~10,000 diverse texts (neutral Reddit + Emolit + GoEmotions).
  - d_in = 2048 -> d_sae = 8192 (4x overcomplete), exact Top-K (K = 32) non-negative latents.
  - Semantic Module Discovery on Discovery Split (Emolit train) after filtering dense neutral features (>25% firing).
  - Independent Validation on Held-Out Split (Emolit test + Per-Rater GoEmotions Coexistence vs Disagreement vs Neutral):
      * Do opposite emotions have disjoint SAE modules whose decoder vectors STILL align with the circumplex?
      * Do BOTH opposite modules simultaneously co-activate (>0) on True Within-Rater Opposite Mixed Emotions
        while staying silent on Unanimous Neutral?
  - Causal Module Validation:
      * Selective Causal Ablation of 16-feature emotion module (0.2% of latents) vs. 16 random active features.
      * Causal Compositional Bittersweet Steering (6 opposite pairs):
        Primal Sum vs. Orthogonal-Residual Sum vs. Dual W_U Sum vs. Unsupervised SAE Module Sum,
        evaluated on next-token dual probabilities + independent mE5 free-text generation (raw & keyword-masked)!
"""
import json, os, re, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from scipy.stats import pearsonr

from metrics import ECM12_ANGLES, ECM12_POLARITY, angle_diff_deg, polarity_dist, l2_normalize
from exp15_llm_native_mixed_sparse import eval_mixed_scores
from exp16_per_rater_mixed_leace import CONTRAST_TRIPLETS
from exp13_primal_dual_generation import NARRATIVE_PROMPTS, mask_emotion_words, compute_lexical_stats


class TopKSAE(nn.Module):
    """True Unsupervised Overcomplete Top-K Sparse Autoencoder (Gao et al. 2024 / Storks et al. 2026)."""
    def __init__(self, d_in: int, d_sae: int = 8192, k: int = 32):
        super().__init__()
        self.d_in = d_in
        self.d_sae = d_sae
        self.k = k
        self.b_dec = nn.Parameter(torch.zeros(d_in))
        self.W_enc = nn.Linear(d_in, d_sae, bias=True)
        self.W_dec = nn.Parameter(torch.randn(d_in, d_sae) * 0.02)
        with torch.no_grad():
            self.W_dec.data = F.normalize(self.W_dec.data, dim=0)
            self.W_enc.weight.data.copy_(self.W_dec.data.T)
            self.W_enc.bias.data.zero_()

    @torch.no_grad()
    def normalize_decoder(self):
        self.W_dec.data = F.normalize(self.W_dec.data, dim=0)

    def encode(self, x):
        pre = F.relu(self.W_enc(x - self.b_dec))  # [B, d_sae] >= 0
        topv, topi = torch.topk(pre, k=self.k, dim=-1)
        z = torch.zeros_like(pre)
        z.scatter_(1, topi, topv)
        return z, pre

    def decode(self, z):
        return z @ self.W_dec.T + self.b_dec

    def forward(self, x):
        z, pre = self.encode(x)
        x_hat = self.decode(z)
        return x_hat, z, pre


def train_unsupervised_sae(X_train_np: np.ndarray, X_val_np: np.ndarray, device: torch.device, d_sae=8192, k=32, epochs=35):
    """Train 100% unsupervised Top-K SAE with AuxK dead-latent loss."""
    torch.manual_seed(42)
    X_mean = X_train_np.mean(axis=0, keepdims=True)
    # Standardize RMS norm to ~1 for clean optimization
    rms = float(np.sqrt(np.mean((X_train_np - X_mean) ** 2))) + 1e-8
    X_tr = torch.tensor((X_train_np - X_mean) / rms, dtype=torch.float32)
    X_va = torch.tensor((X_val_np - X_mean) / rms, dtype=torch.float32)

    sae = TopKSAE(X_tr.shape[1], d_sae=d_sae, k=k).to(device)
    opt = torch.optim.AdamW(sae.parameters(), lr=1e-3, weight_decay=0.0)
    loader = DataLoader(TensorDataset(X_tr), batch_size=256, shuffle=True)

    fired_counts = torch.zeros(d_sae, device=device)
    for ep in range(epochs):
        sae.train()
        fired_counts.zero_()
        for (xb,) in loader:
            xb = xb.to(device)
            opt.zero_grad()
            x_hat, z, pre = sae(xb)
            mse = F.mse_loss(x_hat, xb)
            # AuxK revival loss on dead features (not fired in current epoch yet)
            fired_counts += (z > 0).float().sum(dim=0).detach()
            dead_mask = (fired_counts == 0).float()
            aux_loss = 0.0
            if dead_mask.sum() > 0:
                res = (xb - x_hat).detach()
                pre_dead = pre * dead_mask[None, :]
                k_aux = min(128, int(dead_mask.sum().item()))
                if k_aux > 0:
                    tv, ti = torch.topk(pre_dead, k=k_aux, dim=-1)
                    z_aux = torch.zeros_like(pre_dead).scatter_(1, ti, tv)
                    aux_hat = z_aux @ sae.W_dec.T
                    aux_loss = F.mse_loss(aux_hat, res)
            loss = mse + 0.03 * aux_loss
            loss.backward()
            opt.step()
            sae.normalize_decoder()

    sae.eval()
    with torch.no_grad():
        va_d = X_va.to(device)
        xh, zv, _ = sae(va_d)
        mse_v = float(F.mse_loss(xh, va_d).item())
        tot_var = float(va_d.var().item())
        r2 = 1.0 - mse_v / (tot_var + 1e-12)
        cos_v = float(F.cosine_similarity(xh, va_d, dim=-1).mean().item())
        alive_frac = float(((zv > 0).sum(dim=0) > 0).float().mean().item())
        l0_mean = float((zv > 0).float().sum(dim=-1).mean().item())
    stats = {"val_r2": r2, "val_cos": cos_v, "val_l0": l0_mean, "alive_frac_val": alive_frac, "d_sae": d_sae, "k": k}
    print(f"  [Unsupervised TopK-SAE] d_sae={d_sae}, K={k} | Val R²={r2:.4f}, cos={cos_v:.4f}, L0={l0_mean:.1f}, alive_val={alive_frac:.3f}", flush=True)
    return sae, X_mean[0], rms, stats


def main():
    out_dir = "/mnt/sda/ubuntu/lkx/papers/paper_con5/experiments/exp17_unsupervised_sae_modules"
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()

    present = sorted(ECM12_ANGLES.keys(), key=lambda l: ECM12_ANGLES[l])
    E = len(present)
    l2i = {l: i for i, l in enumerate(present)}
    cd_mat = np.zeros((E, E))
    for i, li in enumerate(present):
        for j, lj in enumerate(present):
            cd_mat[i, j] = polarity_dist(ECM12_POLARITY[li], ECM12_POLARITY[lj]) + angle_diff_deg(ECM12_ANGLES[li], ECM12_ANGLES[lj]) / 30.0
    iu = np.triu_indices(E, k=1)

    data_root = "/mnt/sda/ubuntu/lkx/papers/paper_con5/seed_paper/EmpiricalCircumplexModel/dataset"
    tr_df = pd.read_csv(f"{data_root}/emolit_12labels_train.csv")   # 6000
    te_df = pd.read_csv(f"{data_root}/emolit_12labels_test.csv")    # 1200
    curated = json.load(open("/mnt/sda/ubuntu/lkx/papers/paper_con5/data/goemotions_raw/per_rater_curated.json"))

    model_name = "Qwen/Qwen2.5-3B-Instruct"
    focus_layer = 30
    print(f"Loading {model_name} (L{focus_layer}) for Exp 17 Unsupervised SAE...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16).to(device).eval()
    token_ids = [tok.encode(" " + l, add_special_tokens=False)[0] for l in present]
    id_t = torch.tensor(token_ids, dtype=torch.long, device=device)
    W_U = model.lm_head.weight[id_t].detach().float().cpu().numpy()
    W_dual = l2_normalize(W_U - W_U.mean(axis=0, keepdims=True))

    def fmt(txts):
        return [f'Text: "{t}"\nThe primary emotion expressed in this text is' for t in txts]

    @torch.no_grad()
    def extract_L30(txts, bs=48):
        prompts = fmt(txts)
        hs, lgs = [], []
        for i in range(0, len(prompts), bs):
            enc = tok(prompts[i:i + bs], padding=True, truncation=True, max_length=160, return_tensors="pt").to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(**enc, output_hidden_states=True)
            hs.append(out.hidden_states[focus_layer][:, -1, :].float().cpu().numpy())
            lgs.append(F.log_softmax(out.logits[:, -1, :].float(), dim=-1)[:, token_ids].cpu().numpy())
        return np.concatenate(hs, 0), np.concatenate(lgs, 0)

    # ---------- 1. Extract Unlabeled Corpus for Unsupervised SAE (~10,800 diverse texts!) ----------
    rng = np.random.RandomState(42)
    neu_all = [r["text"] for r in curated["unanimous_neutral"]]
    rng.shuffle(neu_all)
    neu_train = neu_all[:3000]       # for unsupervised SAE training
    neu_val = neu_all[3000:3200]     # for neutral firing-rate filtering & evaluation!
    unc_train = [r["text"] for r in curated["emo_vs_neutral_uncertain"][:1800]]
    sgl_go = [r["text"] for r in curated["unanimous_single_ecm"][:180]]

    # Per-rater mixed emotion evaluation sets (NEVER seen during SAE training!)
    co_adj = [r for r in curated["within_rater_coexist"] if r["group"] == "adjacent_30_60"][:180]
    co_orth = [r for r in curated["within_rater_coexist"] if r["group"] == "orthogonal_90_120"][:150]
    co_opp = [r for r in curated["within_rater_coexist"] if r["group"] == "opposite_150_180"]  # 159
    dis_opp = [r for r in curated["inter_rater_disagree_relaxed"] if r["group"] == "opposite_150_180"]  # 20
    ctrl_opp_txts = [t[2] for t in CONTRAST_TRIPLETS]
    ctrl_opp_pairs = [(l2i[t[0]], l2i[t[1]]) for t in CONTRAST_TRIPLETS]

    print("Extracting L30 activations for unsupervised SAE training & held-out evaluation...", flush=True)
    H_emolit_tr, _ = extract_L30(tr_df["text"].tolist())             # 6000
    H_neu_tr, _ = extract_L30(neu_train)                             # 3000
    H_unc_tr, _ = extract_L30(unc_train)                             # 1800
    H_emolit_te, lg_te = extract_L30(te_df["text"].tolist())         # 1200
    H_neu_val, _ = extract_L30(neu_val)                              # 200
    H_co_all, lg_co = extract_L30([r["text"] for r in co_adj + co_orth + co_opp])
    H_dis_opp, lg_dis = extract_L30([r["text"] for r in dis_opp])
    H_ctrl_opp, lg_ctrl = extract_L30(ctrl_opp_txts)

    X_sae_train = np.concatenate([H_emolit_tr, H_neu_tr, H_unc_tr], axis=0)  # 10,800 unlabeled vectors!
    sae, x_mean, rms, sae_stats = train_unsupervised_sae(X_sae_train, H_emolit_te, device, d_sae=8192, k=32, epochs=35)

    @torch.no_grad()
    def sae_encode_np(X_np):
        Xt = torch.tensor((X_np - x_mean) / rms, dtype=torch.float32)
        outs = []
        for i in range(0, len(Xt), 512):
            z, _ = sae.encode(Xt[i:i + 512].to(device))
            outs.append(z.cpu().numpy())
        return np.concatenate(outs, 0)

    Z_tr = sae_encode_np(H_emolit_tr)   # [6000, 8192]
    Z_te = sae_encode_np(H_emolit_te)   # [1200, 8192]
    Z_neu = sae_encode_np(H_neu_val)    # [200, 8192]
    Z_co = sae_encode_np(H_co_all)
    Z_dis = sae_encode_np(H_dis_opp)
    Z_ctrl = sae_encode_np(H_ctrl_opp)

    # ---------- 2. Coactivation Semantic Module Discovery (Discovery Split = Emolit Train ONLY!) ----------
    print("\n=== Part 2: Unsupervised SAE Semantic Module Discovery (Filter Dense Neutral >25%) ===", flush=True)
    y_tr_idx = np.array([l2i[y] for y in tr_df["sentiment"].tolist()])
    y_te_idx = np.array([l2i[y] for y in te_df["sentiment"].tolist()])

    neu_fire_rate = (Z_neu > 0).mean(axis=0)  # [8192]
    sparse_mask = neu_fire_rate <= 0.25       # Filter out dense context-independent features (Storks et al. 2026)
    n_filtered = int((~sparse_mask).sum())

    # Mean activation & firing rate per emotion on Emolit Train
    class_mean_act = np.stack([Z_tr[y_tr_idx == i].mean(axis=0) for i in range(E)], axis=0)  # [12, 8192]
    class_fire = np.stack([(Z_tr[y_tr_idx == i] > 0).mean(axis=0) for i in range(E)], axis=0)
    # Specificity score for feature j on emotion e: mean_act[e, j] - mean_{e' != e} mean_act[e', j], masked by sparse_mask!
    modules = {}  # e_idx -> list of top 16 selective feature indices
    module_weights = {}
    W_dec_np = sae.W_dec.detach().float().cpu().numpy()  # [2048, 8192]
    mod_dec_vecs = np.zeros((E, W_dec_np.shape[0]), dtype=np.float64)

    for i in range(E):
        others = np.delete(class_mean_act, i, axis=0).mean(axis=0)
        spec = (class_mean_act[i] - others) * sparse_mask
        top_feats = np.argsort(-spec)[:16]
        # Keep only strictly positive specificity features
        top_feats = [int(f) for f in top_feats if spec[f] > 1e-4]
        modules[i] = top_feats
        w_f = np.array([max(class_mean_act[i, f], 1e-6) for f in top_feats], dtype=np.float64)
        w_f /= (w_f.sum() + 1e-12)
        module_weights[i] = w_f
        mod_dec_vecs[i] = (W_dec_np[:, top_feats] @ w_f) if len(top_feats) > 0 else np.zeros(W_dec_np.shape[0])

    # Measure Module Overlap (Jaccard) for Adjacent vs Orthogonal vs Opposite emotions!
    jacc_adj, jacc_orth, jacc_opp = [], [], []
    for i in range(E):
        for j in range(i + 1, E):
            si, sj = set(modules[i]), set(modules[j])
            jac = len(si & sj) / max(len(si | sj), 1)
            d_ang = angle_diff_deg(ECM12_ANGLES[present[i]], ECM12_ANGLES[present[j]])
            if d_ang <= 60:
                jacc_adj.append(jac)
            elif d_ang <= 120:
                jacc_orth.append(jac)
            else:
                jacc_opp.append(jac)

    # Circumplex alignment of the unsupervised SAE module decoder vectors!
    mod_dec_n = l2_normalize(mod_dec_vecs - mod_dec_vecs.mean(axis=0, keepdims=True))
    mod_sim = mod_dec_n @ mod_dec_n.T
    mod_cd_r = float(-pearsonr(cd_mat[iu], mod_sim[iu])[0])

    print(f"  Filtered {n_filtered} dense neutral features; module sizes = {[len(modules[i]) for i in range(E)]}", flush=True)
    print(f"  Module Feature Overlap (Jaccard): Adj={np.mean(jacc_adj):.3f}, Orth={np.mean(jacc_orth):.3f}, Opp={np.mean(jacc_opp):.3f}", flush=True)
    print(f"  Unsupervised SAE Module Decoder Circumplex CD-r = {mod_cd_r:+.3f}!", flush=True)

    # ---------- 3. Zero-Shot Held-Out & Per-Rater Mixed-Emotion Module Coactivation ----------
    print("\n=== Part 3: Held-Out Single & Per-Rater Mixed-Emotion SAE Module Coactivation ===", flush=True)
    def score_modules(Z_mat):
        # For each emotion e, sum weighted non-negative activations of its 16 module features!
        S = np.zeros((len(Z_mat), E), dtype=np.float64)
        for i in range(E):
            if modules[i]:
                S[:, i] = Z_mat[:, modules[i]] @ module_weights[i]
        return S

    S_te_mod = score_modules(Z_te)
    S_neu_mod = score_modules(Z_neu)
    S_co_mod = score_modules(Z_co)
    S_dis_mod = score_modules(Z_dis)
    S_ctrl_mod = score_modules(Z_ctrl)

    sae_single_acc = float(np.mean(np.argmax(S_te_mod, axis=1) == y_te_idx))
    sae_single_mean_act = float(np.mean([S_te_mod[i, y_te_idx[i]] for i in range(len(y_te_idx))]))
    sae_neu_max_act = float(np.mean(S_neu_mod.max(axis=1)))
    sae_neu_mean_act = float(np.mean(S_neu_mod))

    co_all = co_adj + co_orth + co_opp
    co_pairs = [(l2i[r["e1"]], l2i[r["e2"]]) for r in co_all]
    co_grps = [r["group"] for r in co_all]
    dis_pairs = [(l2i[r["e1"]], l2i[r["e2"]]) for r in dis_opp]
    dis_grps = ["opposite_150_180"] * len(dis_opp)
    ctrl_grps = ["opposite_150_180"] * len(ctrl_opp_pairs)

    mod_co_eval = eval_mixed_scores(S_co_mod, co_pairs, co_grps, present)
    mod_dis_eval = eval_mixed_scores(S_dis_mod, dis_pairs, dis_grps, present)
    mod_ctrl_eval = eval_mixed_scores(S_ctrl_mod, ctrl_opp_pairs, ctrl_grps, present)

    # Compare fair centroid cosine on exact same H_co_all for reference
    mu_tr = H_emolit_tr.mean(axis=0)
    C_tr = np.stack([(H_emolit_tr - mu_tr)[y_tr_idx == i].mean(axis=0) for i in range(E)], axis=0)
    pca2 = PCA(n_components=2, random_state=42).fit(C_tr)
    U2 = pca2.components_
    cos_co_eval = eval_mixed_scores(l2_normalize(H_co_all - mu_tr) @ l2_normalize(C_tr).T, co_pairs, co_grps, present)
    wu_co_eval = eval_mixed_scores(lg_co - lg_co.mean(axis=1, keepdims=True), co_pairs, co_grps, present)

    # Check exact coactivation rate (>0) on Opposite Coexistence vs Neutral baseline!
    opp_idxs = [i for i, g in enumerate(co_grps) if g == "opposite_150_180"]
    opp_both_fire = float(np.mean([S_co_mod[i, co_pairs[i][0]] > 0 and S_co_mod[i, co_pairs[i][1]] > 0 for i in opp_idxs]))
    neu_rand_pair_both_fire = float(np.mean([S_neu_mod[i, (i % 6)] > 0 and S_neu_mod[i, (i % 6) + 6] > 0 for i in range(len(S_neu_mod))]))

    print(f"  Held-out Emolit-12 Single Acc (100% Unsupervised SAE Modules) = {sae_single_acc:.3f} | Mean Target Act={sae_single_mean_act:.3f} vs Neutral Mean={sae_neu_mean_act:.3f}", flush=True)
    print(f"  Opposite Module Coactivation (>0): Within-Rater Opp = {opp_both_fire:.3f} vs Neutral Opposite-Pair Baseline = {neu_rand_pair_both_fire:.3f}", flush=True)
    print(
        f"  Within-Rater Opp (n=159): SAE-Mod(T2={mod_co_eval['opposite_150_180']['both_in_top2']:.3f}, T3={mod_co_eval['opposite_150_180']['both_in_top3']:.3f}, Spur={mod_co_eval['opposite_150_180']['spurious_top1_rate']:.3f}) "
        f"| FullCos(T2={cos_co_eval['opposite_150_180']['both_in_top2']:.3f}) | W_U(T2={wu_co_eval['opposite_150_180']['both_in_top2']:.3f})",
        flush=True,
    )
    print(
        f"  Inter-Rater Disagree Opp (n=20): SAE-Mod(T2={mod_dis_eval['opposite_150_180']['both_in_top2']:.3f}, T3={mod_dis_eval['opposite_150_180']['both_in_top3']:.3f}, BothPos={mod_dis_eval['opposite_150_180']['both_positive_rate']:.3f}) "
        f"| CtrlOpp(n=12): SAE-Mod(T2={mod_ctrl_eval['opposite_150_180']['both_in_top2']:.3f}, T3={mod_ctrl_eval['opposite_150_180']['both_in_top3']:.3f})",
        flush=True,
    )

    # ---------- 4A. Selective Causal Module Ablation Inside L30 Forward Pass ----------
    print("\n=== Part 4A: Selective Causal Module Ablation (Zero 16/8192 = 0.2% Latents at L30) ===", flush=True)
    x_mean_t = torch.tensor(x_mean, dtype=torch.float32, device=device)
    block_mod = model.model.layers[focus_layer - 1]
    te_sub = pd.concat([te_df[te_df["sentiment"] == l].sample(n=20, random_state=42) for l in present], ignore_index=True)
    te_sub_prompts = fmt(te_sub["text"].tolist())
    te_sub_y = np.array([l2i[y] for y in te_sub["sentiment"].tolist()])

    @torch.no_grad()
    def eval_sae_ablation(ablate_feat_ids=None):
        def hk(_m, _inp, out):
            h = (out[0] if isinstance(out, tuple) else out).clone()
            hl = h[:, -1, :].float()
            x_norm = (hl - x_mean_t) / rms
            x_hat, z, _ = sae(x_norm)
            err = x_norm - x_hat  # exact SAE residual pass-through so unablated == exact intact model!
            if ablate_feat_ids is not None and len(ablate_feat_ids) > 0:
                z_abl = z.clone()
                z_abl[:, ablate_feat_ids] = 0.0
                x_new = sae.decode(z_abl) + err
            else:
                x_new = x_hat + err
            h[:, -1, :] = (x_new * rms + x_mean_t).to(h.dtype)
            return (h,) + out[1:] if isinstance(out, tuple) else h

        hd = block_mod.register_forward_hook(hk)
        lgs = []
        try:
            for i in range(0, len(te_sub_prompts), 40):
                enc = tok(te_sub_prompts[i:i + 40], padding=True, truncation=True, max_length=160, return_tensors="pt").to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lg = model(**enc).logits[:, -1, :].float()
                lgs.append(F.log_softmax(lg, dim=-1)[:, token_ids].cpu().numpy())
            return np.concatenate(lgs, 0)
        finally:
            hd.remove()

    base_lp_sub = eval_sae_ablation(None)
    # Ablate each of 6 representative emotion modules + random 16 active feature control
    active_pool = np.flatnonzero((Z_te > 0).mean(axis=0) > 0.005)
    rand16_feats = rng.choice(active_pool, size=16, replace=False).tolist()
    ablation_summary = {}
    target_drops, other_drops, adj_drops, opp_drops = [], [], [], []
    for e_name in ["joy", "sadness", "anger", "fear", "love", "calmness"]:
        ei = l2i[e_name]
        lp_ab = eval_sae_ablation(modules[ei])
        dlp = lp_ab - base_lp_sub  # [240, 12]
        # Target drop on texts of emotion ei, for output token ei!
        t_drop = float(dlp[te_sub_y == ei, ei].mean())
        # Non-target drop on texts of OTHER emotions j != ei, for their own true token j!
        o_drops = [float(dlp[te_sub_y == j, j].mean()) for j in range(E) if j != ei]
        a_drops = [float(dlp[te_sub_y == j, j].mean()) for j in range(E) if j != ei and angle_diff_deg(ECM12_ANGLES[present[ei]], ECM12_ANGLES[present[j]]) <= 60]
        p_drops = [float(dlp[te_sub_y == j, j].mean()) for j in range(E) if j != ei and angle_diff_deg(ECM12_ANGLES[present[ei]], ECM12_ANGLES[present[j]]) >= 150]
        target_drops.append(t_drop); other_drops.append(np.mean(o_drops))
        adj_drops.append(np.mean(a_drops)); opp_drops.append(np.mean(p_drops))
        ablation_summary[e_name] = {
            "target_logp_drop": t_drop,
            "other_mean_drop": float(np.mean(o_drops)),
            "adj_mean_drop": float(np.mean(a_drops)),
            "opp_mean_drop": float(np.mean(p_drops)),
        }
        print(f"  [Abl Mod({e_name:8s}) 16f] Target ΔlogP={t_drop:+.3f} | Other={np.mean(o_drops):+.3f} (Adj={np.mean(a_drops):+.3f}, Opp={np.mean(p_drops):+.3f})", flush=True)

    lp_rand = eval_sae_ablation(rand16_feats)
    dlp_r = lp_rand - base_lp_sub
    rand_mean_drop = float(np.mean([dlp_r[te_sub_y == j, j].mean() for j in range(E)]))
    ablation_summary["random_16_active_ctrl"] = {"mean_true_logp_drop": rand_mean_drop}
    ablation_summary["summary"] = {
        "mean_target_drop": float(np.mean(target_drops)),
        "mean_other_drop": float(np.mean(other_drops)),
        "mean_adj_drop": float(np.mean(adj_drops)),
        "mean_opp_drop": float(np.mean(opp_drops)),
        "selectivity_ratio": float(abs(np.mean(target_drops)) / (abs(np.mean(other_drops)) + 1e-6)),
    }
    print(f"  [SUMMARY] Target Drop={np.mean(target_drops):+.3f} vs Other={np.mean(other_drops):+.3f} (Selectivity={ablation_summary['summary']['selectivity_ratio']:.2f}x) | Rand16 Ctrl={rand_mean_drop:+.3f}", flush=True)

    # ---------- 4B. Causal Compositional Bittersweet Steering (6 Opposite Pairs at L30!) ----------
    print("\n=== Part 4B: Compositional Opposite-Emotion Steering (Primal vs Orth vs Dual vs SAE Modules) ===", flush=True)
    opp_steer_pairs = [("joy", "sadness"), ("love", "anger"), ("calmness", "fear"), ("relief", "disgust"), ("excitement", "boredom"), ("trust", "fear")]
    V_primal = l2_normalize(C_tr)
    C_orth = C_tr - (C_tr @ U2.T) @ U2
    V_orth = l2_normalize(C_orth)
    V_sae = l2_normalize(mod_dec_vecs)
    mean_norm = float(np.mean(np.linalg.norm(H_emolit_tr, axis=1)))
    steer_scale = 0.18 * mean_norm

    neu_eval_prompts = fmt(neu_val[:24])

    @torch.no_grad()
    def eval_neu_logp_steered(vec_np=None):
        hd = None
        if vec_np is not None:
            sv = torch.tensor(vec_np * steer_scale, dtype=torch.bfloat16, device=device)
            def hk(_m, _inp, out):
                h = (out[0] if isinstance(out, tuple) else out).clone()
                h[:, -1, :] = h[:, -1, :] + sv
                return (h,) + out[1:] if isinstance(out, tuple) else h
            hd = block_mod.register_forward_hook(hk)
        try:
            enc = tok(neu_eval_prompts, padding=True, truncation=True, max_length=160, return_tensors="pt").to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg = model(**enc).logits[:, -1, :].float()
            return F.log_softmax(lg, dim=-1)[:, token_ids].cpu().numpy()
        finally:
            if hd is not None:
                hd.remove()

    @torch.no_grad()
    def gen_steered_continuations(vec_np, max_new_tokens=36):
        sv = torch.tensor(vec_np * steer_scale, dtype=torch.bfloat16, device=device)
        def hk(_m, _inp, out):
            h = (out[0] if isinstance(out, tuple) else out).clone()
            h[:, -1, :] = h[:, -1, :] + sv
            return (h,) + out[1:] if isinstance(out, tuple) else h
        hd = block_mod.register_forward_hook(hk)
        try:
            enc = tok(NARRATIVE_PROMPTS, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
            in_len = enc["input_ids"].shape[1]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                gen_ids = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
            return [c.strip() for c in tok.batch_decode(gen_ids[:, in_len:], skip_special_tokens=True)]
        finally:
            hd.remove()

    base_neu_lp = eval_neu_logp_steered(None).mean(axis=0)
    comp_methods = {
        "1_Primal_Sum": lambda i1, i2: l2_normalize((V_primal[i1] + V_primal[i2])[None, :])[0],
        "2_OrthResid_Sum": lambda i1, i2: l2_normalize((V_orth[i1] + V_orth[i2])[None, :])[0],
        "3_Dual_WU_Sum": lambda i1, i2: l2_normalize((W_dual[i1] + W_dual[i2])[None, :])[0],
        "4_Unsup_SAE_Mod_Sum": lambda i1, i2: l2_normalize((V_sae[i1] + V_sae[i2])[None, :])[0],
    }

    comp_steer_res = {}
    comp_gen_texts = {}
    for mname, fn in comp_methods.items():
        min_boosts, mean_boosts, nt_t2, nt_t3, gen_recs = [], [], [], [], []
        for e1, e2 in opp_steer_pairs:
            i1, i2 = l2i[e1], l2i[e2]
            vec = fn(i1, i2)
            lp = eval_neu_logp_steered(vec)
            dlp = lp.mean(axis=0) - base_neu_lp
            min_boosts.append(float(min(dlp[i1], dlp[i2])))
            mean_boosts.append(float(0.5 * (dlp[i1] + dlp[i2])))
            for row in lp:
                rk = np.argsort(-row)
                nt_t2.append(float(i1 in rk[:2] and i2 in rk[:2]))
                nt_t3.append(float(i1 in rk[:3] and i2 in rk[:3]))
            conts = gen_steered_continuations(vec, max_new_tokens=36)
            for c_txt in conts:
                gen_recs.append({"e1": e1, "e2": e2, "text": c_txt})
        comp_steer_res[mname] = {
            "nt_min_pair_boost": float(np.mean(min_boosts)),
            "nt_mean_pair_boost": float(np.mean(mean_boosts)),
            "nt_both_in_top2": float(np.mean(nt_t2)),
            "nt_both_in_top3": float(np.mean(nt_t3)),
        }
        comp_gen_texts[mname] = gen_recs

    del model; torch.cuda.empty_cache()

    # Score generated bittersweet continuations with independent mE5-large Emolit-12 classifier!
    e5_tok = AutoTokenizer.from_pretrained("intfloat/multilingual-e5-large")
    e5_mod = AutoModel.from_pretrained("intfloat/multilingual-e5-large", torch_dtype=torch.bfloat16).to(device).eval()

    @torch.no_grad()
    def enc_e5(txts):
        outs = []
        for i in range(0, len(txts), 128):
            b = e5_tok(txts[i:i + 128], padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = e5_mod(**b).last_hidden_state
            m = b["attention_mask"].unsqueeze(-1).float()
            outs.append(((h.float() * m).sum(1) / m.sum(1).clamp_min(1.0)).cpu().numpy())
        return l2_normalize(np.concatenate(outs, 0))

    clf_e5 = LogisticRegression(C=10.0, max_iter=400, tol=1e-3, random_state=42).fit(enc_e5(tr_df["text"].tolist()), y_tr_idx)
    for mname, recs in comp_gen_texts.items():
        txts = [r["text"] for r in recs]
        masked = [mask_emotion_words(mask_emotion_words(r["text"], r["e1"]), r["e2"]) for r in recs]
        probs = clf_e5.predict_proba(enc_e5([t if t else "empty" for t in txts]))
        probs_m = clf_e5.predict_proba(enc_e5([t if t else "empty" for t in masked]))
        pairs = [(l2i[r["e1"]], l2i[r["e2"]]) for r in recs]
        grps = ["opposite_150_180"] * len(recs)
        ev_raw = eval_mixed_scores(probs, pairs, grps, present)["opposite_150_180"]
        ev_msk = eval_mixed_scores(probs_m, pairs, grps, present)["opposite_150_180"]
        lex = compute_lexical_stats(txts, [r["e1"] for r in recs])
        comp_steer_res[mname].update({
            "gen_ext_t2": ev_raw["both_in_top2"],
            "gen_ext_t3": ev_raw["both_in_top3"],
            "gen_ext_spur": ev_raw["spurious_top1_rate"],
            "gen_masked_t2": ev_msk["both_in_top2"],
            "gen_masked_t3": ev_msk["both_in_top3"],
            "gen_rep3": lex["rep_3gram_rate"],
            "sample_joy_sad": recs[0]["text"],
        })
        r = comp_steer_res[mname]
        print(
            f"  [{mname:20s}] NT(minB={r['nt_min_pair_boost']:+.2f}, T2={r['nt_both_in_top2']:.3f}, T3={r['nt_both_in_top3']:.3f}) "
            f"| GEN-mE5(T2={r['gen_ext_t2']:.3f}, T3={r['gen_ext_t3']:.3f}, MskT3={r['gen_masked_t3']:.3f}, rep3={r['gen_rep3']:.3f})",
            flush=True,
        )

    payload = {
        "model_name": model_name,
        "focus_layer": focus_layer,
        "elapsed_sec": time.time() - t0,
        "sae_stats": sae_stats,
        "module_stats": {
            "n_filtered_dense_neutral": n_filtered,
            "module_sizes": {present[i]: len(modules[i]) for i in range(E)},
            "jaccard_adj": float(np.mean(jacc_adj)),
            "jaccard_orth": float(np.mean(jacc_orth)),
            "jaccard_opp": float(np.mean(jacc_opp)),
            "decoder_circumplex_cd_r": mod_cd_r,
            "heldout_single_acc": sae_single_acc,
            "heldout_target_mean_act": sae_single_mean_act,
            "neutral_mean_act": sae_neu_mean_act,
            "neutral_max_act": sae_neu_max_act,
            "opp_coex_both_fire_rate": opp_both_fire,
            "neutral_opp_pair_both_fire_rate": neu_rand_pair_both_fire,
        },
        "mixed_eval_sae_modules_coexist": mod_co_eval,
        "mixed_eval_sae_modules_disagree": mod_dis_eval,
        "mixed_eval_sae_modules_ctrl": mod_ctrl_eval,
        "mixed_eval_fullcos_coexist": cos_co_eval,
        "mixed_eval_wu_coexist": wu_co_eval,
        "causal_module_ablation": ablation_summary,
        "compositional_steering": comp_steer_res,
    }
    out_path = os.path.join(out_dir, "exp17_unsupervised_sae_results.json")
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved Exp 17 results to {out_path} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
