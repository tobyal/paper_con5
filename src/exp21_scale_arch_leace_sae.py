"""
Exp 21 (Round 6, Main Focus A5/A6/A8 — Scaling & Cross-Architecture Laws):
Decoupling Scale (Qwen2.5 1.5B -> 3B -> 7B) from Architecture/Family (Transformer vs. Mamba-1.4B SSM)
for Dual-Channel Mixed-Emotion Organization (Causal LEACE + 100% Unsupervised Top-K SAE).

Directly resolves Round 5's open scale/architecture question:
  In Exp 16, Qwen2.5-3B-Inst/Base exhibited Causal LEACE Double Dissociation while SmolLM2-1.7B did not.
  Was that a SCALE threshold (1.7B vs 3B) or a MODEL-FAMILY difference?
  And does a non-Transformer State-Space Model (Mamba-1.4B, ZERO attention heads!) still form:
    1. Per-rater OppCoex vs Neutral & Coex vs Disagree orthogonal residual separability?
    2. Same-Person > Temporal > Two-Person additive composition ordering?
    3. Inference-time Causal LEACE double dissociation (or scale threshold)?
    4. 100% Unsupervised Top-K SAE: Disjoint Opposite Indices + Circumplex Decoder + 0.2% Causal Selectivity?
"""
import argparse, json, os, time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from scipy.optimize import nnls
from scipy.stats import spearmanr

from metrics import ECM12_ANGLES, ECM12_POLARITY, angle_diff_deg, l2_normalize, polarity_dist
from exp15_llm_native_mixed_sparse import eval_mixed_scores
from exp16_per_rater_mixed_leace import fit_leace_projector, CONTRAST_TRIPLETS
from exp17_unsupervised_sae_modules import train_unsupervised_sae


MODEL_REGISTRY = {
    "qwen15": ("Qwen/Qwen2.5-1.5B-Instruct", 23, "transformer", 6144),
    "smollm2": ("HuggingFaceTB/SmolLM2-1.7B-Instruct", 22, "transformer", 8192),
    "qwen7b": ("Qwen/Qwen2.5-7B-Instruct", 23, "transformer", 8192),
    "mamba14": ("state-spaces/mamba-1.4b-hf", 39, "mamba", 8192),
}


def get_block_module(model, arch, layer_idx):
    """layer_idx is 1-based hidden_states index (0 = embeddings, L = after block L-1)."""
    if arch == "mamba":
        return model.backbone.layers[layer_idx - 1]
    return model.model.layers[layer_idx - 1]


def run_one_model(key, device, tr_df, te_df, curated, present, l2i, cd_mat, iu):
    model_id, focus_layer, arch, d_sae = MODEL_REGISTRY[key]
    t0 = time.time()
    print(f"\n================ EXP 21 [{key}]: {model_id} (arch={arch}, L={focus_layer}, d_sae={d_sae}) ================", flush=True)

    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16).to(device).eval()

    emo_tids = [tok.encode(" " + l, add_special_tokens=False)[0] for l in present]
    E = len(present)

    def fmt_single(txts):
        return [f'Text: "{t}"\nThe primary emotion expressed in this text is' for t in txts]

    @torch.no_grad()
    def extract(txts, bs=32):
        prompts = fmt_single(txts)
        hs, lgs = [], []
        for i in range(0, len(prompts), bs):
            b = tok(prompts[i:i + bs], padding=True, truncation=True, max_length=160, return_tensors="pt").to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(**b, output_hidden_states=True)
            hs.append(out.hidden_states[focus_layer][:, -1, :].float().cpu().numpy())
            lgs.append(F.log_softmax(out.logits[:, -1, :].float(), dim=-1)[:, emo_tids].cpu().numpy())
        return np.concatenate(hs, 0), np.concatenate(lgs, 0)

    bs = 24 if key == "qwen7b" else (12 if arch == "mamba" else 40)

    def eval_opp(scores, rows):
        pairs = [(l2i[r["e1"]], l2i[r["e2"]]) for r in rows]
        grps = [r["group"] for r in rows]
        return eval_mixed_scores(scores, pairs, grps, present)["opposite_150_180"]

    # 1. Extract Emolit Train (balanced 150/class=1800 for Mamba sequential speed, full 6000 for Transformers) & Test
    if arch == "mamba":
        tr_use = pd.concat([tr_df[tr_df["sentiment"] == e].sample(n=150, random_state=42) for e in present], ignore_index=True)
        te_use = pd.concat([te_df[te_df["sentiment"] == e].sample(n=40, random_state=42) for e in present], ignore_index=True)
    else:
        tr_use = tr_df
        te_use = te_df
    H_tr_full, _ = extract(tr_use["text"].tolist(), bs=bs)
    y_tr_full = np.array([l2i[y] for y in tr_use["sentiment"].tolist()])
    H_te, L_te = extract(te_use["text"].tolist(), bs=bs)
    y_te = np.array([l2i[y] for y in te_use["sentiment"].tolist()])

    # 2. Per-rater GoEmotions subsets (EXACT same splits as Exp 16 & 17!)
    go_single_txts = [r["text"] for r in curated["unanimous_single_ecm"][:180]]
    go_neu_txts = [r["text"] for r in curated["unanimous_neutral"][:180]]
    coex_opp = [r for r in curated["within_rater_coexist"] if r["group"] == "opposite_150_180"]
    coex_adj = [r for r in curated["within_rater_coexist"] if r["group"] == "adjacent_30_60"][:180]
    coex_orth = [r for r in curated["within_rater_coexist"] if r["group"] == "orthogonal_90_120"][:150]
    dis_opp = [r for r in curated["inter_rater_disagree_relaxed"] if r["group"] == "opposite_150_180"]

    H_gs, _ = extract(go_single_txts, bs=bs)
    H_gn, _ = extract(go_neu_txts, bs=bs)
    H_co, L_co = extract([r["text"] for r in coex_opp], bs=bs)
    H_ca, L_ca = extract([r["text"] for r in coex_adj], bs=bs)
    H_corth, L_corth = extract([r["text"] for r in coex_orth], bs=bs)
    H_do, L_do = extract([r["text"] for r in dis_opp], bs=bs)

    # Fit 2D PCA Circumplex & Closed-Form LEACE on Emolit Train
    mu_tr = H_tr_full.mean(0, keepdims=True)
    Xc_tr = H_tr_full - mu_tr
    C_tr = np.stack([Xc_tr[y_tr_full == k].mean(0) for k in range(E)], axis=0)
    U2 = PCA(n_components=2, random_state=42).fit(C_tr).components_  # [2, D]

    pol_num = {"pos": 1.0, "neg": -1.0, "neu": 0.0}
    Z_val = np.array([[pol_num[ECM12_POLARITY[present[y]]]] for y in y_tr_full], dtype=np.float64)
    Z_2d = np.array([[np.cos(np.deg2rad(ECM12_ANGLES[present[y]])), np.sin(np.deg2rad(ECM12_ANGLES[present[y]]))]
                     for y in y_tr_full], dtype=np.float64)
    P_leace_1d, mu_leace = fit_leace_projector(H_tr_full, Z_val, eps=1e-4)
    P_leace_2d, _ = fit_leace_projector(H_tr_full, Z_2d, eps=1e-4)

    # Random 2D orthogonal projector control
    rng = np.random.default_rng(42)
    Q_rand, _ = np.linalg.qr(rng.standard_normal((H_tr_full.shape[1], 2)))
    P_rand_2d = np.eye(H_tr_full.shape[1]) - Q_rand @ Q_rand.T

    def split_2d_orth(H):
        Hc = H - mu_tr
        H2 = (Hc @ U2.T) @ U2
        Horth = Hc - H2
        return H2, Horth

    # Part 1A: Same-domain Reddit separability (2D vs Orth)
    H_gs_2, H_gs_o = split_2d_orth(H_gs)
    H_gn_2, H_gn_o = split_2d_orth(H_gn)
    H_co_2, H_co_o = split_2d_orth(H_co)
    H_do_2, H_do_o = split_2d_orth(H_do)

    n2_ref = float(np.mean(np.linalg.norm(H_gs_2, axis=1))) + 1e-8
    no_ref = float(np.mean(np.linalg.norm(H_gs_o, axis=1))) + 1e-8
    norms_rel = {
        "single_2d": 1.0,
        "neutral_2d": float(np.mean(np.linalg.norm(H_gn_2, axis=1)) / n2_ref),
        "coex_opp_2d": float(np.mean(np.linalg.norm(H_co_2, axis=1)) / n2_ref),
        "dis_opp_2d": float(np.mean(np.linalg.norm(H_do_2, axis=1)) / n2_ref),
        "neutral_orth": float(np.mean(np.linalg.norm(H_gn_o, axis=1)) / no_ref),
        "coex_opp_orth": float(np.mean(np.linalg.norm(H_co_o, axis=1)) / no_ref),
    }

    def bin_auc(A, B):
        X = l2_normalize(np.concatenate([A, B], 0))
        y = np.array([1] * len(A) + [0] * len(B))
        return float(np.mean(cross_val_score(LogisticRegression(C=1.0, max_iter=300), X, y, cv=5, scoring="roc_auc")))

    aucs = {
        "opp_vs_neu_2d": bin_auc(H_co_2, H_gn_2),
        "opp_vs_neu_orth": bin_auc(H_co_o, H_gn_o),
        "coex_vs_dis_2d": bin_auc(H_co_2, H_do_2),
        "coex_vs_dis_orth": bin_auc(H_co_o, H_do_o),
    }

    # Passive LEACE-2D OppCoex readout vs FullCos & Native W_U
    C_full = l2_normalize(C_tr)
    H_tr_leace = (H_tr_full - mu_leace) @ P_leace_2d.T
    C_leace = l2_normalize(np.stack([H_tr_leace[y_tr_full == k].mean(0) for k in range(E)], axis=0))

    s_full_co = l2_normalize(H_co - mu_tr) @ C_full.T
    s_leace_co = l2_normalize((H_co - mu_leace) @ P_leace_2d.T) @ C_leace.T
    passive_opp = {
        "full_cos": eval_opp(s_full_co, coex_opp),
        "leace_2d_cos": eval_opp(s_leace_co, coex_opp),
        "native_wu": eval_opp(L_co - L_co.mean(1, keepdims=True), coex_opp),
    }

    # Part 1B: Controlled Triplets Non-Negative Additive Composition R^2 (Same vs Two-Person vs Temporal)
    trip_r2 = {}
    for t_idx, t_name in [(2, "same_person_simul"), (3, "two_person_opp"), (4, "temporal_shift")]:
        H_mix, _ = extract([t[t_idx] for t in CONTRAST_TRIPLETS], bs=24)
        H_c1, _ = extract([t[5] for t in CONTRAST_TRIPLETS], bs=24)
        H_c2, _ = extract([t[6] for t in CONTRAST_TRIPLETS], bs=24)
        r2s = []
        for j in range(len(CONTRAST_TRIPLETS)):
            v_m = H_mix[j] - mu_tr[0]
            A = np.stack([H_c1[j] - mu_tr[0], H_c2[j] - mu_tr[0]], axis=1)
            w, _ = nnls(A, v_m)
            pred = A @ w
            r2s.append(1.0 - np.sum((v_m - pred) ** 2) / (np.sum(v_m ** 2) + 1e-8))
        trip_r2[t_name] = float(np.mean(r2s))

    print(
        f"  [Part 1 Passive] Norms2D(Neu={norms_rel['neutral_2d']:.2f}, CoexOpp={norms_rel['coex_opp_2d']:.2f}) | "
        f"AUC OppVsNeu(2D={aucs['opp_vs_neu_2d']:.3f}->Orth={aucs['opp_vs_neu_orth']:.3f}) | "
        f"CoexVsDis(2D={aucs['coex_vs_dis_2d']:.3f}->Orth={aucs['coex_vs_dis_orth']:.3f}) | "
        f"Passive OppCoex T2: FullCos={passive_opp['full_cos']['both_in_top2']:.3f} -> LEACE2D={passive_opp['leace_2d_cos']['both_in_top2']:.3f} (WU={passive_opp['native_wu']['both_in_top2']:.3f})",
        flush=True,
    )
    print(f"  [Part 1 Triplets R²] Same={trip_r2['same_person_simul']:.3f} | Temp={trip_r2['temporal_shift']:.3f} | TwoPerson={trip_r2['two_person_opp']:.3f}", flush=True)

    # ==================== PART 2: Inference-Time Causal LEACE Hooks ====================
    # Single test (360 balanced Emolit test = 30/class), GoEmo CoexOpp (159), Controlled Simul Opp (12)
    te_sub = pd.concat([te_df[te_df["sentiment"] == e].iloc[:30] for e in present], ignore_index=True)
    te_sub_txts = te_sub["text"].tolist()
    te_sub_y = np.array([l2i[y] for y in te_sub["sentiment"].tolist()])
    ctrl_simul_rows = [{"text": t[2], "e1": t[0], "e2": t[1], "group": "opposite_150_180"} for t in CONTRAST_TRIPLETS]

    block_mod = get_block_module(model, arch, focus_layer)
    causal_res = {}
    for cname, P_mat in [
        ("intact", None),
        ("causal_LEACE_1D_valence", P_leace_1d),
        ("causal_LEACE_2D_circumplex", P_leace_2d),
        ("causal_RAND_2D_ctrl", P_rand_2d),
    ]:
        hd = None
        if P_mat is not None:
            Pt = torch.tensor(P_mat.T, dtype=torch.float32, device=device)
            mut = torch.tensor(mu_leace, dtype=torch.float32, device=device)
            def make_hook(P_t, mu_t):
                def _hk(_m, _inp, out):
                    h = (out[0] if isinstance(out, tuple) else out).clone()
                    x = h[:, -1, :].float()
                    x_new = (x - mu_t) @ P_t + mu_t
                    h[:, -1, :] = x_new.to(h.dtype)
                    return (h,) + out[1:] if isinstance(out, tuple) else h
                return _hk
            hd = block_mod.register_forward_hook(make_hook(Pt, mut))
        try:
            _, lg_sgl = extract(te_sub_txts, bs=bs)
            _, lg_co = extract([r["text"] for r in coex_opp], bs=bs)
            _, lg_ctrl = extract([r["text"] for r in ctrl_simul_rows], bs=bs)
        finally:
            if hd is not None:
                hd.remove()
        pred_sgl = np.argmax(lg_sgl, axis=1)
        sgl_acc = float(np.mean(pred_sgl == te_sub_y))
        errs = pred_sgl != te_sub_y
        err_opp = float(np.mean([
            angle_diff_deg(ECM12_ANGLES[present[pred_sgl[j]]], ECM12_ANGLES[present[te_sub_y[j]]]) >= 150.0
            for j in np.where(errs)[0]
        ])) if errs.sum() > 0 else 0.0
        m_co = eval_opp(lg_co - lg_co.mean(1, keepdims=True), coex_opp)
        m_ct = eval_opp(lg_ctrl - lg_ctrl.mean(1, keepdims=True), ctrl_simul_rows)
        causal_res[cname] = {
            "single_zs_acc": sgl_acc,
            "single_err_opp_rate": err_opp,
            "go_coex_opp_t2": m_co["both_in_top2"],
            "go_coex_opp_t3": m_co["both_in_top3"],
            "ctrl_simul_opp_t2": m_ct["both_in_top2"],
            "ctrl_simul_opp_t3": m_ct["both_in_top3"],
        }
        print(
            f"  [Part 2 Causal {cname:26s}] Sgl={sgl_acc:.3f} ErrOpp={err_opp:.3f} | "
            f"GoCoexOpp T2={m_co['both_in_top2']:.3f} T3={m_co['both_in_top3']:.3f} | "
            f"CtrlOpp T2={m_ct['both_in_top2']:.3f} T3={m_ct['both_in_top3']:.3f}",
            flush=True,
        )

    # ==================== PART 3: 100% Unsupervised Top-K SAE & Causal Semantic Modules ====================
    # Build identical ~10,000 unlabeled text pool (Emolit train 6000 + GoEmo neutral 2000 + GoEmo mixed/single 2000)
    if arch == "mamba":
        extra_txts = (
            [r["text"] for r in curated["unanimous_neutral"][200:1000]]
            + [r["text"] for r in curated["unanimous_single_ecm"][180:680]]
            + [r["text"] for r in curated["emo_vs_neutral_uncertain"][:600]]
        )
        n_val = 500
    else:
        extra_txts = (
            [r["text"] for r in curated["unanimous_neutral"][200:2200]]
            + [r["text"] for r in curated["unanimous_single_ecm"][180:1000]]
            + [r["text"] for r in curated["emo_vs_neutral_uncertain"][:1200]]
        )
        n_val = 1000
    H_extra, _ = extract(extra_txts, bs=bs)
    X_pool = np.concatenate([H_tr_full, H_extra], axis=0)
    rng2 = np.random.default_rng(42)
    perm = rng2.permutation(len(X_pool))
    sae, sae_mu, sae_rms, sae_stats = train_unsupervised_sae(
        X_pool[perm[n_val:]], X_pool[perm[:n_val]], device=device, d_sae=d_sae, k=32, epochs=35
    )

    @torch.no_grad()
    def sae_encode(H):
        x = torch.tensor((H - sae_mu) / sae_rms, dtype=torch.float32, device=device)
        zs = []
        for i in range(0, len(x), 512):
            z, _ = sae.encode(x[i:i + 512])
            zs.append(z.cpu().numpy())
        return np.concatenate(zs, 0)

    Z_tr = sae_encode(H_tr_full)
    Z_te = sae_encode(H_te)
    Z_gn = sae_encode(H_gn)
    Z_co = sae_encode(H_co)
    Z_ca = sae_encode(H_ca)
    Z_do = sae_encode(H_do)

    # Filter dense neutral features (>35% firing on neutral texts)
    neu_fire_rate = (Z_gn > 0).mean(axis=0)
    dense_mask = neu_fire_rate > 0.35
    n_filtered = int(dense_mask.sum())

    # Discover 16-latent emotion modules strictly from Emolit Train!
    MOD_K = 16
    modules = {}
    for k_idx, e in enumerate(present):
        pos = Z_tr[y_tr_full == k_idx]
        neg = Z_tr[y_tr_full != k_idx]
        diff = pos.mean(0) - neg.mean(0)
        std = np.sqrt(pos.var(0) + neg.var(0) + 1e-6)
        score = diff / std
        score[dense_mask] = -1e9
        top_idx = np.argsort(-score)[:MOD_K].tolist()
        modules[e] = top_idx

    # Jaccard overlap by circumplex angular distance
    j_adj, j_orth, j_opp = [], [], []
    for i in range(E):
        for j in range(i + 1, E):
            si, sj = set(modules[present[i]]), set(modules[present[j]])
            jac = len(si & sj) / max(1, len(si | sj))
            ang = angle_diff_deg(ECM12_ANGLES[present[i]], ECM12_ANGLES[present[j]])
            if ang <= 60.0:
                j_adj.append(jac)
            elif ang <= 120.0:
                j_orth.append(jac)
            else:
                j_opp.append(jac)

    # Decoder vector circumplex alignment (CD-r of average module decoder directions!)
    W_dec = sae.W_dec.detach().cpu().numpy()  # [D, d_sae]
    mod_dec = np.stack([W_dec[:, modules[e]].mean(axis=1) for e in present], axis=0)
    mod_dec_n = l2_normalize(mod_dec - mod_dec.mean(0, keepdims=True))
    cos_dist = 1.0 - mod_dec_n @ mod_dec_n.T
    dec_cd_r = float(spearmanr(cos_dist[iu], cd_mat[iu]).statistic)

    def module_scores(Z):
        return np.stack([Z[:, modules[e]].mean(axis=1) for e in present], axis=1)

    S_te = module_scores(Z_te)
    S_gn = module_scores(Z_gn)
    S_co = module_scores(Z_co)
    S_do = module_scores(Z_do)
    heldout_acc = float(np.mean(np.argmax(S_te, axis=1) == y_te))

    # Neutral opp-pair baseline both-fire rate
    opp_idx_pairs = [(i, j) for i in range(E) for j in range(i + 1, E)
                     if angle_diff_deg(ECM12_ANGLES[present[i]], ECM12_ANGLES[present[j]]) >= 150.0]
    neu_both_fire = float(np.mean([(S_gn[:, i] > 0) & (S_gn[:, j] > 0) for i, j in opp_idx_pairs]))

    m_sae_co = eval_opp(S_co, coex_opp)
    m_sae_do = eval_opp(S_do, dis_opp)

    # Causal 16-latent (0.2%) Module Ablation on 6 key emotions!
    ablate_emos = ["joy", "sadness", "anger", "fear", "love", "calmness"]
    sae_mu_t = torch.tensor(sae_mu, dtype=torch.float32, device=device)
    # Collect 15 held-out texts per emotion (90 total)
    ab_txts, ab_y = [], []
    for e in ablate_emos:
        sub_t = te_df[te_df["sentiment"] == e]["text"].iloc[:15].tolist()
        ab_txts.extend(sub_t)
        ab_y.extend([l2i[e]] * len(sub_t))
    ab_y = np.array(ab_y)
    _, base_lg_ab = extract(ab_txts, bs=bs)

    tgt_drops, oth_drops = [], []
    for e in ablate_emos:
        e_id = l2i[e]
        m_idxs = torch.tensor(modules[e], dtype=torch.long, device=device)
        def make_sae_ab_hk(idxs):
            def _hk(_m, _inp, out):
                h = (out[0] if isinstance(out, tuple) else out).clone()
                x = (h[:, -1, :].float() - sae_mu_t) / sae_rms
                z, _ = sae.encode(x)
                x_hat = sae.decode(z)
                err = x - x_hat  # Preserve exact SAE reconstruction residual!
                z_ab = z.clone()
                z_ab[:, idxs] = 0.0
                x_new = sae.decode(z_ab) + err
                h[:, -1, :] = (x_new * sae_rms + sae_mu_t).to(h.dtype)
                return (h,) + out[1:] if isinstance(out, tuple) else h
            return _hk
        hd = block_mod.register_forward_hook(make_sae_ab_hk(m_idxs))
        try:
            _, ab_lg = extract(ab_txts, bs=bs)
        finally:
            hd.remove()
        # Drop in true emotion logP for target-class samples vs non-target-class samples
        d_true = np.array([ab_lg[j, ab_y[j]] - base_lg_ab[j, ab_y[j]] for j in range(len(ab_y))])
        tgt_drops.append(float(np.mean(d_true[ab_y == e_id])))
        oth_drops.append(float(np.mean(d_true[ab_y != e_id])))

    # Random 16 active features control
    alive_ids = np.where((Z_tr > 0).mean(0) > 0.01)[0]
    rand16 = torch.tensor(rng2.choice(alive_ids, size=MOD_K, replace=False), dtype=torch.long, device=device)
    hd = block_mod.register_forward_hook(make_sae_ab_hk(rand16))
    try:
        _, r_lg = extract(ab_txts, bs=bs)
    finally:
        hd.remove()
    rand_drop = float(np.mean([r_lg[j, ab_y[j]] - base_lg_ab[j, ab_y[j]] for j in range(len(ab_y))]))

    mean_tgt_drop = float(np.mean(tgt_drops))
    mean_oth_drop = float(np.mean(oth_drops))
    sel_ratio = float(abs(mean_tgt_drop) / (abs(mean_oth_drop) + 1e-4))

    sae_module_res = {
        "sae_stats": sae_stats,
        "n_filtered_dense": n_filtered,
        "jaccard_adj": float(np.mean(j_adj)),
        "jaccard_orth": float(np.mean(j_orth)),
        "jaccard_opp": float(np.mean(j_opp)),
        "decoder_cd_r": dec_cd_r,
        "heldout_single_acc": heldout_acc,
        "opp_coex_both_fire": m_sae_co["both_positive_rate"],
        "neutral_opp_both_fire": neu_both_fire,
        "both_fire_ratio": float(m_sae_co["both_positive_rate"] / (neu_both_fire + 1e-6)),
        "opp_coex_t2": m_sae_co["both_in_top2"],
        "opp_coex_t3": m_sae_co["both_in_top3"],
        "opp_coex_spur": m_sae_co["spurious_top1_rate"],
        "dis_opp_t2": m_sae_do["both_in_top2"],
        "causal_target_drop": mean_tgt_drop,
        "causal_other_drop": mean_oth_drop,
        "causal_rand16_drop": rand_drop,
        "causal_selectivity_ratio": sel_ratio,
    }
    print(
        f"  [Part 3 Unsup SAE] Jac(Adj={sae_module_res['jaccard_adj']:.3f}, Opp={sae_module_res['jaccard_opp']:.4f}) | "
        f"Dec CD-r={dec_cd_r:+.3f} | SglAcc={heldout_acc:.3f} | BothFire={sae_module_res['opp_coex_both_fire']:.3f} vs Neu={neu_both_fire:.3f} ({sae_module_res['both_fire_ratio']:.1f}x) | "
        f"OppCoex T2={m_sae_co['both_in_top2']:.3f} (Spur={m_sae_co['spurious_top1_rate']:.3f}) | "
        f"Causal Abl: Tgt={mean_tgt_drop:+.3f} vs Oth={mean_oth_drop:+.3f} (Sel={sel_ratio:.1f}x, Rand={rand_drop:+.3f})",
        flush=True,
    )

    del model, sae
    torch.cuda.empty_cache()
    return {
        "model_id": model_id,
        "arch": arch,
        "focus_layer": focus_layer,
        "elapsed_sec": time.time() - t0,
        "norms_rel": norms_rel,
        "aucs": aucs,
        "passive_opp_coex": passive_opp,
        "triplets_additive_r2": trip_r2,
        "causal_leace": causal_res,
        "unsupervised_sae": sae_module_res,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=str, default="qwen15,mamba14,qwen7b")
    parser.add_argument("--out", type=str, default="/mnt/sda/ubuntu/lkx/papers/paper_con5/experiments/exp21_scale_arch/exp21_results.json")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    present = sorted(ECM12_ANGLES.keys(), key=lambda l: ECM12_ANGLES[l])
    l2i = {l: i for i, l in enumerate(present)}
    E = len(present)
    cd_mat = np.zeros((E, E))
    for i, li in enumerate(present):
        for j, lj in enumerate(present):
            cd_mat[i, j] = polarity_dist(ECM12_POLARITY[li], ECM12_POLARITY[lj]) + angle_diff_deg(ECM12_ANGLES[li], ECM12_ANGLES[lj]) / 30.0
    iu = np.triu_indices(E, k=1)

    data_root = "/mnt/sda/ubuntu/lkx/papers/paper_con5/seed_paper/EmpiricalCircumplexModel/dataset"
    tr_df = pd.read_csv(f"{data_root}/emolit_12labels_train.csv")
    te_df = pd.read_csv(f"{data_root}/emolit_12labels_test.csv")
    curated = json.load(open("/mnt/sda/ubuntu/lkx/papers/paper_con5/data/goemotions_raw/per_rater_curated.json"))

    out = {"models": {}}
    if os.path.exists(args.out):
        try:
            out = json.load(open(args.out))
        except Exception:
            pass

    for mk in [x.strip() for x in args.models.split(",") if x.strip()]:
        out["models"][mk] = run_one_model(mk, device, tr_df, te_df, curated, present, l2i, cd_mat, iu)
        with open(args.out, "w") as f:
            json.dump(out, f, indent=2)
        print(f"Checkpoint saved to {args.out} after {mk}", flush=True)


if __name__ == "__main__":
    main()
