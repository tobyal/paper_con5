"""
Exp 30 (Round 8 — Beyond Bipolar Affect: Testing H1 Bipolar vs H2 Bivariate vs H4 Confounders):
Independent 4x4 Evaluative Space (p, n) Geometry, Zero-Shot Univalent-to-Bivariate Generalization,
Matched 2D Subspace Controls, Out-of-Sample Composition Laws, and Larsen & McGraw (2011) Controls.

Runs at PURE PRE-QUERY RAW TEXT END (zero task prompt, strictly respecting causal mask!) across
5 diverse models/architectures:
  - Qwen/Qwen2.5-3B-Instruct (36L)
  - Qwen/Qwen2.5-3B (Base, 36L)
  - Qwen/Qwen2.5-7B-Instruct (28L)
  - HuggingFaceTB/SmolLM2-1.7B-Instruct (24L)
  - state-spaces/mamba-1.4b-hf (48L pure recurrent SSM, zero attention!)

Tests:
  1. Univalent-only axis angle ∠(u_p, u_n) across depth (25%, 50%, 75%, 85%):
     H1 Bipolar -> ~180°; H2 Orthogonal Bivariate -> ~90°; H4 Shared Vividness -> <70° + vivid false positive.
  2. Zero-Shot Univalent-to-Bivariate prediction on UNSEEN Set B (new scenarios) & UNSEEN Set C (new emotion family):
     * Uncoupled cross-talk slopes β_{p<-n} / β_{p<-p} and β_{n<-p} / β_{n<-n} (H1 -> -1.0; H2 -> 0.0!)
     * Iso-valence main diagonal (0,0) -> (1,1) -> (2,2) -> (3,3) (constant v=0!)
     * Vivid Non-Affective false-positive audit (H4 control!)
  3. Matched-Dimension (exact d=2) Subspace Control:
     2D Bivariate Span(u_p, u_n) vs. 2D Emolit Circumplex vs. 2D Top-PCA (linear & RBF readouts).
  4. Zero-Parameter Out-of-Sample Composition Law on UNSEEN Set B & Set C:
     Bivariate Vector-Offset Addition [h(p,0) + h(0,n) - h(0,0)] vs. Bipolar Average [0.5*(h(p,0)+h(0,n))].
  5. Larsen & McGraw (2011) Quartet: Simultaneous vs. Vacillation vs. Two-Entity vs. Vivid Non-Affective!
Saves full per-sample predictions & paired bootstrap 95% CIs + Wilcoxon p-values.
"""
import json, os, time
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import cross_val_score
from scipy.stats import spearmanr, wilcoxon

from metrics import ECM12_ANGLES, l2_normalize

MODELS = [
    ("qwen3b_inst", "Qwen/Qwen2.5-3B-Instruct", "transformer", [9, 18, 27, 30]),
    ("qwen3b_base", "Qwen/Qwen2.5-3B", "transformer", [9, 18, 27, 30]),
    ("qwen7b_inst", "Qwen/Qwen2.5-7B-Instruct", "transformer", [7, 14, 21, 23]),
    ("smollm2_inst", "HuggingFaceTB/SmolLM2-1.7B-Instruct", "transformer", [6, 12, 18, 22]),
    ("mamba14_ssm", "state-spaces/mamba-1.4b-hf", "mamba", [12, 24, 36, 39]),
]


def paired_bootstrap_ci(x, y=None, stat_fn=None, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(x)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if y is None:
            vals.append(float(stat_fn(x[idx])))
        else:
            vals.append(float(stat_fn(x[idx], y[idx])))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return [float(lo), float(hi)]


def ols_slopes_2var(y_pred, p, n):
    """Fit y_pred ~ b0 + b_p * p + b_n * n via OLS; return (b_p, b_n, r2)."""
    X = np.column_stack([np.ones_like(p), p, n])
    coef, _, _, _ = np.linalg.lstsq(X, y_pred, rcond=None)
    yhat = X @ coef
    r2 = float(1.0 - np.sum((y_pred - yhat) ** 2) / (np.sum((y_pred - y_pred.mean()) ** 2) + 1e-12))
    return float(coef[1]), float(coef[2]), r2


def orthonormal_basis_2d(v1, v2):
    """Orthonormal 2D basis [2, D] spanning v1 and v2."""
    e1 = v1 / (np.linalg.norm(v1) + 1e-12)
    v2_o = v2 - np.dot(v2, e1) * e1
    e2 = v2_o / (np.linalg.norm(v2_o) + 1e-12)
    return np.stack([e1, e2], axis=0)


def eval_model(mkey, model_id, arch, layers, device, grid_rows, quartet_rows, emolit_df, present):
    t0 = time.time()
    print(f"\n================ EXP 30 [{mkey}]: {model_id} (layers={layers}) ================", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16).to(device).eval()

    bs = 12 if arch == "mamba" else (24 if "7B" in model_id else 40)

    @torch.no_grad()
    def extract_raw(txts):
        out = {l: [] for l in layers}
        for i in range(0, len(txts), bs):
            b = tok(txts[i:i + bs], padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                hs = model(**b, output_hidden_states=True).hidden_states
            for l in layers:
                out[l].append(hs[l][:, -1, :].float().cpu().numpy())
        return {l: np.concatenate(v, 0) for l, v in out.items()}

    # Extract RAW text-end hidden states (ZERO prompt!) for all 240 grid rows, 48 quartet rows, and 360 Emolit single texts
    H_grid = extract_raw([r["text"] for r in grid_rows])
    H_quart = extract_raw([r["text"] for r in quartet_rows])
    em_sub = pd.concat([emolit_df[emolit_df["sentiment"] == e].iloc[:30] for e in present], ignore_index=True)
    H_emol = extract_raw(em_sub["text"].tolist())
    y_emol = np.array([present.index(y) for y in em_sub["sentiment"].tolist()])

    del model
    torch.cuda.empty_cache()

    splits = np.array([r["split"] for r in grid_rows])
    p_all = np.array([r["p"] for r in grid_rows], dtype=np.float64)
    n_all = np.array([r["n"] for r in grid_rows], dtype=np.float64)
    v_all = p_all - n_all
    s_all = p_all + n_all

    idx_A = np.where(splits == "setA_dev")[0]
    idx_B = np.where(splits == "setB_unseen")[0]
    idx_C = np.where(splits == "setC_unseen_family")[0]

    # Univalent-ONLY training indices inside Set A (NEVER touches a single mixed cell!)
    idx_A_unipos = np.where((splits == "setA_dev") & (n_all == 0))[0]  # (p, 0), n=24
    idx_A_unineg = np.where((splits == "setA_dev") & (p_all == 0))[0]  # (0, n), n=24
    idx_A_unival = np.where((splits == "setA_dev") & ((p_all == 0) | (n_all == 0)))[0]  # n=42

    q_conds = np.array([r["cond"] for r in quartet_rows])

    by_layer = {}
    main_layer = layers[-1]

    for l in layers:
        Xg = H_grid[l]
        Xq = H_quart[l]
        Xe = H_emol[l]
        mu = Xg[idx_A_unival].mean(0, keepdims=True)
        Xgc = Xg - mu
        Xqc = Xq - mu
        Xec = Xe - Xe.mean(0, keepdims=True)

        # ---- TEST 1: Univalent-ONLY Axis Geometry ∠(u_p, u_n) ----
        # Fit Ridge probe strictly on univalent cells in Set A!
        # Also test simple difference-of-means direction (mean(3,0)-mean(0,0)) vs (mean(0,3)-mean(0,0)) to ensure Ridge regularization doesn't bias angle!
        probe_p = Ridge(alpha=50.0).fit(Xgc[idx_A_unipos], p_all[idx_A_unipos])
        probe_n = Ridge(alpha=50.0).fit(Xgc[idx_A_unineg], n_all[idx_A_unineg])
        u_p = probe_p.coef_ / (np.linalg.norm(probe_p.coef_) + 1e-12)
        u_n = probe_n.coef_ / (np.linalg.norm(probe_n.coef_) + 1e-12)
        cos_pn_ridge = float(np.clip(np.dot(u_p, u_n), -1.0, 1.0))
        ang_pn_ridge = float(np.rad2deg(np.arccos(cos_pn_ridge)))

        # Pure difference-of-means direction (zero hyperparameters!)
        m00 = Xgc[(splits == "setA_dev") & (p_all == 0) & (n_all == 0)].mean(0)
        m30 = Xgc[(splits == "setA_dev") & (p_all == 3) & (n_all == 0)].mean(0)
        m03 = Xgc[(splits == "setA_dev") & (p_all == 0) & (n_all == 3)].mean(0)
        dm_p = (m30 - m00) / (np.linalg.norm(m30 - m00) + 1e-12)
        dm_n = (m03 - m00) / (np.linalg.norm(m03 - m00) + 1e-12)
        cos_pn_dm = float(np.clip(np.dot(dm_p, dm_n), -1.0, 1.0))
        ang_pn_dm = float(np.rad2deg(np.arccos(cos_pn_dm)))

        # Also fit pure Bipolar valence probe on univalent cells ONLY: v = p - n
        probe_v = Ridge(alpha=50.0).fit(Xgc[idx_A_unival], v_all[idx_A_unival])

        # ---- TEST 2: Zero-Shot Univalent-to-Bivariate Generalization on UNSEEN Set B & Set C ----
        def eval_zero_shot_split(idxs, tag):
            hp = probe_p.predict(Xgc[idxs])
            hn = probe_n.predict(Xgc[idxs])
            hv = probe_v.predict(Xgc[idxs])
            pt, nt, vt, st = p_all[idxs], n_all[idxs], v_all[idxs], s_all[idxs]
            mixed_m = (pt > 0) & (nt > 0)
            diag_m = (pt == nt)  # Iso-valence diagonal v=0!

            # Uncoupled regression slopes on ALL unseen cells & MIXED-ONLY unseen cells!
            bpp_all, bpn_all, r2p_all = ols_slopes_2var(hp, pt, nt)
            bnp_all, bnn_all, r2n_all = ols_slopes_2var(hn, pt, nt)
            bpp_mix, bpn_mix, r2p_mix = ols_slopes_2var(hp[mixed_m], pt[mixed_m], nt[mixed_m])
            bnp_mix, bnn_mix, r2n_mix = ols_slopes_2var(hn[mixed_m], pt[mixed_m], nt[mixed_m])

            # Cross-talk ratios (H1 Bipolar -> -1.0; H2 Orthogonal Bivariate -> 0.0!)
            xtalk_p_on_mix = float(bpn_mix / (bpp_mix + 1e-8))
            xtalk_n_on_mix = float(bnp_mix / (bnn_mix + 1e-8))

            # Iso-valence diagonal (0,0) -> (1,1) -> (2,2) -> (3,3)
            diag_means = {}
            for k in range(4):
                km = (pt == k) & (nt == k)
                diag_means[f"{k}_{k}"] = {
                    "hat_p": float(np.mean(hp[km])),
                    "hat_n": float(np.mean(hn[km])),
                    "hat_v": float(np.mean(hv[km])),
                }
            rho_p_diag = float(spearmanr(pt[diag_m], hp[diag_m]).statistic)
            rho_n_diag = float(spearmanr(nt[diag_m], hn[diag_m]).statistic)
            # Paired Wilcoxon: (3,3) vs (0,0) on BOTH hat_p and hat_n (exact scenario pairing!)
            m33 = (pt == 3) & (nt == 3)
            m00_s = (pt == 0) & (nt == 0)
            p_wilc_p = float(wilcoxon(hp[m33], hp[m00_s]).pvalue) if m33.sum() >= 6 else float(np.mean(hp[m33] > hp[m00_s]))
            p_wilc_n = float(wilcoxon(hn[m33], hn[m00_s]).pvalue) if m33.sum() >= 6 else float(np.mean(hn[m33] > hn[m00_s]))

            r_p_mix = float(np.corrcoef(hp[mixed_m], pt[mixed_m])[0, 1])
            r_n_mix = float(np.corrcoef(hn[mixed_m], nt[mixed_m])[0, 1])
            ci_p = paired_bootstrap_ci(hp[mixed_m], pt[mixed_m], lambda a, b: np.corrcoef(a, b)[0, 1])
            ci_n = paired_bootstrap_ci(hn[mixed_m], nt[mixed_m], lambda a, b: np.corrcoef(a, b)[0, 1])

            # Per-sample predictions saved for main layer
            per_samp = None
            if l == main_layer:
                per_samp = [
                    {"scenario": grid_rows[idxs[j]]["scenario_id"], "p": int(pt[j]), "n": int(nt[j]),
                     "hat_p": round(float(hp[j]), 4), "hat_n": round(float(hn[j]), 4), "hat_v": round(float(hv[j]), 4)}
                    for j in range(len(idxs))
                ]
            return {
                "all_r_p": float(np.corrcoef(hp, pt)[0, 1]),
                "all_r_n": float(np.corrcoef(hn, nt)[0, 1]),
                "mixed_r_p": r_p_mix, "mixed_r_p_ci95": ci_p,
                "mixed_r_n": r_n_mix, "mixed_r_n_ci95": ci_n,
                "slopes_all": {"bpp": bpp_all, "bpn": bpn_all, "bnp": bnp_all, "bnn": bnn_all},
                "slopes_mixed": {"bpp": bpp_mix, "bpn": bpn_mix, "bnp": bnp_mix, "bnn": bnn_mix},
                "xtalk_p_from_n_mixed": xtalk_p_on_mix,
                "xtalk_n_from_p_mixed": xtalk_n_on_mix,
                "iso_valence_diag_means": diag_means,
                "iso_valence_rho_p": rho_p_diag,
                "iso_valence_rho_n": rho_n_diag,
                "wilcoxon_33_vs_00_p_pval": p_wilc_p,
                "wilcoxon_33_vs_00_n_pval": p_wilc_n,
                "per_sample": per_samp,
            }

        zs_B = eval_zero_shot_split(idx_B, "SetB")
        zs_C = eval_zero_shot_split(idx_C, "SetC")

        # ---- TEST 3: Strictly Matched-Dimension (Exact d=2) Subspace Controls on UNSEEN Set B ----
        # Compare 4 exact d=2 subspaces (fitted ONLY on Set A / Emolit — NEVER Set B!):
        U2_bivar = orthonormal_basis_2d(u_p, u_n)
        C_emol = np.stack([Xec[y_emol == k].mean(0) for k in range(len(present))], 0)
        U2_emol_circ = PCA(n_components=2, random_state=42).fit(C_emol).components_
        U2_pca_top2 = PCA(n_components=2, random_state=42).fit(Xgc[idx_A_unival]).components_
        # 1D Bipolar Valence + 1D orthogonal Emolit arousal-like PC (matched d=2 bipolar circumplex!)
        u_v = probe_v.coef_ / (np.linalg.norm(probe_v.coef_) + 1e-12)
        U2_bip_ar = orthonormal_basis_2d(u_v, U2_emol_circ[1])

        matched_2d = {}
        if l == main_layer:
            # Evaluate each exact 2D subspace on UNSEEN Set B (linear Ridge + nonlinear RBF-SVM for (3,3) vs (0,0) & VividNeutral!)
            m_33_B = idx_B[(p_all[idx_B] == 3) & (n_all[idx_B] == 3)]
            m_00_B = idx_B[(p_all[idx_B] == 0) & (n_all[idx_B] == 0)]
            q_sim_i = np.where(q_conds == "simultaneous")[0]
            q_viv_i = np.where(q_conds == "vivid_neutral")[0]

            for sname, U2 in [
                ("1_2D_Bivariate_Span_up_un", U2_bivar),
                ("2_2D_Bipolar_Val_Aro", U2_bip_ar),
                ("3_2D_Emolit_Circumplex", U2_emol_circ),
                ("4_2D_Unsup_Top2_PCA", U2_pca_top2),
            ]:
                ZA = Xgc[idx_A_unival] @ U2.T
                ZB = Xgc[idx_B] @ U2.T
                # Fit linear readout ONLY on Set A univalent cells -> test zero-shot R^2 on ALL Set B (including mixed!)
                rp = Ridge(alpha=1.0).fit(Xgc[idx_A_unipos] @ U2.T, p_all[idx_A_unipos])
                rn = Ridge(alpha=1.0).fit(Xgc[idx_A_unineg] @ U2.T, n_all[idx_A_unineg])
                rv = Ridge(alpha=1.0).fit(ZA, v_all[idx_A_unival])
                pp_b, pn_b, pv_b = rp.predict(ZB), rn.predict(ZB), rv.predict(ZB)
                ps_b = pp_b + pn_b

                def r2_fn(yt, yp):
                    return float(1.0 - np.sum((yt - yp) ** 2) / (np.sum((yt - yt.mean()) ** 2) + 1e-12))

                # Nonlinear RBF-SVM & Linear LR AUC: (3,3) vs (0,0) and Simultaneous vs Vivid_NonAffective inside this EXACT 2D space!
                X_33_00 = np.concatenate([Xgc[m_33_B] @ U2.T, Xgc[m_00_B] @ U2.T], 0)
                y_33_00 = np.array([1] * len(m_33_B) + [0] * len(m_00_B))
                auc_lin_33 = float(np.mean(cross_val_score(LogisticRegression(C=1.0), X_33_00, y_33_00, cv=3, scoring="roc_auc")))
                auc_rbf_33 = float(np.mean(cross_val_score(SVC(kernel="rbf", C=1.0), X_33_00, y_33_00, cv=3, scoring="roc_auc")))

                X_sv = np.concatenate([Xqc[q_sim_i] @ U2.T, Xqc[q_viv_i] @ U2.T], 0)
                y_sv = np.array([1] * len(q_sim_i) + [0] * len(q_viv_i))
                auc_lin_sv = float(np.mean(cross_val_score(LogisticRegression(C=1.0), X_sv, y_sv, cv=4, scoring="roc_auc")))
                auc_rbf_sv = float(np.mean(cross_val_score(SVC(kernel="rbf", C=1.0), X_sv, y_sv, cv=4, scoring="roc_auc")))

                matched_2d[sname] = {
                    "zs_r2_p": r2_fn(p_all[idx_B], pp_b),
                    "zs_r2_n": r2_fn(n_all[idx_B], pn_b),
                    "zs_r2_v": r2_fn(v_all[idx_B], pv_b),
                    "zs_r2_s": r2_fn(s_all[idx_B], ps_b),
                    "auc_33_vs_00_lin": auc_lin_33,
                    "auc_33_vs_00_rbf": auc_rbf_33,
                    "auc_sim_vs_vivid_lin": auc_lin_sv,
                    "auc_sim_vs_vivid_rbf": auc_rbf_sv,
                }

        # ---- TEST 4: Zero-Parameter Out-of-Sample Composition Law on UNSEEN Set B & Set C ----
        comp_res = {}
        if l == main_layer:
            for split_tag, sp_name in [("setB_unseen", "SetB"), ("setC_unseen_family", "SetC")]:
                # Group by scenario
                sc_ids = sorted(list(set(r["scenario_id"] for r in grid_rows if r["split"] == split_tag)))
                r2_offset, r2_bipolar_avg, r2_neutral = [], [], []
                cos_offset, cos_bipolar_avg = [], []
                for sid in sc_ids:
                    cell_map = {}
                    for gi, r in enumerate(grid_rows):
                        if r["scenario_id"] == sid:
                            cell_map[(r["p"], r["n"])] = Xgc[gi]
                    h00 = cell_map[(0, 0)]
                    for p_v in [1, 2, 3]:
                        for n_v in [1, 2, 3]:
                            h_true = cell_map[(p_v, n_v)]
                            h_off = cell_map[(p_v, 0)] + cell_map[(0, n_v)] - h00
                            h_avg = 0.5 * (cell_map[(p_v, 0)] + cell_map[(0, n_v)])
                            denom = np.sum((h_true - h00) ** 2) + 1e-8
                            # Variance explained of the emotional shift (h_true - h00)!
                            r2_offset.append(float(1.0 - np.sum((h_true - h_off) ** 2) / denom))
                            r2_bipolar_avg.append(float(1.0 - np.sum((h_true - h_avg) ** 2) / denom))
                            cos_offset.append(float(np.dot(h_true - h00, h_off - h00) / (np.linalg.norm(h_true - h00) * np.linalg.norm(h_off - h00) + 1e-8)))
                            cos_bipolar_avg.append(float(np.dot(h_true - h00, h_avg - h00) / (np.linalg.norm(h_true - h00) * np.linalg.norm(h_avg - h00) + 1e-8)))
                p_w = float(wilcoxon(r2_offset, r2_bipolar_avg).pvalue)
                comp_res[sp_name] = {
                    "n_mixed_cells": len(r2_offset),
                    "shift_r2_bivariate_offset": float(np.mean(r2_offset)),
                    "shift_r2_bipolar_avg": float(np.mean(r2_bipolar_avg)),
                    "shift_cos_bivariate_offset": float(np.mean(cos_offset)),
                    "shift_cos_bipolar_avg": float(np.mean(cos_bipolar_avg)),
                    "wilcoxon_offset_vs_avg_p": p_w,
                }

        # ---- TEST 5: Larsen & McGraw (2011) Quartet + H4 Vivid Non-Affective Control ----
        quartet_res = {}
        if l == main_layer:
            hp_q = probe_p.predict(Xqc)
            hn_q = probe_n.predict(Xqc)
            hv_q = probe_v.predict(Xqc)
            for c in ["simultaneous", "vacillation", "two_entity", "vivid_neutral"]:
                cm = q_conds == c
                quartet_res[c] = {
                    "hat_p_mean": float(np.mean(hp_q[cm])),
                    "hat_p_std": float(np.std(hp_q[cm])),
                    "hat_n_mean": float(np.mean(hn_q[cm])),
                    "hat_n_std": float(np.std(hn_q[cm])),
                    "hat_v_mean": float(np.mean(hv_q[cm])),
                }
            # Pairwise linear separability in full space AND in exact 2D Bivariate space!
            def q_auc(c1, c2, use_2d=False):
                i1, i2 = np.where(q_conds == c1)[0], np.where(q_conds == c2)[0]
                Xsub = np.concatenate([Xqc[i1], Xqc[i2]], 0)
                if use_2d:
                    Xsub = Xsub @ U2_bivar.T
                else:
                    Xsub = l2_normalize(Xsub)
                ys = np.array([1] * len(i1) + [0] * len(i2))
                return float(np.mean(cross_val_score(LogisticRegression(C=1.0, max_iter=300), Xsub, ys, cv=4, scoring="roc_auc")))

            quartet_res["pair_aucs"] = {
                "sim_vs_vivid_full": q_auc("simultaneous", "vivid_neutral", False),
                "sim_vs_vivid_2d_bivar": q_auc("simultaneous", "vivid_neutral", True),
                "sim_vs_vacillation_full": q_auc("simultaneous", "vacillation", False),
                "sim_vs_vacillation_2d_bivar": q_auc("simultaneous", "vacillation", True),
                "sim_vs_two_entity_full": q_auc("simultaneous", "two_entity", False),
                "sim_vs_two_entity_2d_bivar": q_auc("simultaneous", "two_entity", True),
            }

        by_layer[str(l)] = {
            "angle_pn_ridge_deg": ang_pn_ridge,
            "cos_pn_ridge": cos_pn_ridge,
            "angle_pn_diffmean_deg": ang_pn_dm,
            "cos_pn_diffmean": cos_pn_dm,
            "zero_shot_setB": zs_B,
            "zero_shot_setC_unseen_family": zs_C,
            "matched_2d_controls": matched_2d,
            "zero_param_composition": comp_res,
            "larsen_mcgraw_quartet": quartet_res,
        }
        print(
            f"  [L{l:02d}] ∠(u_p,u_n): Ridge={ang_pn_ridge:5.1f}° (DM={ang_pn_dm:5.1f}°) | "
            f"SetB Mixed r(p={zs_B['mixed_r_p']:.2f}, n={zs_B['mixed_r_n']:.2f}) XTalk(p<-n={zs_B['xtalk_p_from_n_mixed']:+.2f}, n<-p={zs_B['xtalk_n_from_p_mixed']:+.2f}) | "
            f"Diag(00->33) ρ(p={zs_B['iso_valence_rho_p']:.2f}, n={zs_B['iso_valence_rho_n']:.2f}) | "
            f"SetC(UnseenFam) r(p={zs_C['mixed_r_p']:.2f}, n={zs_C['mixed_r_n']:.2f})",
            flush=True,
        )
        if l == main_layer:
            print(f"    [Matched 2D Controls @ L{l}]", {k: (round(v['zs_r2_p'],2), round(v['zs_r2_n'],2), round(v['auc_33_vs_00_rbf'],2), round(v['auc_sim_vs_vivid_rbf'],2)) for k, v in matched_2d.items()}, flush=True)
            print(f"    [Zero-Param Comp @ L{l}] SetB ShiftR2: BivarOffset={comp_res['SetB']['shift_r2_bivariate_offset']:+.3f} vs BipAvg={comp_res['SetB']['shift_r2_bipolar_avg']:+.3f} (p={comp_res['SetB']['wilcoxon_offset_vs_avg_p']:.1e}) | SetC: {comp_res['SetC']['shift_r2_bivariate_offset']:+.3f} vs {comp_res['SetC']['shift_r2_bipolar_avg']:+.3f}", flush=True)
            print(f"    [Larsen-McGraw Quartet @ L{l}] Sim(p={quartet_res['simultaneous']['hat_p_mean']:.2f}, n={quartet_res['simultaneous']['hat_n_mean']:.2f}) | Vac(p={quartet_res['vacillation']['hat_p_mean']:.2f}, n={quartet_res['vacillation']['hat_n_mean']:.2f}) | TwoEnt(p={quartet_res['two_entity']['hat_p_mean']:.2f}, n={quartet_res['two_entity']['hat_n_mean']:.2f}) | VividNeu(p={quartet_res['vivid_neutral']['hat_p_mean']:.2f}, n={quartet_res['vivid_neutral']['hat_n_mean']:.2f})", flush=True)

    return {"model_id": model_id, "arch": arch, "main_layer": main_layer, "elapsed_sec": time.time() - t0, "by_layer": by_layer}


def main():
    t0 = time.time()
    out_dir = "/mnt/sda/ubuntu/lkx/papers/paper_con5/experiments/exp30_bipolar_vs_bivariate"
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds = json.load(open("/mnt/sda/ubuntu/lkx/papers/paper_con5/data/esm_factorial_dataset.json"))
    emolit_df = pd.read_csv("/mnt/sda/ubuntu/lkx/papers/paper_con5/seed_paper/EmpiricalCircumplexModel/dataset/emolit_12labels_train.csv")
    present = sorted(ECM12_ANGLES.keys(), key=lambda l: ECM12_ANGLES[l])

    out = {"elapsed_sec": 0.0, "models": {}}
    for mkey, mid, arch, ls in MODELS:
        out["models"][mkey] = eval_model(mkey, mid, arch, ls, device, ds["grid_rows"], ds["quartet_rows"], emolit_df, present)
        with open(os.path.join(out_dir, "exp30_bipolar_vs_bivariate_results.json"), "w") as f:
            json.dump(out, f, indent=2)

    out["elapsed_sec"] = time.time() - t0
    with open(os.path.join(out_dir, "exp30_bipolar_vs_bivariate_results.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved Exp 30 results in {out['elapsed_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
