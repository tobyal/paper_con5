"""
Exp 41 (Round 11 — Direction A: Strict Test of Independent Bivariate Affective Information):
Core Question: Controlling strictly for total activation (s = p+n), net valence (v = p-n),
affect presence (excluding neutral (0,0)), arousal (Set C), and non-affective 2-attribute
baselines (Physical Antonyms & Visual×Acoustic Vividness), does the model retain genuinely
independent positive (P) and negative (N) information beyond a 1D bipolar valence baseline?

5 Rigorous Controls & Matched-Capacity Decoder Comparisons:
  Decoders (ALL evaluated on UNSEEN Set B, UNSEEN Set C, and UNSEEN Non-Affective Test Scenarios):
    1. 1D_Bipolar_Linear(v)        — 1D linear valence baseline
    2. 1D_Bipolar_Poly2(v, v^2)    — 1D nonlinear valence baseline (catches |v| trap at fixed s!)
    3. Naive_2x_Univalent          — Separate Ridge(p|n=0) & Ridge(n|p=0) (old baseline, suffers from e_s!)
    4. Dual_Contravariant_Unival   — ZERO mixed training! Exact oblique contravariant dual basis (u_p*, u_n*)
                                     inside Span(u_p, u_n) analytically canceling shared presence ray e_s!
    5. Joint_FullGrid_2D           — Upper bound joint 2D Ridge([p, n]) fitted on Set A full grid!

  Critical Diagnostic Slices:
    - Slice 1 (Iso-Valence Non-Neutral, v ≡ ±1): Pure (1,0) vs Mixed (2,1),(3,2) [and (0,1) vs (1,2),(2,3)]
      -> ALL items are emotional AND have IDENTICAL net valence v = ±1! Any 1D valence model MUST get AUC ≈ 0.50!
    - Slice 2 (Iso-Total-Activation, s ≡ 2 & s ≡ 3): Pure (2,0),(0,2) vs Mixed (1,1); Pure (3,0),(0,3) vs Mixed (2,1),(1,2)
      -> Holds total activation s strictly constant! Compares 1D Poly2(|v|) vs Dual Contravariant vs Joint 2D!
    - Slice 3 (Mixed-Only Non-Zero Cross-Talk, p>=1, n>=1): Tests whether Dual Contravariant eliminates
      the +0.66..+1.23 cross-talk of Naive_2x_Univalent WITHOUT ever seeing a mixed training example!
    - Slice 4 (Behavioral Iso-Valence v=±1 & Iso-Activation s=2,3 Pure vs Mixed): Unified 0..3 ratings!
    - Slice 5 (Non-Affective 2-Attribute Controls): Exact Slices 1-3 on Physical Antonyms & Visual×Acoustic Vividness!

Models: Qwen2.5-7B-Instruct (L23), Qwen2.5-3B-Instruct (L30), Qwen2.5-3B-Base (L30), Llama-3.2-3B-Instruct (L23).
"""
import json, os, time
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.metrics import roc_auc_score, r2_score
from scipy.stats import spearmanr

from exp30_bipolar_vs_bivariate_geometry import ols_slopes_2var
from exp34_negativity_bias_origin import score_candidates_exact

MODELS = [
    ("qwen7b_inst", "Qwen/Qwen2.5-7B-Instruct", 23),
    ("qwen3b_inst", "Qwen/Qwen2.5-3B-Instruct", 30),
    ("qwen3b_base", "Qwen/Qwen2.5-3B", 30),
    ("llama32_3b_inst", "unsloth/Llama-3.2-3B-Instruct", 23),
]

# Unified 0..3 behavioral prompts (EXACT SAME prefix & EXACT SAME 0..3 digit output space!)
UNIFIED_PROMPTS = {
    "T_pos": lambda t: (
        f'Text: "{t}"\n'
        f'Ignoring any negative feelings, rate ONLY the strength of positive emotion in this text '
        f'from 0 (none) to 3 (very strong). Output a single digit (0, 1, 2, or 3).\nScore:'
    ),
    "T_neg": lambda t: (
        f'Text: "{t}"\n'
        f'Ignoring any positive feelings, rate ONLY the strength of negative emotion in this text '
        f'from 0 (none) to 3 (very strong). Output a single digit (0, 1, 2, or 3).\nScore:'
    ),
    "T_bip": lambda t: (
        f'Text: "{t}"\n'
        f'Rate the overall net emotional valence of this text on a single scale from 0 (very negative) '
        f'to 3 (very positive), with 1 or 2 for mild or balanced states. Output a single digit (0, 1, 2, or 3).\nScore:'
    ),
    "T_tot": lambda t: (
        f'Text: "{t}"\n'
        f'Rate the total combined strength of ALL emotions (both positive and negative added together) in this text '
        f'from 0 (completely neutral) to 3 (very strong emotion). Output a single digit (0, 1, 2, or 3).\nScore:'
    ),
    "T_mix": lambda t: (
        f'Text: "{t}"\n'
        f'Rate how strongly this text expresses BOTH opposing positive and negative emotions simultaneously '
        f'from 0 (neutral or purely one-sided emotion) to 3 (strongly mixed opposing emotions). Output a single digit (0, 1, 2, or 3).\nScore:'
    ),
}


def fit_and_eval_decoders(H_fit, a_fit, b_fit, H_tst, a_tst, b_tst, label=""):
    """
    Fits all 5 matched-capacity decoders STRICTLY on (H_fit, a_fit, b_fit) and evaluates on (H_tst, a_tst, b_tst).
    Notice: Decoders 1, 2, 3, 4 use ONLY UNIVALENT cells (a==0 or b==0) of H_fit — ZERO mixed training data!
            Decoder 5 uses the full H_fit grid as the supervised bivariate upper bound!
    """
    uv_f = (a_fit == 0) | (b_fit == 0)
    mu = H_fit[uv_f].mean(0, keepdims=True)
    Xf = H_fit - mu
    Xt = H_tst - mu

    v_fit = a_fit - b_fit
    v_tst = a_tst - b_tst
    s_tst = a_tst + b_tst
    is_mix_tst = ((a_tst > 0) & (b_tst > 0)).astype(int)

    # ---- Decoder 1 & 2: 1D Bipolar Valence Baseline (Linear & Poly2 nonlinear on 1D v_hat) ----
    # Fit 1D valence probe on univalent Set A (and also check full-grid 1D valence!)
    pr_v = Ridge(alpha=50.0).fit(Xf[uv_f], v_fit[uv_f])
    vh_f = pr_v.predict(Xf)
    vh_t = pr_v.predict(Xt)
    # 1D Linear predictions of (a, b) from vh_t alone:
    # Optimal linear map from 1D v -> a and v -> b fitted on full Set A (best possible 1D linear!)
    lin_v2a = Ridge(alpha=1.0).fit(vh_f[:, None], a_fit)
    lin_v2b = Ridge(alpha=1.0).fit(vh_f[:, None], b_fit)
    pa_1d_lin = lin_v2a.predict(vh_t[:, None])
    pb_1d_lin = lin_v2b.predict(vh_t[:, None])
    # 1D Nonlinear (Poly2: [vh, vh^2, |vh|]) pure-vs-mixed classifier fitted on Set A full grid!
    phi_v_f = np.column_stack([vh_f, vh_f ** 2, np.abs(vh_f)])
    phi_v_t = np.column_stack([vh_t, vh_t ** 2, np.abs(vh_t)])
    clf_1d_nl = LogisticRegression(C=1.0).fit(phi_v_f[a_fit + b_fit >= 1], ((a_fit > 0) & (b_fit > 0))[a_fit + b_fit >= 1].astype(int))
    score_mix_1d_nl = clf_1d_nl.predict_proba(phi_v_t)[:, 1]

    # ---- Decoder 3: Naive Separate Univalent Ridge Probes (ZERO mixed training!) ----
    pr_a_sep = Ridge(alpha=50.0).fit(Xf[b_fit == 0], a_fit[b_fit == 0])
    pr_b_sep = Ridge(alpha=50.0).fit(Xf[a_fit == 0], b_fit[a_fit == 0])
    pa_sep = pr_a_sep.predict(Xt)
    pb_sep = pr_b_sep.predict(Xt)

    # ---- Decoder 4: Exact Contravariant Dual Univalent Decoder (ZERO mixed training!) ----
    # Inside Span(w_a, w_b) where w_a = pr_a_sep.coef_, w_b = pr_b_sep.coef_ (or diff-of-means):
    # Wait: even cleaner and exact! Compute the 2x2 Gram matrix of the univalent shifts (m30-m00)/3 and (m03-m00)/3!
    # For any x_c = (x - m00) = c_a * g_a + c_b * g_b + r_perp, the exact oblique dual coordinates [c_a, c_b] are:
    #   [c_a, c_b]^T = G^{-1} [g_a^T x_c, g_b^T x_c]^T  where G_ij = g_i^T g_j!
    # Notice: this uses ONLY (0,0), (a,0), (0,b) — ZERO mixed training data — AND analytically cancels shared e_s!
    m00 = Xf[(a_fit == 0) & (b_fit == 0)].mean(0)
    # Fit univalent mean shift vectors via OLS on univalent cells: x - m00 ≈ a * g_a (on b=0) and b * g_b (on a=0)
    idx_ua = (b_fit == 0)
    idx_ub = (a_fit == 0)
    X_ua = Xf[idx_ua] - m00
    X_ub = Xf[idx_ub] - m00
    g_a = (a_fit[idx_ua] @ X_ua) / (np.sum(a_fit[idx_ua] ** 2) + 1e-12)  # [D]
    g_b = (b_fit[idx_ub] @ X_ub) / (np.sum(b_fit[idx_ub] ** 2) + 1e-12)  # [D]
    G = np.array([[np.dot(g_a, g_a), np.dot(g_a, g_b)], [np.dot(g_b, g_a), np.dot(g_b, g_b)]], dtype=np.float64)
    # Also compute contravariant dual of the Ridge weight directions (regularized in D-dim!)
    G_inv = np.linalg.inv(G + 1e-6 * np.eye(2))
    W_dual = np.vstack([g_a, g_b]).T @ G_inv  # [D, 2]: column 0 = dual_a (dot g_a=1, dot g_b=0), column 1 = dual_b!
    coords_dual_t = (Xt - m00) @ W_dual
    pa_dual, pb_dual = coords_dual_t[:, 0], coords_dual_t[:, 1]

    # Also test Joint Univalent-ONLY Ridge (fit Y=[a,b] on ALL 42 univalent cells uv_f simultaneously -> each column sees a=0..3 AND b=0..3 with ZERO mixed cells!)
    # Notice: on uv_f, for b=0..3, true a=0! So Ridge(Xf[uv_f], a_fit[uv_f]) explicitly penalizes firing on (0,b)!!
    pr_a_uvall = Ridge(alpha=50.0).fit(Xf[uv_f], a_fit[uv_f])
    pr_b_uvall = Ridge(alpha=50.0).fit(Xf[uv_f], b_fit[uv_f])
    pa_uvall = pr_a_uvall.predict(Xt)
    pb_uvall = pr_b_uvall.predict(Xt)

    # ---- Decoder 5: Joint Full-Grid 2D Bivariate Ridge (Upper Bound, fitted on Set A full grid) ----
    pr_a_full = Ridge(alpha=50.0).fit(Xf, a_fit)
    pr_b_full = Ridge(alpha=50.0).fit(Xf, b_fit)
    pa_full = pr_a_full.predict(Xt)
    pb_full = pr_b_full.predict(Xt)

    def summarize_decoder(pa, pb, mix_score=None):
        if mix_score is None:
            mix_score = np.minimum(pa, pb)
        # Slice 3: Mixed-Only (a>=1, b>=1)
        m_mix = (a_tst >= 1) & (b_tst >= 1)
        baa, bab, _ = ols_slopes_2var(pa[m_mix], a_tst[m_mix], b_tst[m_mix])
        bba, bbb, _ = ols_slopes_2var(pb[m_mix], a_tst[m_mix], b_tst[m_mix])
        xt_ab = float(bab / (baa + 1e-8)) if abs(baa) > 1e-4 else 0.0
        xt_ba = float(bba / (bbb + 1e-8)) if abs(bbb) > 1e-4 else 0.0

        # Slice 1: Iso-Valence Non-Neutral Pure vs Mixed (v == +1: (1,0) vs (2,1),(3,2) AND v == -1: (0,1) vs (1,2),(2,3))
        m_isov_p1 = (v_tst == 1)
        m_isov_m1 = (v_tst == -1)
        auc_isov_p1 = float(roc_auc_score(is_mix_tst[m_isov_p1], mix_score[m_isov_p1]))
        auc_isov_m1 = float(roc_auc_score(is_mix_tst[m_isov_m1], mix_score[m_isov_m1]))

        # Slice 2: Iso-Total-Activation Pure vs Mixed (s == 2: (2,0),(0,2) vs (1,1); s == 3: (3,0),(0,3) vs (2,1),(1,2))
        m_isos2 = (s_tst == 2)
        m_isos3 = (s_tst == 3)
        auc_isos2 = float(roc_auc_score(is_mix_tst[m_isos2], mix_score[m_isos2]))
        auc_isos3 = float(roc_auc_score(is_mix_tst[m_isos3], mix_score[m_isos3]))

        # Emotional-only Pure vs Mixed overall (s >= 1, excluding neutral (0,0)!)
        m_nz = (s_tst >= 1)
        auc_pure_vs_mix_nz = float(roc_auc_score(is_mix_tst[m_nz], mix_score[m_nz]))

        return {
            "mixed_r_a": round(float(np.corrcoef(pa[m_mix], a_tst[m_mix])[0, 1]) if np.std(pa[m_mix]) > 1e-6 else 0.0, 3),
            "mixed_r_b": round(float(np.corrcoef(pb[m_mix], b_tst[m_mix])[0, 1]) if np.std(pb[m_mix]) > 1e-6 else 0.0, 3),
            "xtalk_a_from_b": round(float(np.clip(xt_ab, -5.0, 5.0)), 3),
            "xtalk_b_from_a": round(float(np.clip(xt_ba, -5.0, 5.0)), 3),
            "r2_all_ab_mean": round(0.5 * (float(r2_score(a_tst, pa)) + float(r2_score(b_tst, pb))), 3),
            "auc_isoV_pm1_mean": round(0.5 * (auc_isov_p1 + auc_isov_m1), 3),
            "auc_isoS2_pure_vs_mix": round(auc_isos2, 3),
            "auc_isoS3_pure_vs_mix": round(auc_isos3, 3),
            "auc_all_nz_pure_vs_mix": round(auc_pure_vs_mix_nz, 3),
        }

    out = {
        "1_1D_Bipolar_Linear": summarize_decoder(pa_1d_lin, pb_1d_lin, mix_score=vh_t),
        "2_1D_Bipolar_Poly2_NL": summarize_decoder(pa_1d_lin, pb_1d_lin, mix_score=score_mix_1d_nl),
        "3_Naive_2x_Univalent": summarize_decoder(pa_sep, pb_sep),
        "4_Contravariant_Dual_Unival": summarize_decoder(pa_dual, pb_dual),
        "5_UnivalAll_Controlled_Ridge": summarize_decoder(pa_uvall, pb_uvall),
        "6_Joint_FullGrid_2D_Upper": summarize_decoder(pa_full, pb_full),
    }
    if label:
        print(f"  --- [{label}] Decoder Comparison (UNSEEN Test) ---", flush=True)
        for dk, dv in out.items():
            print(
                f"    {dk:28s} | Mix r=({dv['mixed_r_a']:+.2f},{dv['mixed_r_b']:+.2f}) XT=({dv['xtalk_a_from_b']:+.2f},{dv['xtalk_b_from_a']:+.2f}) | "
                f"IsoV(±1)={dv['auc_isoV_pm1_mean']:.3f} | IsoS2={dv['auc_isoS2_pure_vs_mix']:.3f} IsoS3={dv['auc_isoS3_pure_vs_mix']:.3f} | AllNZ={dv['auc_all_nz_pure_vs_mix']:.3f}",
                flush=True,
            )
    return out


def run_model(mkey, model_id, focus_layer, device, grid_rows, phys_rows, ortho_rows):
    t0 = time.time()
    print(f"\n================ EXP 41 [{mkey}]: {model_id} (L{focus_layer}) ================", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16).to(device).eval()
    bs = 16 if "7B" in model_id else 28

    @torch.no_grad()
    def extract_prefixed(texts):
        """Exact standardized prefix `Text: "{t}"` across ALL domains & splits!"""
        hs = []
        ps = [f'Text: "{t}"' for t in texts]
        for i in range(0, len(ps), bs):
            b = tok(ps[i:i + bs], padding=True, truncation=True, max_length=170, return_tensors="pt").to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(**b, output_hidden_states=True)
            hs.append(out.hidden_states[focus_layer][:, -1, :].float().cpu().numpy())
        return np.concatenate(hs, 0)

    # 1. Affect (Set A -> UNSEEN Set B & UNSEEN Set C!)
    rows_A = [r for r in grid_rows if r["split"] == "setA_dev"]
    rows_B = [r for r in grid_rows if r["split"] == "setB_unseen"]
    rows_C = [r for r in grid_rows if r["split"] == "setC_unseen_family"]

    HA = extract_prefixed([r["text"] for r in rows_A])
    HB = extract_prefixed([r["text"] for r in rows_B])
    HC = extract_prefixed([r["text"] for r in rows_C])
    pA, nA = np.array([r["p"] for r in rows_A], float), np.array([r["n"] for r in rows_A], float)
    pB, nB = np.array([r["p"] for r in rows_B], float), np.array([r["n"] for r in rows_B], float)
    pC, nC = np.array([r["p"] for r in rows_C], float), np.array([r["n"] for r in rows_C], float)

    dec_setB = fit_and_eval_decoders(HA, pA, nA, HB, pB, nB, "Affect SetA -> UNSEEN SetB")
    dec_setC = fit_and_eval_decoders(HA, pA, nA, HC, pC, nC, "Affect SetA -> UNSEEN SetC (Low-Arousal Pos)")

    # 2. Non-Affective Controls (Dev 3 scenarios -> UNSEEN 3 test scenarios!)
    def split_ctrl(rows):
        scs = list(dict.fromkeys(r["scenario_id"] for r in rows))
        dev_s = set(scs[:len(scs) // 2])
        r_d = [r for r in rows if r["scenario_id"] in dev_s]
        r_t = [r for r in rows if r["scenario_id"] not in dev_s]
        return r_d, r_t

    ph_d, ph_t = split_ctrl(phys_rows)
    or_d, or_t = split_ctrl(ortho_rows)
    dec_phys = fit_and_eval_decoders(
        extract_prefixed([r["text"] for r in ph_d]), np.array([r["a"] for r in ph_d], float), np.array([r["b"] for r in ph_d], float),
        extract_prefixed([r["text"] for r in ph_t]), np.array([r["a"] for r in ph_t], float), np.array([r["b"] for r in ph_t], float),
        "Non-Affect Physical Antonyms",
    )
    dec_ortho = fit_and_eval_decoders(
        extract_prefixed([r["text"] for r in or_d]), np.array([r["a"] for r in or_d], float), np.array([r["b"] for r in or_d], float),
        extract_prefixed([r["text"] for r in or_t]), np.array([r["a"] for r in or_t], float), np.array([r["b"] for r in or_t], float),
        "Non-Affect Visual×Acoustic Vivid",
    )

    # 3. Behavioral Iso-Valence (v=±1) & Iso-Activation (s=2, s=3) Pure-vs-Mixed on UNSEEN Set B & Set C!
    d_cands = [" 0", " 1", " 2", " 3"]
    d_vals = np.array([0.0, 1.0, 2.0, 3.0])

    def eval_beh_slices(rows, p_arr, n_arr, s_label):
        txts = [r["text"] for r in rows]
        v_arr = p_arr - n_arr
        s_arr = p_arr + n_arr
        is_mix = ((p_arr > 0) & (n_arr > 0)).astype(int)
        bp = score_candidates_exact(model, tok, [UNIFIED_PROMPTS["T_pos"](t) for t in txts], d_cands, device, bs=bs) @ d_vals
        bn = score_candidates_exact(model, tok, [UNIFIED_PROMPTS["T_neg"](t) for t in txts], d_cands, device, bs=bs) @ d_vals
        bv = score_candidates_exact(model, tok, [UNIFIED_PROMPTS["T_bip"](t) for t in txts], d_cands, device, bs=bs) @ d_vals
        bm = score_candidates_exact(model, tok, [UNIFIED_PROMPTS["T_mix"](t) for t in txts], d_cands, device, bs=bs) @ d_vals
        bmin = np.minimum(bp, bn)

        res = {}
        for nm, arr in [("Beh_minPN", bmin), ("Beh_Tmix", bm), ("Beh_Tbip", bv)]:
            auc_v1 = 0.5 * (float(roc_auc_score(is_mix[v_arr == 1], arr[v_arr == 1])) + float(roc_auc_score(is_mix[v_arr == -1], arr[v_arr == -1])))
            auc_s2 = float(roc_auc_score(is_mix[s_arr == 2], arr[s_arr == 2]))
            auc_s3 = float(roc_auc_score(is_mix[s_arr == 3], arr[s_arr == 3]))
            auc_nz = float(roc_auc_score(is_mix[s_arr >= 1], arr[s_arr >= 1]))
            res[nm] = {
                "auc_isoV_pm1": round(auc_v1, 3),
                "auc_isoS2": round(auc_s2, 3),
                "auc_isoS3": round(auc_s3, 3),
                "auc_all_nz": round(auc_nz, 3),
                "mean_pure_s3": round(float(np.mean(arr[(s_arr == 3) & (is_mix == 0)])), 3),
                "mean_mix_s3": round(float(np.mean(arr[(s_arr == 3) & (is_mix == 1)])), 3),
                "mean_pure_v1": round(float(np.mean(arr[(np.abs(v_arr) == 1) & (is_mix == 0)])), 3),
                "mean_mix_v1": round(float(np.mean(arr[(np.abs(v_arr) == 1) & (is_mix == 1)])), 3),
            }
        print(
            f"  [Beh {s_label}] min(P,N): IsoV(±1)={res['Beh_minPN']['auc_isoV_pm1']:.3f} IsoS2={res['Beh_minPN']['auc_isoS2']:.3f} IsoS3={res['Beh_minPN']['auc_isoS3']:.3f} | "
            f"T_mix: IsoV(±1)={res['Beh_Tmix']['auc_isoV_pm1']:.3f} IsoS2={res['Beh_Tmix']['auc_isoS2']:.3f} IsoS3={res['Beh_Tmix']['auc_isoS3']:.3f} (s=3 Pure={res['Beh_Tmix']['mean_pure_s3']:.2f} vs Mix={res['Beh_Tmix']['mean_mix_s3']:.2f})",
            flush=True,
        )
        return res

    beh_B = eval_beh_slices(rows_B, pB, nB, "SetB")
    beh_C = eval_beh_slices(rows_C, pC, nC, "SetC")

    del model
    torch.cuda.empty_cache()
    return {
        "model_id": model_id,
        "focus_layer": focus_layer,
        "elapsed_sec": round(time.time() - t0, 1),
        "decoders_affect_setB": dec_setB,
        "decoders_affect_setC": dec_setC,
        "decoders_phys_antonyms": dec_phys,
        "decoders_ortho_vivid": dec_ortho,
        "behavioral_slices_setB": beh_B,
        "behavioral_slices_setC": beh_C,
    }


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = json.load(open("data/esm_factorial_dataset.json", encoding="utf-8"))
    ctrls = json.load(open("experiments/exp37_acute_cone_specificity/non_affective_factorial_controls.json", encoding="utf-8"))
    os.makedirs("experiments/exp41_iso_activation_bivariate", exist_ok=True)
    out = {"elapsed_sec": 0.0, "models": {}}
    for mkey, mid, fl in MODELS:
        out["models"][mkey] = run_model(mkey, mid, fl, device, ds["grid_rows"], ctrls["physical_antonyms"], ctrls["orthogonal_vivid"])
        out["elapsed_sec"] = round(time.time() - t0, 1)
        with open("experiments/exp41_iso_activation_bivariate/exp41_iso_activation_bivariate_results.json", "w") as f:
            json.dump(out, f, indent=2)
    print(f"\nExp 41 COMPLETE in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
