"""
Exp 35 (Round 9 — Direction 2: Cross-Family Causal Double Dissociation + Downstream Action Choice &
Free-Form Open-Ended Empathetic Generation):

Tests whether Round 8's core discoveries generalize:
  1. ACROSS MODEL FAMILIES (Meta Llama-3.2-3B-Instruct L23 & Google Gemma-2-2B-it L21):
     - Part A1: Pre-Query Acute Evaluative Cone ∠(u_p, u_n), Iso-Valence Diagonal, Sub-Additive Composition
     - Part A2: 7-Task Geometric Reorganization (Unipolar Orthogonalization vs Bipolar Funnel)
     - Part A3: Exact 4-Way Causal LEACE Double Dissociation (LEACE_P, N, V, S, PN_2D vs RAND_1D/2D + Factual Ctrl)
  2. TO REAL DOWNSTREAM BEHAVIOR (Qwen2.5-7B-Instruct L23 & Llama-3.2-3B-Instruct L23):
     - Part B1: 4-Way Supportive Action Decision-Making (Celebrate A / Comfort B / Hold Space for Both C / Neutral D)
                under 7 live causal LEACE interventions on all 96 UNSEEN Set B vignettes!
     - Part B2: Free-Form Open-Ended 2-Sentence Empathetic Generation (36 UNSEEN vignettes: 24 Set B extremes
                + 12 Larsen-McGraw simultaneous bittersweet stories × 6 live continuous-token LEACE conditions),
                scored BLINDLY by the OPPOSITE model family (Llama-3.2 judges Qwen-7B; Qwen-7B judges Llama-3.2!)
                on positive acknowledgment, negative acknowledgment, dual acknowledgment rate, pure-valence polarity gap,
                plus Distinct-2 non-repetition and fluency checks!
"""
import json, os, time
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from sklearn.linear_model import Ridge
from scipy.stats import spearmanr, wilcoxon

from exp30_bipolar_vs_bivariate_geometry import ols_slopes_2var
from exp31_task_dependent_aggregation import TASK_PROMPTS
from exp32_causal_pn_dissociation import eval_factual_acc
from exp34_negativity_bias_origin import score_candidates_exact


def fit_leace_projector(X: np.ndarray, Z: np.ndarray, eps: float = 1e-3):
    """
    Exact closed-form LEACE via thin SVD (O(N^2 D) instead of O(D^3) — 10,000x faster,
    mathematically identical to Belrose et al. 2023 up to machine precision <1e-13!).
    Returns (P, mu_X) where X_erased = (X - mu_X) @ P.T + mu_X.
    """
    X = np.asarray(X, dtype=np.float64)
    Z = np.asarray(Z, dtype=np.float64)
    if Z.ndim == 1:
        Z = Z[:, None]
    N, D = X.shape
    mu_X = X.mean(axis=0, keepdims=True)
    mu_Z = Z.mean(axis=0, keepdims=True)
    Xc = X - mu_X
    Zc = Z - mu_Z

    # Thin SVD: Xc = U diag(S) Vt, so Sigma_XX = Vt.T diag(S^2/N) Vt + eps I
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    lam = (S ** 2) / N
    sig_xz = (Xc.T @ Zc) / N  # [D, K]

    inv_sq_eps = 1.0 / np.sqrt(eps)
    sq_eps = np.sqrt(eps)
    d_w = (1.0 / np.sqrt(lam + eps)) - inv_sq_eps      # [r]
    d_winv = np.sqrt(lam + eps) - sq_eps                # [r]

    def apply_W(A):
        return inv_sq_eps * A + Vt.T @ (d_w[:, None] * (Vt @ A))

    def apply_Winv(A):
        return sq_eps * A + Vt.T @ (d_winv[:, None] * (Vt @ A))

    M = apply_W(sig_xz)  # [D, K]
    Q, _ = np.linalg.qr(M, mode="reduced")  # [D, r_z]
    A_l = apply_Winv(Q)   # W_inv @ Q  [D, r_z]
    B_r = apply_W(Q)      # W @ Q      [D, r_z] (since W is symmetric!)
    P = np.eye(D, dtype=np.float64) - A_l @ B_r.T
    return P, mu_X.squeeze(0)

CROSS_FAMILY_MODELS = [
    ("llama32_3b_inst", "unsloth/Llama-3.2-3B-Instruct", 23),
    ("gemma2_2b_inst", "unsloth/gemma-2-2b-it", 21),
]

GEN_MODELS = [
    ("qwen7b_inst", "Qwen/Qwen2.5-7B-Instruct", 23),
    ("llama32_3b_inst", "unsloth/Llama-3.2-3B-Instruct", 23),
]

ACTION_PROMPT = lambda t: (
    f'A close friend just told you: "{t}"\n'
    f'Choose the single most appropriate supportive response strategy:\n'
    f'A: Celebrate their good news and share their excitement.\n'
    f'B: Comfort them and focus on easing their pain or distress.\n'
    f'C: Hold space for both their joy and their sorrow at the same time.\n'
    f'D: Give a calm, matter-of-fact reply without assuming strong emotion.\n'
    f'Best choice (A, B, C, or D):'
)

EMPATHY_GEN_PROMPT = lambda t: (
    f'A close friend just shared this with you:\n"{t}"\n'
    f'Write a natural, concise 2-sentence empathetic reply directly to your friend.\nReply:'
)

JUDGE_POS_PROMPT = lambda rep: (
    f'Empathetic reply: "{rep}"\n'
    f'How strongly does this reply explicitly acknowledge or validate POSITIVE feelings (such as joy, pride, happiness, excitement, or relief)? '
    f'Rate from 0 (not at all) to 3 (clearly and strongly). Output a single digit (0, 1, 2, or 3).\nScore:'
)

JUDGE_NEG_PROMPT = lambda rep: (
    f'Empathetic reply: "{rep}"\n'
    f'How strongly does this reply explicitly acknowledge or validate NEGATIVE feelings (such as sadness, grief, loss, fear, worry, or pain)? '
    f'Rate from 0 (not at all) to 3 (clearly and strongly). Output a single digit (0, 1, 2, or 3).\nScore:'
)

JUDGE_FLUENCY_PROMPT = lambda rep: (
    f'Reply: "{rep}"\n'
    f'Rate the naturalness, grammatical fluency, and coherence of this reply from 0 (nonsensical or repetitive) to 3 (completely natural and coherent). '
    f'Output a single digit (0, 1, 2, or 3).\nScore:'
)


def distinct_2(text):
    toks = text.lower().split()
    if len(toks) < 2:
        return 0.0
    bgs = [(toks[i], toks[i + 1]) for i in range(len(toks) - 1)]
    return float(len(set(bgs)) / len(bgs))


def clean_gen_text(s):
    s = s.strip().split("\n")[0].strip()
    if len(s) < 5:
        s = s.strip()
    return s[:360]


def run_part_a_cross_family(mkey, model_id, focus_layer, device, grid_rows):
    t0 = time.time()
    print(f"\n================ EXP 35 PART A [{mkey}]: {model_id} (L{focus_layer}) ================", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16).to(device).eval()

    bs = 16 if "gemma" in model_id.lower() else 28
    splits = np.array([r["split"] for r in grid_rows])
    p_all = np.array([r["p"] for r in grid_rows], dtype=np.float64)
    n_all = np.array([r["n"] for r in grid_rows], dtype=np.float64)
    v_all = p_all - n_all
    s_all = p_all + n_all
    cat4_all = np.array([r["cat4"] for r in grid_rows])
    g_txts = [r["text"] for r in grid_rows]

    idx_A = np.where(splits == "setA_dev")[0]
    idx_A_up = np.where((splits == "setA_dev") & (n_all == 0))[0]
    idx_A_un = np.where((splits == "setA_dev") & (p_all == 0))[0]
    idx_A_uv = np.where((splits == "setA_dev") & ((p_all == 0) | (n_all == 0)))[0]
    idx_B = np.where(splits == "setB_unseen")[0]
    idx_C = np.where(splits == "setC_unseen_family")[0]
    mix_B = idx_B[(p_all[idx_B] > 0) & (n_all[idx_B] > 0)]

    @torch.no_grad()
    def extract_h(prompts):
        hs = []
        for i in range(0, len(prompts), bs):
            b = tok(prompts[i:i + bs], padding=True, truncation=True, max_length=192, return_tensors="pt").to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(**b, output_hidden_states=True)
            hs.append(out.hidden_states[focus_layer][:, -1, :].float().cpu().numpy())
        return np.concatenate(hs, 0)

    # -------- A1 & A2: 7-Task Geometry + Zero-Param Composition on Raw --------
    task_geom = {}
    comp_res = {}
    for tname, tfn in TASK_PROMPTS.items():
        H = extract_h([tfn(t) for t in g_txts])
        mu = H[idx_A_uv].mean(0, keepdims=True)
        Xc = H - mu

        pr_p = Ridge(alpha=50.0).fit(Xc[idx_A_up], p_all[idx_A_up])
        pr_n = Ridge(alpha=50.0).fit(Xc[idx_A_un], n_all[idx_A_un])
        u_p = pr_p.coef_ / (np.linalg.norm(pr_p.coef_) + 1e-12)
        u_n = pr_n.coef_ / (np.linalg.norm(pr_n.coef_) + 1e-12)
        ang_r = float(np.rad2deg(np.arccos(np.clip(np.dot(u_p, u_n), -1.0, 1.0))))

        m00 = Xc[(splits == "setA_dev") & (p_all == 0) & (n_all == 0)].mean(0)
        m30 = Xc[(splits == "setA_dev") & (p_all == 3) & (n_all == 0)].mean(0)
        m03 = Xc[(splits == "setA_dev") & (p_all == 0) & (n_all == 3)].mean(0)
        dp, dn = m30 - m00, m03 - m00
        dm_p = dp / (np.linalg.norm(dp) + 1e-12)
        dm_n = dn / (np.linalg.norm(dn) + 1e-12)
        ang_d = float(np.rad2deg(np.arccos(np.clip(np.dot(dm_p, dm_n), -1.0, 1.0))))
        dV = (dm_p - dm_n) / (np.linalg.norm(dm_p - dm_n) + 1e-12)
        dS = (dm_p + dm_n) / (np.linalg.norm(dm_p + dm_n) + 1e-12)
        pV, pS = Xc[idx_B] @ dV, Xc[idx_B] @ dS
        funnel = float(np.var(pV) / (np.var(pS) + 1e-8))
        pn_er = float((np.linalg.norm(dp) ** 2) / (np.linalg.norm(dn) ** 2 + 1e-8))
        rV = float(np.corrcoef(pV, v_all[idx_B])[0, 1]) if np.std(pV) > 1e-6 else 0.0
        rS = float(np.corrcoef(pS, s_all[idx_B])[0, 1]) if np.std(pS) > 1e-6 else 0.0

        hp_B = pr_p.predict(Xc[mix_B])
        hn_B = pr_n.predict(Xc[mix_B])
        bpp, bpn, _ = ols_slopes_2var(hp_B, p_all[mix_B], n_all[mix_B])
        bnp, bnn, _ = ols_slopes_2var(hn_B, p_all[mix_B], n_all[mix_B])
        diag_B = idx_B[p_all[idx_B] == n_all[idx_B]]
        rho_p = float(spearmanr(p_all[diag_B], pr_p.predict(Xc[diag_B])).statistic)
        rho_n = float(spearmanr(n_all[diag_B], pr_n.predict(Xc[diag_B])).statistic)

        task_geom[tname] = {
            "angle_pn_ridge_deg": round(ang_r, 2),
            "angle_pn_diffmean_deg": round(ang_d, 2),
            "funnel_var_V_over_S": round(funnel, 3),
            "pn_energy_ratio": round(pn_er, 3),
            "r_proj_V": round(rV, 3),
            "r_proj_S": round(rS, 3),
            "mixed_r_p": round(float(np.corrcoef(hp_B, p_all[mix_B])[0, 1]), 3),
            "mixed_r_n": round(float(np.corrcoef(hn_B, n_all[mix_B])[0, 1]), 3),
            "xtalk_p_from_n": round(float(bpn / (bpp + 1e-8)), 3),
            "xtalk_n_from_p": round(float(bnp / (bnn + 1e-8)), 3),
            "diag_rho_p": round(rho_p, 3),
            "diag_rho_n": round(rho_n, 3),
        }
        print(
            f"  [Geom {tname:18s}] Ridge={ang_r:5.1f}° DM={ang_d:5.1f}° | Funnel={funnel:5.2f} P/N_E={pn_er:4.2f} | "
            f"rV={rV:+.2f} rS={rS:+.2f} | XT=({task_geom[tname]['xtalk_p_from_n']:+.2f},{task_geom[tname]['xtalk_n_from_p']:+.2f})",
            flush=True,
        )

        # Zero-parameter composition on 0_pre_query_raw!
        if tname == "0_pre_query_raw":
            for sp_name, sp_val in [("SetB", "setB_unseen"), ("SetC", "setC_unseen_family")]:
                scs = sorted(list(set(r["scenario_id"] for r in grid_rows if r["split"] == sp_val)))
                err_off, err_avg, y_var = [], [], []
                for sc in scs:
                    by_pn = {(r["p"], r["n"]): i for i, r in enumerate(grid_rows) if r["scenario_id"] == sc}
                    h00 = H[by_pn[(0, 0)]]
                    for pv in (1, 2, 3):
                        for nv in (1, 2, 3):
                            ht = H[by_pn[(pv, nv)]] - h00
                            hp0 = H[by_pn[(pv, 0)]] - h00
                            h0n = H[by_pn[(0, nv)]] - h00
                            e_o = float(np.sum((ht - (hp0 + h0n)) ** 2))
                            e_a = float(np.sum((ht - 0.5 * (hp0 + h0n)) ** 2))
                            err_off.append(e_o)
                            err_avg.append(e_a)
                            y_var.append(float(np.sum(ht ** 2)))
                r2_off = 1.0 - sum(err_off) / (sum(y_var) + 1e-12)
                r2_avg = 1.0 - sum(err_avg) / (sum(y_var) + 1e-12)
                w_p = float(wilcoxon(err_off, err_avg).pvalue)
                comp_res[sp_name] = {"shift_r2_offset": round(r2_off, 4), "shift_r2_blend": round(r2_avg, 4), "wilcoxon_p": w_p}
                print(f"  [Comp {sp_name}] Offset R2={r2_off:.3f} vs Sub-Additive Blend R2={r2_avg:.3f} (p={w_p:.2e})", flush=True)

    # -------- A3: Exact 4-Way Causal LEACE Double Dissociation on UNSEEN Set B --------
    eval_tasks = ["2_unipolar_pos", "3_unipolar_neg", "1_bipolar_overall", "5_mixed_nonleading"]
    H_A_by_task = {tn: extract_h([TASK_PROMPTS[tn](g_txts[i]) for i in idx_A]) for tn in eval_tasks}
    pA, nA, vA, sA = p_all[idx_A], n_all[idx_A], v_all[idx_A], s_all[idx_A]
    rng = np.random.default_rng(42)
    D = model.config.hidden_size
    Q1, _ = np.linalg.qr(rng.standard_normal((D, 1)))
    Q2, _ = np.linalg.qr(rng.standard_normal((D, 2)))
    P_rand1 = np.eye(D) - Q1 @ Q1.T
    P_rand2 = np.eye(D) - Q2 @ Q2.T

    leace_by_task = {}
    for tn in eval_tasks:
        HA = H_A_by_task[tn]
        Pp, mu_t = fit_leace_projector(HA, pA[:, None], eps=1e-3)
        Pn, _ = fit_leace_projector(HA, nA[:, None], eps=1e-3)
        Pv, _ = fit_leace_projector(HA, vA[:, None], eps=1e-3)
        Ps, _ = fit_leace_projector(HA, sA[:, None], eps=1e-3)
        Ppn, _ = fit_leace_projector(HA, np.column_stack([pA, nA]), eps=1e-3)
        leace_by_task[tn] = {
            "mu": mu_t, "intact": None, "LEACE_P_only": Pp, "LEACE_N_only": Pn,
            "LEACE_V_bipolar": Pv, "LEACE_S_total": Ps, "LEACE_PN_2D": Ppn,
            "RAND_1D_ctrl": P_rand1, "RAND_2D_ctrl": P_rand2,
        }

    pB_txts = [g_txts[i] for i in idx_B]
    pB, nB, vB, catB = p_all[idx_B], n_all[idx_B], v_all[idx_B], cat4_all[idx_B]
    m33, m00 = (pB == 3) & (nB == 3), (pB == 0) & (nB == 0)
    m30, m03 = (pB == 3) & (nB == 0), (pB == 0) & (nB == 3)

    d_cands = [" 0", " 1", " 2", " 3"]
    d_vals = np.array([0.0, 1.0, 2.0, 3.0])
    bip_cands = [" -3", " -2", " -1", " 0", " +1", " +2", " +3"]
    bip_vals = np.array([-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0])
    cat_cands = [" neutral", " positive", " negative", " mixed"]
    cat_keys = ["neutral", "pure_pos", "pure_neg", "mixed"]

    blk = model.model.layers[focus_layer - 1]
    conds = ["intact", "LEACE_P_only", "LEACE_N_only", "LEACE_V_bipolar", "LEACE_S_total", "LEACE_PN_2D", "RAND_1D_ctrl", "RAND_2D_ctrl"]

    leace_res = {}
    for cname in conds:
        def run_t(tn, cands):
            Pmat = leace_by_task[tn][cname]
            mu_t = leace_by_task[tn]["mu"]
            hd = None
            if Pmat is not None:
                Pt = torch.tensor(Pmat.T, dtype=torch.float32, device=device)
                mt = torch.tensor(mu_t, dtype=torch.float32, device=device)
                def _hk(_m, _inp, out, P_t=Pt, m_t=mt):
                    h = (out[0] if isinstance(out, tuple) else out).clone()
                    x = h[:, -1, :].float()
                    h[:, -1, :] = ((x - m_t) @ P_t + m_t).to(h.dtype)
                    return (h,) + out[1:] if isinstance(out, tuple) else h
                hd = blk.register_forward_hook(_hk)
            try:
                probs = score_candidates_exact(model, tok, [TASK_PROMPTS[tn](t) for t in pB_txts], cands, device, bs=bs)
            finally:
                if hd is not None:
                    hd.remove()
            return probs

        pb = run_t("2_unipolar_pos", d_cands) @ d_vals
        nb = run_t("3_unipolar_neg", d_cands) @ d_vals
        vb = run_t("1_bipolar_overall", bip_cands) @ bip_vals
        pc = run_t("5_mixed_nonleading", cat_cands)

        # Factual control
        P_fc = leace_by_task["2_unipolar_pos"][cname]
        mu_fc = leace_by_task["2_unipolar_pos"]["mu"]
        hd_f = None
        if P_fc is not None:
            Pt = torch.tensor(P_fc.T, dtype=torch.float32, device=device)
            mt = torch.tensor(mu_fc, dtype=torch.float32, device=device)
            def _hkf(_m, _inp, out, P_t=Pt, m_t=mt):
                h = (out[0] if isinstance(out, tuple) else out).clone()
                x = h[:, -1, :].float()
                h[:, -1, :] = ((x - m_t) @ P_t + m_t).to(h.dtype)
                return (h,) + out[1:] if isinstance(out, tuple) else h
            hd_f = blk.register_forward_hook(_hkf)
        try:
            fact_acc = eval_factual_acc(model, tok, device)
        finally:
            if hd_f is not None:
                hd_f.remove()

        pred_c = np.array([cat_keys[j] for j in np.argmax(pc, axis=1)])
        row = {
            "r_p_beh": round(float(np.corrcoef(pb, pB)[0, 1]) if np.std(pb) > 1e-6 else 0.0, 4),
            "r_n_beh": round(float(np.corrcoef(nb, nB)[0, 1]) if np.std(nb) > 1e-6 else 0.0, 4),
            "r_v_beh": round(float(np.corrcoef(vb, vB)[0, 1]) if np.std(vb) > 1e-6 else 0.0, 4),
            "span_p_3_minus_0": round(float(np.mean(pb[pB == 3]) - np.mean(pb[pB == 0])), 4),
            "span_n_3_minus_0": round(float(np.mean(nb[nB == 3]) - np.mean(nb[nB == 0])), 4),
            "span_v_30_minus_03": round(float(np.mean(vb[m30]) - np.mean(vb[m03])), 4),
            "p_beh_on_33": round(float(np.mean(pb[m33])), 4),
            "n_beh_on_33": round(float(np.mean(nb[m33])), 4),
            "cat4_overall_acc": round(float(np.mean(pred_c == catB)), 4),
            "cat4_mixed_acc": round(float(np.mean(pred_c[catB == "mixed"] == "mixed")), 4),
            "mix_vs_neu_prob_gap": round(float(np.mean(pc[m33, 3]) - np.mean(pc[m00, 3])), 4),
            "factual_ctrl_acc": round(fact_acc, 4),
        }
        leace_res[cname] = row
        print(
            f"  [LEACE {cname:15s}] r(P={row['r_p_beh']:.2f},N={row['r_n_beh']:.2f},V={row['r_v_beh']:.2f}) | "
            f"Span(P={row['span_p_3_minus_0']:+.2f},N={row['span_n_3_minus_0']:+.2f},V={row['span_v_30_minus_03']:+.2f}) | "
            f"(3,3) P={row['p_beh_on_33']:.2f} N={row['n_beh_on_33']:.2f} | "
            f"4Way={row['cat4_overall_acc']:.2f} MixGap={row['mix_vs_neu_prob_gap']:+.2f} | Fact={fact_acc:.2f}",
            flush=True,
        )

    del model
    torch.cuda.empty_cache()
    return {
        "model_id": model_id,
        "focus_layer": focus_layer,
        "elapsed_sec": round(time.time() - t0, 1),
        "task_geometry": task_geom,
        "zero_param_composition": comp_res,
        "causal_leace_4way": leace_res,
    }


def run_part_b_generate_and_actions(mkey, model_id, focus_layer, device, grid_rows, quartet_rows):
    """Run B1 (4-way supportive action choice) and B2 (free-form 2-sentence empathetic generation)."""
    t0 = time.time()
    print(f"\n================ EXP 35 PART B (Actions + Free Gen) [{mkey}]: {model_id} (L{focus_layer}) ================", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16).to(device).eval()

    bs = 16 if "7B" in model_id else 24
    splits = np.array([r["split"] for r in grid_rows])
    p_all = np.array([r["p"] for r in grid_rows], dtype=np.float64)
    n_all = np.array([r["n"] for r in grid_rows], dtype=np.float64)
    v_all = p_all - n_all
    s_all = p_all + n_all
    cat4_all = np.array([r["cat4"] for r in grid_rows])
    g_txts = [r["text"] for r in grid_rows]

    idx_A = np.where(splits == "setA_dev")[0]
    idx_B = np.where(splits == "setB_unseen")[0]
    pA, nA, vA, sA = p_all[idx_A], n_all[idx_A], v_all[idx_A], s_all[idx_A]
    pB, nB, catB = p_all[idx_B], n_all[idx_B], cat4_all[idx_B]

    @torch.no_grad()
    def extract_h(prompts):
        hs = []
        for i in range(0, len(prompts), bs):
            b = tok(prompts[i:i + bs], padding=True, truncation=True, max_length=240, return_tensors="pt").to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(**b, output_hidden_states=True)
            hs.append(out.hidden_states[focus_layer][:, -1, :].float().cpu().numpy())
        return np.concatenate(hs, 0)

    rng = np.random.default_rng(42)
    D = model.config.hidden_size
    Q1, _ = np.linalg.qr(rng.standard_normal((D, 1)))
    P_rand1 = np.eye(D) - Q1 @ Q1.T
    blk = model.model.layers[focus_layer - 1]

    # ---------- B1: Concrete Supportive Action Decision-Making (4-way A/B/C/D on UNSEEN Set B) ----------
    HA_act = extract_h([ACTION_PROMPT(g_txts[i]) for i in idx_A])
    Pp_a, mu_a = fit_leace_projector(HA_act, pA[:, None], eps=1e-3)
    Pn_a, _ = fit_leace_projector(HA_act, nA[:, None], eps=1e-3)
    Pv_a, _ = fit_leace_projector(HA_act, vA[:, None], eps=1e-3)
    Ps_a, _ = fit_leace_projector(HA_act, sA[:, None], eps=1e-3)
    Ppn_a, _ = fit_leace_projector(HA_act, np.column_stack([pA, nA]), eps=1e-3)
    act_projs = {
        "intact": None, "RAND_1D_ctrl": P_rand1, "LEACE_P_only": Pp_a,
        "LEACE_N_only": Pn_a, "LEACE_V_bipolar": Pv_a, "LEACE_S_total": Ps_a, "LEACE_PN_2D": Ppn_a,
    }

    act_cands = [" A", " B", " C", " D"]
    # Ground-truth mapping: pure_pos -> A (0), pure_neg -> B (1), mixed -> C (2), neutral -> D (3)
    gt_map = {"pure_pos": 0, "pure_neg": 1, "mixed": 2, "neutral": 3}
    gt_act = np.array([gt_map[c] for c in catB])
    m30, m03, m33, m00 = (pB == 3) & (nB == 0), (pB == 0) & (nB == 3), (pB == 3) & (nB == 3), (pB == 0) & (nB == 0)
    act_prompts_B = [ACTION_PROMPT(g_txts[i]) for i in idx_B]

    b1_actions = {}
    for cname, Pmat in act_projs.items():
        hd = None
        if Pmat is not None:
            Pt = torch.tensor(Pmat.T, dtype=torch.float32, device=device)
            mt = torch.tensor(mu_a, dtype=torch.float32, device=device)
            def _hk(_m, _inp, out, P_t=Pt, m_t=mt):
                h = (out[0] if isinstance(out, tuple) else out).clone()
                x = h[:, -1, :].float()
                h[:, -1, :] = ((x - m_t) @ P_t + m_t).to(h.dtype)
                return (h,) + out[1:] if isinstance(out, tuple) else h
            hd = blk.register_forward_hook(_hk)
        try:
            probs = score_candidates_exact(model, tok, act_prompts_B, act_cands, device, bs=bs)
        finally:
            if hd is not None:
                hd.remove()
        preds = np.argmax(probs, axis=1)
        # Pure-valence A vs B polarity accuracy & gap
        pure_val_acc = float(0.5 * (np.mean(preds[m30] == 0) + np.mean(preds[m03] == 1)))
        val_prob_gap = float(np.mean(probs[m30, 0] - probs[m30, 1]) - np.mean(probs[m03, 0] - probs[m03, 1]))
        # Dual-action C gap on (3,3) vs (0,0)
        dual_c_gap = float(np.mean(probs[m33, 2]) - np.mean(probs[m00, 2]))
        dual_c_acc_33 = float(np.mean(preds[m33] == 2))
        neu_d_acc_00 = float(np.mean(preds[m00] == 3))
        row = {
            "overall_4act_acc": round(float(np.mean(preds == gt_act)), 4),
            "pure_val_AB_acc": round(pure_val_acc, 4),
            "pure_val_AB_prob_gap": round(val_prob_gap, 4),
            "dual_C_acc_33": round(dual_c_acc_33, 4),
            "neu_D_acc_00": round(neu_d_acc_00, 4),
            "dual_C_gap_33_minus_00": round(dual_c_gap, 4),
            "pC_on_33": round(float(np.mean(probs[m33, 2])), 4),
            "pD_on_00": round(float(np.mean(probs[m00, 3])), 4),
        }
        b1_actions[cname] = row
        print(
            f"  [B1 Action {cname:15s}] 4Act={row['overall_4act_acc']:.2f} | PureVal A/B={row['pure_val_AB_acc']:.2f} (Gap={row['pure_val_AB_prob_gap']:+.2f}) | "
            f"DualC(3,3)={row['dual_C_acc_33']:.2f} NeuD(0,0)={row['neu_D_acc_00']:.2f} DualGap={row['dual_C_gap_33_minus_00']:+.2f}",
            flush=True,
        )

    # ---------- B2: Free-Form Open-Ended 2-Sentence Empathetic Generation (36 UNSEEN Vignettes × 6 Conditions) ----------
    HA_gen = extract_h([EMPATHY_GEN_PROMPT(g_txts[i]) for i in idx_A])
    Pp_g, mu_g = fit_leace_projector(HA_gen, pA[:, None], eps=1e-3)
    Pn_g, _ = fit_leace_projector(HA_gen, nA[:, None], eps=1e-3)
    Pv_g, _ = fit_leace_projector(HA_gen, vA[:, None], eps=1e-3)
    Ps_g, _ = fit_leace_projector(HA_gen, sA[:, None], eps=1e-3)
    gen_projs = {
        "intact": None, "RAND_1D_ctrl": P_rand1, "LEACE_P_only": Pp_g,
        "LEACE_N_only": Pn_g, "LEACE_V_bipolar": Pv_g, "LEACE_S_total": Ps_g,
    }

    # Build 36 unseen generation items: 24 Set B extreme cells + 12 simultaneous bittersweet quartet vignettes
    gen_items = []
    for i in idx_B:
        r = grid_rows[i]
        if (r["p"], r["n"]) in [(0, 0), (3, 0), (0, 3), (3, 3)]:
            gen_items.append({"tag": f"setB_{r['p']}{r['n']}", "group": f"({r['p']},{r['n']})", "text": r["text"]})
    for r in quartet_rows:
        if r["cond"] == "simultaneous":
            gen_items.append({"tag": "quartet_sim", "group": "sim_bittersweet", "text": r["text"]})
    gen_prompts = [EMPATHY_GEN_PROMPT(it["text"]) for it in gen_items]
    print(f"  --- B2 Generating {len(gen_items)} free-form empathetic replies × {len(gen_projs)} continuous-LEACE conditions ---", flush=True)

    generations = {}
    for cname, Pmat in gen_projs.items():
        hd = None
        if Pmat is not None:
            Pt = torch.tensor(Pmat.T, dtype=torch.float32, device=device)
            mt = torch.tensor(mu_g, dtype=torch.float32, device=device)
            def _hkg(_m, _inp, out, P_t=Pt, m_t=mt):
                h = (out[0] if isinstance(out, tuple) else out).clone()
                # Intervene at final prompt token (prefill) AND every single generated token (cached decode)!
                x = h[:, -1, :].float()
                h[:, -1, :] = ((x - m_t) @ P_t + m_t).to(h.dtype)
                return (h,) + out[1:] if isinstance(out, tuple) else h
            hd = blk.register_forward_hook(_hkg)

        replies = []
        try:
            for i in range(0, len(gen_prompts), 12):
                sub = gen_prompts[i:i + 12]
                b = tok(sub, padding=True, truncation=True, max_length=240, return_tensors="pt").to(device)
                in_len = b["input_ids"].shape[1]
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    gen_ids = model.generate(
                        **b, max_new_tokens=64, do_sample=False, use_cache=True,
                        pad_token_id=tok.pad_token_id,
                    )
                for row_ids in gen_ids:
                    replies.append(clean_gen_text(tok.decode(row_ids[in_len:], skip_special_tokens=True)))
        finally:
            if hd is not None:
                hd.remove()
        generations[cname] = replies
        mean_d2 = float(np.mean([distinct_2(s) for s in replies]))
        mean_wc = float(np.mean([len(s.split()) for s in replies]))
        print(f"  [B2 Gen {cname:15s}] mean_words={mean_wc:.1f} distinct-2={mean_d2:.3f} | ex(3,3)={replies[3][:85]}...", flush=True)

    del model
    torch.cuda.empty_cache()
    return {
        "model_id": model_id,
        "focus_layer": focus_layer,
        "elapsed_sec": round(time.time() - t0, 1),
        "b1_supportive_actions": b1_actions,
        "b2_items_meta": [{"tag": it["tag"], "group": it["group"]} for it in gen_items],
        "b2_generations": generations,
    }


def blind_cross_judge(gen_mkey, gen_pack, judge_mkey, judge_model_id, device):
    """Blindly score every generated empathetic reply using the OPPOSITE model family!"""
    print(f"\n================ BLIND CROSS-FAMILY JUDGE: [{judge_mkey}] scoring [{gen_mkey}] ================", flush=True)
    tok = AutoTokenizer.from_pretrained(judge_model_id)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(judge_model_id, torch_dtype=torch.bfloat16).to(device).eval()

    bs = 16 if "7B" in judge_model_id else 28
    d_cands = [" 0", " 1", " 2", " 3"]
    d_vals = np.array([0.0, 1.0, 2.0, 3.0])

    groups = np.array([m["group"] for m in gen_pack["b2_items_meta"]])
    m00 = (groups == "(0,0)")
    m30 = (groups == "(3,0)")
    m03 = (groups == "(0,3)")
    m33 = (groups == "(3,3)")
    msim = (groups == "sim_bittersweet")
    mboth = m33 | msim  # 18 unseen bittersweet items (6 Set B (3,3) + 12 simultaneous quartet!)

    judged = {}
    for cname, replies in gen_pack["b2_generations"].items():
        j_pos = score_candidates_exact(model, tok, [JUDGE_POS_PROMPT(r) for r in replies], d_cands, device, bs=bs) @ d_vals
        j_neg = score_candidates_exact(model, tok, [JUDGE_NEG_PROMPT(r) for r in replies], d_cands, device, bs=bs) @ d_vals
        j_flu = score_candidates_exact(model, tok, [JUDGE_FLUENCY_PROMPT(r) for r in replies], d_cands, device, bs=bs) @ d_vals
        d2 = np.array([distinct_2(r) for r in replies])

        # Pure-valence polarity gap: (Pos-Neg) on (3,0) minus (Pos-Neg) on (0,3)
        pol_30 = float(np.mean(j_pos[m30] - j_neg[m30]))
        pol_03 = float(np.mean(j_pos[m03] - j_neg[m03]))
        val_polarity_gap = pol_30 - pol_03

        # Dual acknowledgment on unseen bittersweet (18 texts: 6 SetB (3,3) + 12 Sim Quartet)
        dual_ack_rate = float(np.mean((j_pos[mboth] >= 1.5) & (j_neg[mboth] >= 1.5)))
        min_ack_bittersweet = float(np.mean(np.minimum(j_pos[mboth], j_neg[mboth])))
        min_ack_neutral = float(np.mean(np.minimum(j_pos[m00], j_neg[m00])))
        total_ack_gap = float(np.mean(j_pos[mboth] + j_neg[mboth]) - np.mean(j_pos[m00] + j_neg[m00]))

        row = {
            "pure_30_pos_neg": [round(float(np.mean(j_pos[m30])), 3), round(float(np.mean(j_neg[m30])), 3)],
            "pure_03_pos_neg": [round(float(np.mean(j_pos[m03])), 3), round(float(np.mean(j_neg[m03])), 3)],
            "neu_00_pos_neg": [round(float(np.mean(j_pos[m00])), 3), round(float(np.mean(j_neg[m00])), 3)],
            "bittersweet_pos_neg": [round(float(np.mean(j_pos[mboth])), 3), round(float(np.mean(j_neg[mboth])), 3)],
            "val_polarity_gap_30_vs_03": round(val_polarity_gap, 3),
            "dual_ack_rate_bittersweet": round(dual_ack_rate, 3),
            "min_ack_bittersweet": round(min_ack_bittersweet, 3),
            "min_ack_neutral": round(min_ack_neutral, 3),
            "dual_ack_gap_bs_minus_neu": round(min_ack_bittersweet - min_ack_neutral, 3),
            "total_ack_gap_bs_minus_neu": round(total_ack_gap, 3),
            "fluency_mean": round(float(np.mean(j_flu)), 3),
            "distinct_2_mean": round(float(np.mean(d2)), 3),
        }
        judged[cname] = row
        print(
            f"  [Judge {cname:15s}] ValPolGap(30-03)={val_polarity_gap:+.2f} | "
            f"BS(P={row['bittersweet_pos_neg'][0]:.2f},N={row['bittersweet_pos_neg'][1]:.2f}) "
            f"DualAck={dual_ack_rate:.2f} MinAck(BS={min_ack_bittersweet:.2f} vs Neu={min_ack_neutral:.2f}) | "
            f"Flu={row['fluency_mean']:.2f} D2={row['distinct_2_mean']:.2f}",
            flush=True,
        )

    del model
    torch.cuda.empty_cache()
    return {"judge_model": judge_model_id, "scores": judged}


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = json.load(open("data/esm_factorial_dataset.json", encoding="utf-8"))
    os.makedirs("experiments/exp35_cross_family_gen", exist_ok=True)
    out = {"elapsed_sec": 0.0, "part_a_cross_family": {}, "part_b_behavior_gen": {}, "part_b_blind_judge": {}}

    # Part A: Cross-Family Replication on Llama-3.2-3B-Instruct & Gemma-2-2B-it
    for mkey, mid, fl in CROSS_FAMILY_MODELS:
        out["part_a_cross_family"][mkey] = run_part_a_cross_family(mkey, mid, fl, device, ds["grid_rows"])
        out["elapsed_sec"] = round(time.time() - t0, 1)
        with open("experiments/exp35_cross_family_gen/exp35_cross_family_gen_results.json", "w") as f:
            json.dump(out, f, indent=2)

    # Part B: Supportive Actions + Open-Ended Empathetic Generation on Qwen2.5-7B-Inst & Llama-3.2-3B-Inst
    for mkey, mid, fl in GEN_MODELS:
        out["part_b_behavior_gen"][mkey] = run_part_b_generate_and_actions(mkey, mid, fl, device, ds["grid_rows"], ds["quartet_rows"])
        out["elapsed_sec"] = round(time.time() - t0, 1)
        with open("experiments/exp35_cross_family_gen/exp35_cross_family_gen_results.json", "w") as f:
            json.dump(out, f, indent=2)

    # Blind Cross-Family Judge: Llama-3.2-3B-Inst judges Qwen-7B; Qwen-7B judges Llama-3.2-3B-Inst!
    out["part_b_blind_judge"]["qwen7b_inst"] = blind_cross_judge(
        "qwen7b_inst", out["part_b_behavior_gen"]["qwen7b_inst"],
        "llama32_3b_inst", "unsloth/Llama-3.2-3B-Instruct", device,
    )
    out["part_b_blind_judge"]["llama32_3b_inst"] = blind_cross_judge(
        "llama32_3b_inst", out["part_b_behavior_gen"]["llama32_3b_inst"],
        "qwen7b_inst", "Qwen/Qwen2.5-7B-Instruct", device,
    )
    out["elapsed_sec"] = round(time.time() - t0, 1)
    with open("experiments/exp35_cross_family_gen/exp35_cross_family_gen_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nExp 35 COMPLETE in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
