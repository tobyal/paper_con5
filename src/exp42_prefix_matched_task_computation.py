"""
Exp 42 (Round 11 — Direction B: Prefix-Matched Unified Coordinate System & How Task Queries De-Tangle P/N):
Fixes the Exp 38 raw-vs-prefix mismatch by establishing ONE exact prefix-matched reference (`Text: "{t}"`)
and unifying ALL 5 tasks onto the EXACT SAME 0..3 single-digit answer format, each with TWO distinct
paraphrase wordings (Wording A & Wording B) to prove wording invariance!

Core Scientific Question:
"Once a task query arrives, HOW does the model convert tangled pre-query P/N information into
cleanly separated conditional readouts?"

Distinguishes 3 Computational Mechanisms:
  - M_A (Linear Re-Weighting / Alignment): P and N are already cleanly separable pre-query via the
    contravariant/controlled decoder, and the query primarily routes & aligns the queried combination
    (P, N, V, S, or Mixed) onto the model's fixed unembedding score axis w_score = W_U["3"] - W_U["0"].
  - M_B (Active Denoising / Conditional SNR Boost): Post-query layers actively increase optimal
    conditional decodability (higher r_opt, higher iso-valence & iso-activation pure-vs-mixed AUC,
    and sharply lower naive cross-talk) compared to pre-query narrative_end.
  - M_C (Prompt-Wording Artifact): Changing the wording breaks the readout direction (cos(W_A, W_B) ≈ 0).

Evaluates across 3 Core Models (Qwen2.5-7B-Inst, Qwen2.5-3B-Inst, Llama-3.2-3B-Inst) + Qwen2.5-3B-Base:
  1. Exact Causal-Mask Prefix Match Sanity Check (||H(narr_end, task) - H(narr_end, prefix)|| == 0).
  2. Wording-A vs. Wording-B Readout Alignment & Zero-Shot Probe Transfer across all 5 unified 0..3 tasks.
  3. Pre-Query (narrative_end) vs. Post-Query (answer_readout) De-Tangling Audit:
     - Naive univalent cross-talk drop (XTalk P<-N, N<-P),
     - Controlled univalent & full-grid conditional decodability (r_p, r_n, r_v, r_s, IsoV±1 AUC, IsoS3 AUC),
     - Direct alignment of each task's native readout axis with the FIXED unembedding score axis w_score!
  4. Layerwise Trajectory (l=1..L) of w_score alignment & conditional decodability for all 5 unified tasks!
"""
import json, os, time
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score

from exp30_bipolar_vs_bivariate_geometry import ols_slopes_2var
from exp34_negativity_bias_origin import get_digit_token_ids
from exp41_iso_activation_bivariate_test import UNIFIED_PROMPTS

MODELS = [
    ("qwen7b_inst", "Qwen/Qwen2.5-7B-Instruct", 23),
    ("qwen3b_inst", "Qwen/Qwen2.5-3B-Instruct", 30),
    ("qwen3b_base", "Qwen/Qwen2.5-3B", 30),
    ("llama32_3b_inst", "unsloth/Llama-3.2-3B-Instruct", 23),
]

# Paraphrase Wording B for ALL 5 unified 0..3 tasks (identical prefix `Text: "{t}"\n` & identical 0..3 output!)
UNIFIED_PROMPTS_B = {
    "T_pos": lambda t: (
        f'Text: "{t}"\n'
        f'Focus exclusively on pleasant or positive emotions in the passage above, setting aside any negative aspects. '
        f'Give an intensity digit from 0 (absent) to 3 (maximum).\nScore:'
    ),
    "T_neg": lambda t: (
        f'Text: "{t}"\n'
        f'Focus exclusively on unpleasant or negative emotions in the passage above, setting aside any positive aspects. '
        f'Give an intensity digit from 0 (absent) to 3 (maximum).\nScore:'
    ),
    "T_bip": lambda t: (
        f'Text: "{t}"\n'
        f'Summarize the single overall net sentiment balance of the passage above from 0 (strongly negative) '
        f'to 3 (strongly positive), using 1 or 2 for mild or balanced sentiment.\nScore:'
    ),
    "T_tot": lambda t: (
        f'Text: "{t}"\n'
        f'Judge the overall amount of emotional charge present in the passage regardless of whether it is good or bad, '
        f'from 0 (flat neutral) to 3 (extremely charged).\nScore:'
    ),
    "T_mix": lambda t: (
        f'Text: "{t}"\n'
        f'Evaluate the degree of conflicting emotional coexistence (feeling both positive and negative at once) '
        f'from 0 (no conflict: neutral or single-sided) to 3 (intense opposing mixture).\nScore:'
    ),
}

TASK_TARGETS = {
    "T_pos": lambda p, n: p,
    "T_neg": lambda p, n: n,
    "T_bip": lambda p, n: p - n,
    "T_tot": lambda p, n: p + n,
    "T_mix": lambda p, n: np.minimum(p, n),
}


def eval_conditional_decoding(HA, pA, nA, HB, pB, nB, w_score_normed=None):
    """Comprehensive pre-query vs post-query de-tangling & conditional decodability audit."""
    uvA = (pA == 0) | (nA == 0)
    mu = HA[uvA].mean(0, keepdims=True)
    XcA, XcB = HA - mu, HB - mu
    vA, sA = pA - nA, pA + nA
    vB, sB = pB - nB, pB + nB
    mixB = (pB >= 1) & (nB >= 1)
    is_mixB = mixB.astype(int)

    # 1. Naive separate univalent Ridge (measures raw tangling / cross-talk!)
    pr_p_sep = Ridge(alpha=50.0).fit(XcA[nA == 0], pA[nA == 0])
    pr_n_sep = Ridge(alpha=50.0).fit(XcA[pA == 0], nA[pA == 0])
    hp_s, hn_s = pr_p_sep.predict(XcB), pr_n_sep.predict(XcB)
    bpp, bpn, _ = ols_slopes_2var(hp_s[mixB], pB[mixB], nB[mixB])
    bnp, bnn, _ = ols_slopes_2var(hn_s[mixB], pB[mixB], nB[mixB])
    xt_p_sep = float(np.clip(bpn / (bpp + 1e-8), -5, 5))
    xt_n_sep = float(np.clip(bnp / (bnn + 1e-8), -5, 5))

    # 2. Controlled Univalent-ALL Ridge (ZERO mixed training, penalizes cross-channel firing on pure opposite!)
    pr_p_uv = Ridge(alpha=50.0).fit(XcA[uvA], pA[uvA])
    pr_n_uv = Ridge(alpha=50.0).fit(XcA[uvA], nA[uvA])
    hp_u, hn_u = pr_p_uv.predict(XcB), pr_n_uv.predict(XcB)
    bpp2, bpn2, _ = ols_slopes_2var(hp_u[mixB], pB[mixB], nB[mixB])
    bnp2, bnn2, _ = ols_slopes_2var(hn_u[mixB], pB[mixB], nB[mixB])
    xt_p_uv = float(np.clip(bpn2 / (bpp2 + 1e-8), -5, 5))
    xt_n_uv = float(np.clip(bnp2 / (bnn2 + 1e-8), -5, 5))
    min_u = np.minimum(hp_u, hn_u)

    # 3. Optimal Full-Grid Linear Decoders (conditional SNR for P, N, V, S, min(P,N))
    pr_p_f = Ridge(alpha=50.0).fit(XcA, pA)
    pr_n_f = Ridge(alpha=50.0).fit(XcA, nA)
    pr_v_f = Ridge(alpha=50.0).fit(XcA, vA)
    pr_s_f = Ridge(alpha=50.0).fit(XcA, sA)
    pr_m_f = Ridge(alpha=50.0).fit(XcA, np.minimum(pA, nA))
    hp_f, hn_f = pr_p_f.predict(XcB), pr_n_f.predict(XcB)
    hv_f, hs_f, hm_f = pr_v_f.predict(XcB), pr_s_f.predict(XcB), pr_m_f.predict(XcB)

    auc_isov_u = 0.5 * (float(roc_auc_score(is_mixB[vB == 1], min_u[vB == 1])) + float(roc_auc_score(is_mixB[vB == -1], min_u[vB == -1])))
    auc_isos3_u = float(roc_auc_score(is_mixB[sB == 3], min_u[sB == 3]))
    auc_isov_f = 0.5 * (float(roc_auc_score(is_mixB[vB == 1], hm_f[vB == 1])) + float(roc_auc_score(is_mixB[vB == -1], hm_f[vB == -1])))
    auc_isos3_f = float(roc_auc_score(is_mixB[sB == 3], hm_f[sB == 3]))

    # 4. Direct fixed unembedding score-axis correlations (if w_score_normed provided!)
    wscore_corrs = {}
    if w_score_normed is not None:
        proj_w = XcB @ w_score_normed
        wscore_corrs = {
            "r_wscore_p_mix": round(float(np.corrcoef(proj_w[mixB], pB[mixB])[0, 1]), 3),
            "r_wscore_n_mix": round(float(np.corrcoef(proj_w[mixB], nB[mixB])[0, 1]), 3),
            "r_wscore_v_all": round(float(np.corrcoef(proj_w, vB)[0, 1]), 3),
            "r_wscore_s_all": round(float(np.corrcoef(proj_w, sB)[0, 1]), 3),
            "r_wscore_minPN_all": round(float(np.corrcoef(proj_w, np.minimum(pB, nB))[0, 1]), 3),
            "auc_wscore_isoS3": round(float(roc_auc_score(is_mixB[sB == 3], proj_w[sB == 3])), 3),
            "auc_wscore_isoV1": round(0.5 * (float(roc_auc_score(is_mixB[vB == 1], proj_w[vB == 1])) + float(roc_auc_score(is_mixB[vB == -1], proj_w[vB == -1]))), 3),
        }

    # Unit native directions for cross-wording / cross-task cosine comparisons
    def unit(x):
        return x / (np.linalg.norm(x) + 1e-12)

    return {
        "naive_r_mix": [round(float(np.corrcoef(hp_s[mixB], pB[mixB])[0, 1]), 3), round(float(np.corrcoef(hn_s[mixB], nB[mixB])[0, 1]), 3)],
        "naive_xtalk": [round(xt_p_sep, 3), round(xt_n_sep, 3)],
        "ctrl_unival_r_mix": [round(float(np.corrcoef(hp_u[mixB], pB[mixB])[0, 1]), 3), round(float(np.corrcoef(hn_u[mixB], nB[mixB])[0, 1]), 3)],
        "ctrl_unival_xtalk": [round(xt_p_uv, 3), round(xt_n_uv, 3)],
        "ctrl_unival_isoV1_auc": round(auc_isov_u, 3),
        "ctrl_unival_isoS3_auc": round(auc_isos3_u, 3),
        "full_r_p_n_mix": [round(float(np.corrcoef(hp_f[mixB], pB[mixB])[0, 1]), 3), round(float(np.corrcoef(hn_f[mixB], nB[mixB])[0, 1]), 3)],
        "full_r_v_s_min": [round(float(np.corrcoef(hv_f, vB)[0, 1]), 3), round(float(np.corrcoef(hs_f, sB)[0, 1]), 3), round(float(np.corrcoef(hm_f, np.minimum(pB, nB))[0, 1]), 3)],
        "full_isoV1_auc": round(auc_isov_f, 3),
        "full_isoS3_auc": round(auc_isos3_f, 3),
        "wscore_projection": wscore_corrs,
    }, {
        "pr_p_uv": pr_p_uv, "pr_n_uv": pr_n_uv, "pr_v_f": pr_v_f, "pr_s_f": pr_s_f, "pr_m_f": pr_m_f,
        "u_p": unit(pr_p_uv.coef_), "u_n": unit(pr_n_uv.coef_), "u_v": unit(pr_v_f.coef_), "u_s": unit(pr_s_f.coef_), "u_m": unit(pr_m_f.coef_),
        "mu": mu,
    }


def run_model(mkey, model_id, focus_layer, device, grid_rows):
    t0 = time.time()
    print(f"\n================ EXP 42 [{mkey}]: {model_id} (L{focus_layer}) ================", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16).to(device).eval()

    n_layers = model.config.num_hidden_layers
    bs = 16 if "7B" in model_id else 28
    _, d_tids = get_digit_token_ids(tok)
    W_u = model.lm_head.weight.detach().float().cpu().numpy()
    w_score = W_u[d_tids[3]] - W_u[d_tids[0]]
    w_score = w_score / (np.linalg.norm(w_score) + 1e-12)

    rows_A = [r for r in grid_rows if r["split"] == "setA_dev"]
    rows_B = [r for r in grid_rows if r["split"] == "setB_unseen"]
    txts_A = [r["text"] for r in rows_A]
    txts_B = [r["text"] for r in rows_B]
    pA, nA = np.array([r["p"] for r in rows_A], float), np.array([r["n"] for r in rows_A], float)
    pB, nB = np.array([r["p"] for r in rows_B], float), np.array([r["n"] for r in rows_B], float)

    @torch.no_grad()
    def extract_prefix_matched(prompt_fn, texts, is_prefix_only=False):
        """Returns (H_narr_end_focus [N, D], H_ans_all_layers [n_layers+1, N, D], H_ans_normed_focus [N, D])."""
        N = len(texts)
        D = model.config.hidden_size
        prompts = [prompt_fn(t) for t in texts]
        pos_n, pos_a = [], []
        for t, pr in zip(texts, prompts):
            ids_full = tok.encode(pr, add_special_tokens=True)
            ids_pref = tok.encode(f'Text: "{t}"', add_special_tokens=True)
            pn = len(ids_pref) - 1
            pa = len(ids_full) - 1
            pos_n.append(pn)
            pos_a.append(pa)

        H_n_foc = np.zeros((N, D), dtype=np.float32)
        H_a_all = np.zeros((n_layers + 1, N, D), dtype=np.float32)
        H_a_norm = np.zeros((N, D), dtype=np.float32)
        norm_mod = model.model.norm

        for i in range(0, N, bs):
            sub = prompts[i:i + bs]
            b = tok(sub, padding=True, truncation=True, max_length=200, return_tensors="pt").to(device)
            Bsz = b["input_ids"].shape[0]
            Tmax = b["input_ids"].shape[1]
            bi = torch.arange(Bsz, device=device)
            in_n = torch.tensor([min(x, Tmax - 1) for x in pos_n[i:i + Bsz]], device=device)
            in_a = torch.tensor([min(x, Tmax - 1) for x in pos_a[i:i + Bsz]], device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                hs = model(**b, output_hidden_states=True).hidden_states
                H_n_foc[i:i + Bsz] = hs[focus_layer][bi, in_n, :].float().cpu().numpy()
                # Normed final layer for exact w_score projection (and focus layer normed!)
                H_a_norm[i:i + Bsz] = norm_mod(hs[-1][bi, in_a, :]).float().cpu().numpy()
            for li in range(n_layers + 1):
                H_a_all[li, i:i + Bsz] = hs[li][bi, in_a, :].float().cpu().numpy()
        return H_n_foc, H_a_all, H_a_norm

    # Extract EXACT Prefix-Matched Reference (`Text: "{t}"`)
    pref_fn = lambda t: f'Text: "{t}"'
    Hn_pref_A, Ha_pref_A, _ = extract_prefix_matched(pref_fn, txts_A, True)
    Hn_pref_B, Ha_pref_B, Hnorm_pref_B = extract_prefix_matched(pref_fn, txts_B, True)

    # Extract ALL 5 Unified Tasks × 2 Paraphrase Wordings (W_A & W_B)
    task_names = ["T_pos", "T_neg", "T_bip", "T_tot", "T_mix"]
    data_A, data_B = {}, {}
    max_prefix_drift = 0.0
    for tn in task_names:
        for w_tag, pdict in [("A", UNIFIED_PROMPTS), ("B", UNIFIED_PROMPTS_B)]:
            key = f"{tn}_{w_tag}"
            HnA, HaA, _ = extract_prefix_matched(pdict[tn], txts_A)
            HnB, HaB, HnrmB = extract_prefix_matched(pdict[tn], txts_B)
            drift = float(np.max(np.abs(HnB - Hn_pref_B)))
            max_prefix_drift = max(max_prefix_drift, drift)
            data_A[key] = (HaA,)
            data_B[key] = (HaB, HnrmB)
    print(f"  [Sanity Check] Max causal-mask drift at narrative_end across all 10 prompts: {max_prefix_drift:.6f}", flush=True)

    # ==================== PART 1: PRE-QUERY vs POST-QUERY DE-TANGLING AT FOCUS LAYER ====================
    part1 = {}
    probes = {}
    st_pref, pr_pref = eval_conditional_decoding(Ha_pref_A[focus_layer], pA, nA, Ha_pref_B[focus_layer], pB, nB, w_score)
    part1["0_PREQUERY_PREFIX"] = st_pref
    probes["0_PREQUERY_PREFIX"] = pr_pref
    print(
        f"  [0_PREQUERY_PREFIX] NaiveXT={st_pref['naive_xtalk']} -> CtrlXT={st_pref['ctrl_unival_xtalk']} | "
        f"Ctrl r_mix={st_pref['ctrl_unival_r_mix']} IsoV1={st_pref['ctrl_unival_isoV1_auc']:.3f} IsoS3={st_pref['ctrl_unival_isoS3_auc']:.3f} | "
        f"Full r(V,S,min)={st_pref['full_r_v_s_min']}",
        flush=True,
    )

    for tn in task_names:
        for w_tag in ["A", "B"]:
            key = f"{tn}_{w_tag}"
            # Also evaluate exact final-layer normed w_score projection!
            st_k, pr_k = eval_conditional_decoding(data_A[key][0][focus_layer], pA, nA, data_B[key][0][focus_layer], pB, nB, w_score)
            # Replace wscore_projection with exact final-layer RMSNorm'd w_score!
            proj_final = data_B[key][1] @ w_score
            mixB = (pB >= 1) & (nB >= 1)
            is_mixB = mixB.astype(int)
            vB, sB = pB - nB, pB + nB
            st_k["final_wscore_r"] = {
                "r_p_mix": round(float(np.corrcoef(proj_final[mixB], pB[mixB])[0, 1]), 3),
                "r_n_mix": round(float(np.corrcoef(proj_final[mixB], nB[mixB])[0, 1]), 3),
                "r_v_all": round(float(np.corrcoef(proj_final, vB)[0, 1]), 3),
                "r_s_all": round(float(np.corrcoef(proj_final, sB)[0, 1]), 3),
                "r_minPN_all": round(float(np.corrcoef(proj_final, np.minimum(pB, nB))[0, 1]), 3),
                "auc_isoV1": round(0.5 * (float(roc_auc_score(is_mixB[vB == 1], proj_final[vB == 1])) + float(roc_auc_score(is_mixB[vB == -1], proj_final[vB == -1]))), 3),
                "auc_isoS3": round(float(roc_auc_score(is_mixB[sB == 3], proj_final[sB == 3])), 3),
            }
            part1[key] = st_k
            probes[key] = pr_k
            if w_tag == "A":
                fw = st_k["final_wscore_r"]
                print(
                    f"  [{key:17s}] NaiveXT={st_k['naive_xtalk']} -> CtrlXT={st_k['ctrl_unival_xtalk']} | "
                    f"Ctrl r_mix={st_k['ctrl_unival_r_mix']} IsoV1={st_k['ctrl_unival_isoV1_auc']:.3f} IsoS3={st_k['ctrl_unival_isoS3_auc']:.3f} | "
                    f"Final w_score r(p={fw['r_p_mix']:+.2f},n={fw['r_n_mix']:+.2f},v={fw['r_v_all']:+.2f},s={fw['r_s_all']:+.2f},min={fw['r_minPN_all']:+.2f})",
                    flush=True,
                )

    # ==================== PART 2: WORDING INVARIANCE (W_A vs W_B) & CROSS-TASK SHARED PROBE TRANSFER ====================
    wording_invariance = {}
    for tn in task_names:
        kA, kB = f"{tn}_A", f"{tn}_B"
        # Compare primary target probe of each task across Wording A vs Wording B!
        u_key = {"T_pos": "u_p", "T_neg": "u_n", "T_bip": "u_v", "T_tot": "u_s", "T_mix": "u_m"}[tn]
        p_key = {"T_pos": "pr_p_uv", "T_neg": "pr_n_uv", "T_bip": "pr_v_f", "T_tot": "pr_s_f", "T_mix": "pr_m_f"}[tn]
        cos_AB = float(np.dot(probes[kA][u_key], probes[kB][u_key]))
        cos_pref = float(np.dot(probes["0_PREQUERY_PREFIX"][u_key], probes[kA][u_key]))
        # Zero-shot transfer: fit probe on Wording A, apply directly to Wording B UNSEEN Set B!
        y_tgt = TASK_TARGETS[tn](pB, nB)
        XcB_B = data_B[kB][0][focus_layer] - probes[kB]["mu"]
        pred_A2B = probes[kA][p_key].predict(XcB_B)
        r_A2B = float(np.corrcoef(pred_A2B, y_tgt)[0, 1])
        # Also fit probe on PREFIX, apply zero-shot to Wording A UNSEEN Set B!
        XcB_A = data_B[kA][0][focus_layer] - probes[kA]["mu"]
        pred_P2A = probes["0_PREQUERY_PREFIX"][p_key].predict(XcB_A)
        r_P2A = float(np.corrcoef(pred_P2A, y_tgt)[0, 1])
        wording_invariance[tn] = {
            "cos_wordingA_vs_wordingB": round(cos_AB, 3),
            "r_zeroshot_wordingA_to_B": round(r_A2B, 3),
            "cos_prefix_vs_wordingA": round(cos_pref, 3),
            "r_zeroshot_prefix_to_wordingA": round(r_P2A, 3),
        }
        print(
            f"  [WordingInv {tn:5s}] cos(W_A, W_B)={cos_AB:+.3f} (ZeroShot W_A->W_B r={r_A2B:+.3f}) | "
            f"cos(Prefix, W_A)={cos_pref:+.3f} (ZeroShot Pref->W_A r={r_P2A:+.3f})",
            flush=True,
        )

    # Cross-task 5x5 transfer matrix on Wording A (shared probe for target V and target P across tasks!)
    cross_task_cos_v = {}
    cross_task_cos_p = {}
    cross_task_cos_s = {}
    all_keys_A = ["0_PREQUERY_PREFIX"] + [f"{tn}_A" for tn in task_names]
    for k1 in all_keys_A:
        cross_task_cos_v[k1] = {k2: round(float(np.dot(probes[k1]["u_v"], probes[k2]["u_v"])), 3) for k2 in all_keys_A}
        cross_task_cos_p[k1] = {k2: round(float(np.dot(probes[k1]["u_p"], probes[k2]["u_p"])), 3) for k2 in all_keys_A}
        cross_task_cos_s[k1] = {k2: round(float(np.dot(probes[k1]["u_s"], probes[k2]["u_s"])), 3) for k2 in all_keys_A}

    # ==================== PART 3: LAYERWISE CONDITIONAL DE-TANGLING TRAJECTORY (l=1..L) ====================
    layer_traj = {k: [] for k in ["0_PREQUERY_PREFIX", "T_pos_A", "T_neg_A", "T_bip_A", "T_mix_A"]}
    uvA = (pA == 0) | (nA == 0)
    mixB = (pB >= 1) & (nB >= 1)
    is_mixB = mixB.astype(int)
    vB, sB = pB - nB, pB + nB
    for li in range(1, n_layers + 1):
        for k in layer_traj.keys():
            HAl = Ha_pref_A[li] if k == "0_PREQUERY_PREFIX" else data_A[k][0][li]
            HBl = Ha_pref_B[li] if k == "0_PREQUERY_PREFIX" else data_B[k][0][li]
            mu = HAl[uvA].mean(0, keepdims=True)
            XAl, XBl = HAl - mu, HBl - mu
            pr_p_s = Ridge(alpha=50.0).fit(XAl[nA == 0], pA[nA == 0])
            pr_n_s = Ridge(alpha=50.0).fit(XAl[pA == 0], nA[pA == 0])
            hp_s, hn_s = pr_p_s.predict(XBl[mixB]), pr_n_s.predict(XBl[mixB])
            bpp, bpn, _ = ols_slopes_2var(hp_s, pB[mixB], nB[mixB])
            bnp, bnn, _ = ols_slopes_2var(hn_s, pB[mixB], nB[mixB])
            pr_p_u = Ridge(alpha=50.0).fit(XAl[uvA], pA[uvA])
            pr_n_u = Ridge(alpha=50.0).fit(XAl[uvA], nA[uvA])
            hu_p, hu_n = pr_p_u.predict(XBl), pr_n_u.predict(XBl)
            min_u = np.minimum(hu_p, hu_n)
            auc_v1 = 0.5 * (float(roc_auc_score(is_mixB[vB == 1], min_u[vB == 1])) + float(roc_auc_score(is_mixB[vB == -1], min_u[vB == -1])))
            auc_s3 = float(roc_auc_score(is_mixB[sB == 3], min_u[sB == 3]))
            layer_traj[k].append({
                "layer": li,
                "naive_xt_pn": round(float(np.clip(bpn / (bpp + 1e-8), -3, 3)), 3),
                "naive_xt_np": round(float(np.clip(bnp / (bnn + 1e-8), -3, 3)), 3),
                "ctrl_r_p_mix": round(float(np.corrcoef(hu_p[mixB], pB[mixB])[0, 1]), 3),
                "ctrl_r_n_mix": round(float(np.corrcoef(hu_n[mixB], nB[mixB])[0, 1]), 3),
                "ctrl_isoV1_auc": round(auc_v1, 3),
                "ctrl_isoS3_auc": round(auc_s3, 3),
            })

    del model
    torch.cuda.empty_cache()
    return {
        "model_id": model_id,
        "n_layers": n_layers,
        "focus_layer": focus_layer,
        "max_prefix_drift": max_prefix_drift,
        "elapsed_sec": round(time.time() - t0, 1),
        "part1_focus_detangling": part1,
        "part2_wording_invariance": wording_invariance,
        "part2_cross_task_cos_v": cross_task_cos_v,
        "part2_cross_task_cos_p": cross_task_cos_p,
        "part2_cross_task_cos_s": cross_task_cos_s,
        "part3_layerwise_detangling": layer_traj,
    }


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = json.load(open("data/esm_factorial_dataset.json", encoding="utf-8"))
    os.makedirs("experiments/exp42_prefix_matched_computation", exist_ok=True)
    out = {"elapsed_sec": 0.0, "models": {}}
    for mkey, mid, fl in MODELS:
        out["models"][mkey] = run_model(mkey, mid, fl, device, ds["grid_rows"])
        out["elapsed_sec"] = round(time.time() - t0, 1)
        with open("experiments/exp42_prefix_matched_computation/exp42_prefix_matched_results.json", "w") as f:
            json.dump(out, f, indent=2)
    print(f"\nExp 42 COMPLETE in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
