"""
Exp 38 (Round 10 — Experiment B: Tracking Task Aggregation in ONE FIXED UNIFIED COORDINATE SYSTEM):
THE CENTRAL MECHANISTIC TEST OF ROUND 10:
"Does bipolar affective judgment actually arise from task-dependent aggregation of underlying
bivariate affective information?"

Explicitly distinguishes THREE competing computational models (WITHOUT per-task re-fitting!):
  - Model 1 (Static Shared Representation): Fixed pre-query (P, N, V, S) coordinates stay invariant across
    tasks; only the final unembedding readout changes.
  - Model 2 (Independent New Task Basis): Each task constructs a brand-new orthogonal readout basis
    unaligned with pre-query raw affective coordinates (raw-basis cos ≈ 0, raw-basis variance ≈ 0).
  - Model 3 (True Task-Dependent Aggregation in Shared Coordinates): Pre-query bivariate information
    is transported from narrative_end to answer_readout and selectively re-weighted/compressed:
    Bipolar amplifies V while COMPRESSING S (even to full-space re-probing!), Unipolar amplifies the
    queried channel (P or N) while suppressing cross-talk, and Arousal amplifies S while suppressing V.

4 Rigorous Tests Across 4 Models (Qwen2.5-7B-Inst, Qwen2.5-3B-Inst, Qwen2.5-3B-Base, Llama-3.2-3B-Inst):
  - Part 1 (Fixed-Raw Unified Coordinate System at 3 Token Positions × All Layers):
    Define ONE fixed orthonormal coordinate pair (d_V^raw, d_S^raw) and univalent probes (w_p^raw, w_n^raw)
    strictly on 0_pre_query_raw Set A! Track ALL 6 tasks (0_raw, 1_bipolar, 2_unipolar_pos, 3_unipolar_neg,
    5_mixed, 6_arousal) inside THIS EXACT SAME FIXED BASIS on UNSEEN Set B at 3 positions:
      * pos1: narrative_end (last token of narrative, BEFORE prompt -> causal-mask invariance check!)
      * pos2: prompt_mid    (midpoint of task instruction, BEFORE 'Score:' / 'Category:' trigger!)
      * pos3: answer_readout (final token right before answer generation!)
  - Part 2 (Compression vs. Rotation Disentanglement):
    At answer_readout, compare FIXED raw-basis decodability r_raw(V), r_raw(S) against:
      (a) Subspace cosine alignment cos(d_V^raw, d_V^task) and cos(d_S^raw, d_S^task), AND
      (b) FULL-SPACE (unconstrained D-dim Set-A->Set-B Ridge) decodability r_full(v), r_full(s), r_full(p), r_full(n)!
    -> If r_full(s) ALSO drops under Bipolar (not just r_raw(S)!), S is genuinely COMPRESSED/DISCARDED;
       if r_full(s) stays 0.90 while r_raw(S) drops, S was merely rotated!
  - Part 3 (Layerwise Unified-Basis Variance & Alignment Trajectory l=1..L):
    Track Var(V_raw), Var(S_raw), Funnel_raw = Var(V_raw)/Var(S_raw), and cos(d_V^raw(l), d_V^task(l))
    at EVERY layer l=1..L!
  - Part 4 (CAUSAL CROSS-POSITION TRANSPORT PROOF — Narrative-End 2D Subspace Patching!):
    Intervene ONLY at the PRE-QUERY narrative_end token (NEVER touching the prompt or answer_readout token!)
    by patching ONLY the 2D fixed Raw-Basis Span(u_p^raw, u_n^raw) [vs. matched-norm 2D random subspace!]
    from (3,0), (0,3), and (3,3) into (0,0) across layers!
    -> Proves directly whether downstream Bipolar V_beh, Unipolar P_beh/N_beh, AND Mixed 4-Way answers
       are causally computed BY AGGREGATING that exact pre-query 2D bivariate subspace!
"""
import json, os, time
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from sklearn.linear_model import Ridge

from exp30_bipolar_vs_bivariate_geometry import ols_slopes_2var, orthonormal_basis_2d
from exp31_task_dependent_aggregation import TASK_PROMPTS
from exp34_negativity_bias_origin import score_candidates_exact

MODELS = [
    ("qwen7b_inst", "Qwen/Qwen2.5-7B-Instruct", 23),
    ("qwen3b_inst", "Qwen/Qwen2.5-3B-Instruct", 30),
    ("qwen3b_base", "Qwen/Qwen2.5-3B", 30),
    ("llama32_3b_inst", "unsloth/Llama-3.2-3B-Instruct", 23),
]

TASKS_6 = [
    "0_pre_query_raw",
    "1_bipolar_overall",
    "2_unipolar_pos",
    "3_unipolar_neg",
    "5_mixed_nonleading",
    "6_arousal_only",
]


def build_prompt_with_positions(tok, tname, text):
    """
    Build exact prompt AND locate exact token indices (relative to unpadded sequence!) for:
      - pos_narr_end: last token of the narrative text inside the prompt
      - pos_mid:      midpoint token of the post-narrative task instruction
      - pos_ans:      final token (-1) of the full prompt
    """
    full = TASK_PROMPTS[tname](text)
    full_ids = tok.encode(full, add_special_tokens=True)
    if tname == "0_pre_query_raw":
        L = len(full_ids)
        return full, L - 1, L - 1, L - 1
    # All non-raw prompts begin with: Text: "{text}"\n...
    prefix = f'Text: "{text}"'
    pref_ids = tok.encode(prefix, add_special_tokens=True)
    L_full = len(full_ids)
    L_pref = min(len(pref_ids), L_full - 1)
    # Token right before closing quote or at end of prefix = narrative_end
    pos_narr_end = max(0, L_pref - 1)
    pos_mid = min(L_full - 1, pos_narr_end + max(1, (L_full - 1 - pos_narr_end) // 2))
    pos_ans = L_full - 1
    return full, pos_narr_end, pos_mid, pos_ans


def fit_basis(H_A, pA, nA):
    """Fit univalent-only basis (dm_p, dm_n, dV, dS, Ridge_p, Ridge_n, mu) strictly on Set A."""
    uv = (pA == 0) | (nA == 0)
    mu = H_A[uv].mean(0, keepdims=True)
    Xc = H_A - mu
    m00 = Xc[(pA == 0) & (nA == 0)].mean(0)
    m30 = Xc[(pA == 3) & (nA == 0)].mean(0)
    m03 = Xc[(pA == 0) & (nA == 3)].mean(0)
    dp, dn = m30 - m00, m03 - m00
    up = dp / (np.linalg.norm(dp) + 1e-12)
    un = dn / (np.linalg.norm(dn) + 1e-12)
    dV = (up - un) / (np.linalg.norm(up - un) + 1e-12)
    dS = (up + un) / (np.linalg.norm(up + un) + 1e-12)
    pr_p = Ridge(alpha=50.0).fit(Xc[nA == 0], pA[nA == 0])
    pr_n = Ridge(alpha=50.0).fit(Xc[pA == 0], nA[pA == 0])
    # Also fit full-D Ridge probes for V and S on Set A (to test Compression vs Rotation!)
    pr_v_full = Ridge(alpha=50.0).fit(Xc, pA - nA)
    pr_s_full = Ridge(alpha=50.0).fit(Xc, pA + nA)
    return {
        "mu": mu, "up": up, "un": un, "dV": dV, "dS": dS,
        "pr_p": pr_p, "pr_n": pr_n, "pr_v_full": pr_v_full, "pr_s_full": pr_s_full,
        "Q2": orthonormal_basis_2d(up, un).T,  # [D, 2] orthonormal columns!
    }


def run_model(mkey, model_id, focus_layer, device, grid_rows):
    t0 = time.time()
    print(f"\n================ EXP 38 [{mkey}]: {model_id} (L{focus_layer}) ================", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "right"  # Right padding makes exact unpadded token indexing trivial & bug-free!
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16).to(device).eval()

    n_layers = model.config.num_hidden_layers
    bs = 16 if "7B" in model_id else 28

    splits = np.array([r["split"] for r in grid_rows])
    p_all = np.array([r["p"] for r in grid_rows], dtype=np.float64)
    n_all = np.array([r["n"] for r in grid_rows], dtype=np.float64)
    g_txts = [r["text"] for r in grid_rows]
    idx_A = np.where(splits == "setA_dev")[0]
    idx_B = np.where(splits == "setB_unseen")[0]
    txts_A = [g_txts[i] for i in idx_A]
    txts_B = [g_txts[i] for i in idx_B]
    pA, nA, vA, sA = p_all[idx_A], n_all[idx_A], p_all[idx_A] - n_all[idx_A], p_all[idx_A] + n_all[idx_A]
    pB, nB, vB, sB = p_all[idx_B], n_all[idx_B], p_all[idx_B] - n_all[idx_B], p_all[idx_B] + n_all[idx_B]
    mixB = (pB > 0) & (nB > 0)

    @torch.no_grad()
    def extract_3pos_all_layers(tname, texts):
        """Returns dict pos -> [n_layers+1, N, D] for pos in ('narr_end', 'prompt_mid', 'ans_readout')."""
        N = len(texts)
        D = model.config.hidden_size
        prompts, pos_n, pos_m, pos_a = [], [], [], []
        for t in texts:
            p_str, pn, pm, pa = build_prompt_with_positions(tok, tname, t)
            prompts.append(p_str); pos_n.append(pn); pos_m.append(pm); pos_a.append(pa)

        out_buf = {
            "narr_end": np.zeros((n_layers + 1, N, D), dtype=np.float32),
            "prompt_mid": np.zeros((n_layers + 1, N, D), dtype=np.float32),
            "ans_readout": np.zeros((n_layers + 1, N, D), dtype=np.float32),
        }
        for i in range(0, N, bs):
            sub = prompts[i:i + bs]
            b = tok(sub, padding=True, truncation=True, max_length=200, return_tensors="pt").to(device)
            Bsz = b["input_ids"].shape[0]
            Tmax = b["input_ids"].shape[1]
            bi = torch.arange(Bsz, device=device)
            in_n = torch.tensor([min(x, Tmax - 1) for x in pos_n[i:i + Bsz]], device=device)
            in_m = torch.tensor([min(x, Tmax - 1) for x in pos_m[i:i + Bsz]], device=device)
            in_a = torch.tensor([min(x, Tmax - 1) for x in pos_a[i:i + Bsz]], device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                hs = model(**b, output_hidden_states=True).hidden_states
            for li in range(n_layers + 1):
                hl = hs[li].float()
                out_buf["narr_end"][li, i:i + Bsz] = hl[bi, in_n, :].cpu().numpy()
                out_buf["prompt_mid"][li, i:i + Bsz] = hl[bi, in_m, :].cpu().numpy()
                out_buf["ans_readout"][li, i:i + Bsz] = hl[bi, in_a, :].cpu().numpy()
        return out_buf

    # Extract all 6 tasks on Set A and UNSEEN Set B!
    bufA, bufB = {}, {}
    for tn in TASKS_6:
        bufA[tn] = extract_3pos_all_layers(tn, txts_A)
        bufB[tn] = extract_3pos_all_layers(tn, txts_B)

    # ==================== PART 1 & 2: FIXED-RAW UNIFIED COORDINATES AT FOCUS LAYER ====================
    # Fit ONE SINGLE FIXED coordinate basis strictly on 0_pre_query_raw Set A at EVERY layer!
    raw_bases = [fit_basis(bufA["0_pre_query_raw"]["ans_readout"][li], pA, nA) for li in range(n_layers + 1)]
    rb = raw_bases[focus_layer]
    dV_raw, dS_raw, up_raw, un_raw = rb["dV"], rb["dS"], rb["up"], rb["un"]

    # Reference baseline variances on 0_pre_query_raw Set B (for normalized variance gain!)
    Xc_raw_B = bufB["0_pre_query_raw"]["ans_readout"][focus_layer] - bufB["0_pre_query_raw"]["ans_readout"][focus_layer].mean(0, keepdims=True)
    ref_var_V = float(np.var(Xc_raw_B @ dV_raw))
    ref_var_S = float(np.var(Xc_raw_B @ dS_raw))

    part1_unified_focus = {}
    print(f"  --- PART 1 & 2: FIXED RAW-BASIS PROJECTION + ROTATION vs COMPRESSION (L{focus_layer}, UNSEEN Set B) ---", flush=True)
    for tn in TASKS_6:
        part1_unified_focus[tn] = {}
        for pos in ["narr_end", "prompt_mid", "ans_readout"]:
            HA_t = bufA[tn][pos][focus_layer]
            HB_t = bufB[tn][pos][focus_layer]
            # Center using task's own Set-A univalent mean (pure translation invariance across prompts, NO rotation/re-fitting!)
            mu_t = HA_t[(pA == 0) | (nA == 0)].mean(0, keepdims=True)
            XcA_t = HA_t - mu_t
            XcB_t = HB_t - mu_t

            # Project onto FIXED RAW AXES (ZERO per-task re-fitting!)
            pV_raw = XcB_t @ dV_raw
            pS_raw = XcB_t @ dS_raw
            pp_raw = XcB_t @ up_raw
            pn_raw = XcB_t @ un_raw
            varV_raw = float(np.var(pV_raw))
            varS_raw = float(np.var(pS_raw))
            rV_raw = float(np.corrcoef(pV_raw, vB)[0, 1]) if np.std(pV_raw) > 1e-6 else 0.0
            rS_raw = float(np.corrcoef(pS_raw, sB)[0, 1]) if np.std(pS_raw) > 1e-6 else 0.0
            rp_raw = float(np.corrcoef(pp_raw[mixB], pB[mixB])[0, 1]) if np.std(pp_raw[mixB]) > 1e-6 else 0.0
            rn_raw = float(np.corrcoef(pn_raw[mixB], nB[mixB])[0, 1]) if np.std(pn_raw[mixB]) > 1e-6 else 0.0
            # Direct Raw-Ridge probe transfer (zero refitting, only prompt-mean centering!)
            rp_ridge_raw = float(np.corrcoef(rb["pr_p"].predict(XcB_t[mixB]), pB[mixB])[0, 1])
            rn_ridge_raw = float(np.corrcoef(rb["pr_n"].predict(XcB_t[mixB]), nB[mixB])[0, 1])

            # Compare against NATIVE task basis & FULL-SPACE D-dim Ridge (Rotation vs True Compression!)
            tb = fit_basis(HA_t, pA, nA)
            cos_V = float(np.dot(dV_raw, tb["dV"]))
            cos_S = float(np.dot(dS_raw, tb["dS"]))
            cos_up = float(np.dot(up_raw, tb["up"]))
            cos_un = float(np.dot(un_raw, tb["un"]))
            # Principal angles between 2D raw plane Q2_raw and 2D task plane Q2_task (singular values of Q2_raw.T @ Q2_task)
            svs = np.linalg.svd(rb["Q2"].T @ tb["Q2"], compute_uv=False)
            p_ang1 = float(np.rad2deg(np.arccos(np.clip(svs[0], -1.0, 1.0))))
            p_ang2 = float(np.rad2deg(np.arccos(np.clip(svs[1], -1.0, 1.0))))

            # Full-space (unconstrained D-dim) Set-A->Set-B decodability at this position (tests TRUE compression!)
            rV_full = float(np.corrcoef(tb["pr_v_full"].predict(XcB_t), vB)[0, 1])
            rS_full = float(np.corrcoef(tb["pr_s_full"].predict(XcB_t), sB)[0, 1])
            rp_full_mix = float(np.corrcoef(tb["pr_p"].predict(XcB_t[mixB]), pB[mixB])[0, 1])
            rn_full_mix = float(np.corrcoef(tb["pr_n"].predict(XcB_t[mixB]), nB[mixB])[0, 1])
            # Also variance along task's native V and S axes
            varV_nat = float(np.var(XcB_t @ tb["dV"]))
            varS_nat = float(np.var(XcB_t @ tb["dS"]))

            row = {
                "varV_raw_rel": round(varV_raw / (ref_var_V + 1e-8), 3),
                "varS_raw_rel": round(varS_raw / (ref_var_S + 1e-8), 3),
                "funnel_raw_V_over_S": round(varV_raw / (varS_raw + 1e-8), 3),
                "rV_raw_axis": round(rV_raw, 3),
                "rS_raw_axis": round(rS_raw, 3),
                "rp_raw_ridge_mix": round(rp_ridge_raw, 3),
                "rn_raw_ridge_mix": round(rn_ridge_raw, 3),
                "cos_dV_raw_vs_task": round(cos_V, 3),
                "cos_dS_raw_vs_task": round(cos_S, 3),
                "cos_up_raw_vs_task": round(cos_up, 3),
                "cos_un_raw_vs_task": round(cos_un, 3),
                "subspace_principal_angles_deg": [round(p_ang1, 1), round(p_ang2, 1)],
                "rV_full_Ddim": round(rV_full, 3),
                "rS_full_Ddim": round(rS_full, 3),
                "rp_full_mix": round(rp_full_mix, 3),
                "rn_full_mix": round(rn_full_mix, 3),
                "funnel_native_V_over_S": round(varV_nat / (varS_nat + 1e-8), 3),
            }
            part1_unified_focus[tn][pos] = row
        ra = part1_unified_focus[tn]["ans_readout"]
        rm = part1_unified_focus[tn]["prompt_mid"]
        print(
            f"  [{tn:18s}] ANS FixedRaw: Var(V={ra['varV_raw_rel']:.2f}x, S={ra['varS_raw_rel']:.2f}x) Fun_raw={ra['funnel_raw_V_over_S']:.2f} "
            f"r_raw(V={ra['rV_raw_axis']:+.2f}, S={ra['rS_raw_axis']:+.2f}) | Align cos(V={ra['cos_dV_raw_vs_task']:+.2f}, S={ra['cos_dS_raw_vs_task']:+.2f}) "
            f"PA={ra['subspace_principal_angles_deg']} | Full-D r(V={ra['rV_full_Ddim']:.2f}, S={ra['rS_full_Ddim']:.2f}) || MID Fun_raw={rm['funnel_raw_V_over_S']:.2f} rS_raw={rm['rS_raw_axis']:+.2f}",
            flush=True,
        )

    # ==================== PART 3: LAYERWISE UNIFIED-RAW TRAJECTORY (l=1..L at ans_readout) ====================
    part3_layerwise = {tn: [] for tn in TASKS_6}
    for li in range(1, n_layers + 1):
        rbl = raw_bases[li]
        dVl, dSl = rbl["dV"], rbl["dS"]
        for tn in TASKS_6:
            HA_l = bufA[tn]["ans_readout"][li]
            HB_l = bufB[tn]["ans_readout"][li]
            mu_l = HA_l[(pA == 0) | (nA == 0)].mean(0, keepdims=True)
            XcB_l = HB_l - mu_l
            pVl = XcB_l @ dVl
            pSl = XcB_l @ dSl
            tb_l = fit_basis(HA_l, pA, nA)
            part3_layerwise[tn].append({
                "layer": li,
                "funnel_raw": round(float(np.var(pVl) / (np.var(pSl) + 1e-8)), 3),
                "rV_raw": round(float(np.corrcoef(pVl, vB)[0, 1]) if np.std(pVl) > 1e-6 else 0.0, 3),
                "rS_raw": round(float(np.corrcoef(pSl, sB)[0, 1]) if np.std(pSl) > 1e-6 else 0.0, 3),
                "cos_V": round(float(np.dot(dVl, tb_l["dV"])), 3),
                "cos_S": round(float(np.dot(dSl, tb_l["dS"])), 3),
                "rS_full": round(float(np.corrcoef(tb_l["pr_s_full"].predict(XcB_l), sB)[0, 1]), 3),
            })

    # ==================== PART 4: CAUSAL CROSS-POSITION TRANSPORT PATCHING (Narrative-End 2D Raw Plane -> Downstream Answers!) ====================
    # Does patching ONLY the 2D fixed Raw-Basis Span(u_p^raw, u_n^raw) at the NARRATIVE_END token (never touching query tokens!)
    # from (3,0), (0,3), and (3,3) into (0,0) across mid-to-late layers drive downstream Bipolar V, Unipolar P/N, & Mixed 4-Way?!
    print(f"  --- PART 4: CAUSAL CROSS-POSITION TRANSPORT (Patching ONLY 2D Raw Plane at narrative_end -> Downstream Behavior!) ---", flush=True)
    tok.padding_side = "left"  # score_candidates_exact expects left padding (last token = -1!)
    sc_B = sorted(list(set(grid_rows[i]["scenario_id"] for i in idx_B)))
    t00 = [next(r["text"] for r in grid_rows if r["scenario_id"] == s and r["p"] == 0 and r["n"] == 0) for s in sc_B]
    t30 = [next(r["text"] for r in grid_rows if r["scenario_id"] == s and r["p"] == 3 and r["n"] == 0) for s in sc_B]
    t03 = [next(r["text"] for r in grid_rows if r["scenario_id"] == s and r["p"] == 0 and r["n"] == 3) for s in sc_B]
    t33 = [next(r["text"] for r in grid_rows if r["scenario_id"] == s and r["p"] == 3 and r["n"] == 3) for s in sc_B]

    # Patch across a multi-layer window of the narrative_end token (every layer l in [L//3 .. L-2]) OR single layer?
    # Note: Information at narrative_end is read by answer_readout via attention across multiple layers (L//2 .. focus_layer)!
    # So we patch the 2D Raw-Basis at ALL layers in the narrative-readout window [L//3 .. focus_layer] at ONLY the narrative_end token
    # AND compare against exact matched-rank 2D RANDOM subspace patching at the exact same token & layers!
    patch_window = list(range(n_layers // 3, focus_layer + 1))
    rng = np.random.default_rng(77)
    D = model.config.hidden_size
    Q_rand2, _ = np.linalg.qr(rng.standard_normal((D, 2)))

    # Pre-capture source narrative_end vectors at every layer in patch_window (using EXACT 'Text: "{t}"' prefix!)
    @torch.no_grad()
    def get_raw_end_vecs(txts):
        b = tok([f'Text: "{t}"' for t in txts], padding=True, truncation=True, max_length=170, return_tensors="pt").to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            hs = model(**b, output_hidden_states=True).hidden_states
        return {l: hs[l][:, -1, :].float().cpu().numpy() for l in patch_window}

    src_vecs = {
        "30": get_raw_end_vecs(t30),
        "03": get_raw_end_vecs(t03),
        "33": get_raw_end_vecs(t33),
        "00": get_raw_end_vecs(t00),
    }

    d_cands = [" 0", " 1", " 2", " 3"]
    d_vals = np.array([0.0, 1.0, 2.0, 3.0])
    bip_cands = [" -3", " -2", " -1", " 0", " +1", " +2", " +3"]
    bip_vals = np.array([-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0])
    cat_cands = [" neutral", " positive", " negative", " mixed"]

    def eval_transport_patch(src_key, mode_2d):
        """
        mode_2d in ('intact', 'raw_2d_PN', 'raw_1d_V', 'raw_1d_S', 'rand_2d')
        Patches ONLY at the exact narrative_end token inside each prompted (0,0) text (never touching prompt/query tokens!).
        """
        eval_res = {}
        for tn, cands, vals in [
            ("2_unipolar_pos", d_cands, d_vals),
            ("3_unipolar_neg", d_cands, d_vals),
            ("1_bipolar_overall", bip_cands, bip_vals),
            ("5_mixed_nonleading", cat_cands, None),
        ]:
            prompts = [TASK_PROMPTS[tn](t) for t in t00]
            # Find exact left-padded narrative_end position for each of the 6 (0,0) prompts!
            b_tmp = tok(prompts, padding=True, truncation=True, max_length=200, return_tensors="pt")
            T_pad = b_tmp["input_ids"].shape[1]
            am = b_tmp["attention_mask"]
            narr_pos_list = []
            for bi_i, txt in enumerate(t00):
                seq_len = int(am[bi_i].sum().item())
                pad_off = T_pad - seq_len
                pref_len = len(tok.encode(f'Text: "{txt}"', add_special_tokens=True))
                narr_pos_list.append(min(T_pad - 1, pad_off + pref_len - 1))
            narr_pos_t = torch.tensor(narr_pos_list, dtype=torch.long, device=device)

            handles = []
            if mode_2d != "intact":
                for l in patch_window:
                    if mode_2d == "raw_2d_PN":
                        Q = raw_bases[l]["Q2"]
                    elif mode_2d == "raw_1d_V":
                        Q = raw_bases[l]["dV"][:, None]
                    elif mode_2d == "raw_1d_S":
                        Q = raw_bases[l]["dS"][:, None]
                    else:
                        Q = Q_rand2
                    # Delta to inject ONLY inside subspace Q: Q @ Q^T @ (h_src - h_00)
                    delta = ((src_vecs[src_key][l] - src_vecs["00"][l]) @ Q) @ Q.T  # [6, D]
                    delta_t = torch.tensor(delta, dtype=torch.float32, device=device)
                    blk = model.model.layers[l - 1]
                    def _hk_tr(_m, _inp, out, dt=delta_t, npos=narr_pos_t):
                        h = (out[0] if isinstance(out, tuple) else out).clone()
                        # Only intervene on prefill pass (T == T_pad, batch == 6); safe for multi-token candidate passes too!
                        if h.shape[0] == 6 and h.shape[1] >= T_pad:
                            bi = torch.arange(6, device=h.device)
                            # In multi-token candidate scoring, left-padding stays identical and 1-2 tokens append on right, so npos is unchanged!
                            h[bi, npos, :] = (h[bi, npos, :].float() + dt).to(h.dtype)
                        return (h,) + out[1:] if isinstance(out, tuple) else h
                    handles.append(blk.register_forward_hook(_hk_tr))

            try:
                probs = score_candidates_exact(model, tok, prompts, cands, device, bs=6)
            finally:
                for hd in handles:
                    hd.remove()

            if vals is not None:
                eval_res[tn] = round(float(np.mean(probs @ vals)), 3)
            else:
                eval_res["p_mixed"] = round(float(np.mean(probs[:, 3])), 3)
                eval_res["p_neutral"] = round(float(np.mean(probs[:, 0])), 3)
        return eval_res

    part4_transport = {
        "intact_00": eval_transport_patch("00", "intact"),
        "patch_30_raw2D": eval_transport_patch("30", "raw_2d_PN"),
        "patch_03_raw2D": eval_transport_patch("03", "raw_2d_PN"),
        "patch_33_raw2D": eval_transport_patch("33", "raw_2d_PN"),
        "patch_33_raw1D_V": eval_transport_patch("33", "raw_1d_V"),
        "patch_33_raw1D_S": eval_transport_patch("33", "raw_1d_S"),
        "patch_30_raw1D_V": eval_transport_patch("30", "raw_1d_V"),
        "patch_03_raw1D_V": eval_transport_patch("03", "raw_1d_V"),
        "patch_33_rand2D": eval_transport_patch("33", "rand_2d"),
        "patch_30_rand2D": eval_transport_patch("30", "rand_2d"),
    }
    for k, v in part4_transport.items():
        print(
            f"  [Transport {k:18s}] P_beh={v['2_unipolar_pos']:.2f} N_beh={v['3_unipolar_neg']:.2f} "
            f"V_beh={v['1_bipolar_overall']:+.2f} | P(mix)={v['p_mixed']:.2f} P(neu)={v['p_neutral']:.2f}",
            flush=True,
        )

    del model
    torch.cuda.empty_cache()
    return {
        "model_id": model_id,
        "n_layers": n_layers,
        "focus_layer": focus_layer,
        "elapsed_sec": round(time.time() - t0, 1),
        "part1_unified_focus": part1_unified_focus,
        "part3_layerwise_unified": part3_layerwise,
        "part4_causal_transport": part4_transport,
    }


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = json.load(open("data/esm_factorial_dataset.json", encoding="utf-8"))
    os.makedirs("experiments/exp38_unified_aggregation", exist_ok=True)
    out = {"elapsed_sec": 0.0, "models": {}}
    for mkey, mid, fl in MODELS:
        out["models"][mkey] = run_model(mkey, mid, fl, device, ds["grid_rows"])
        out["elapsed_sec"] = round(time.time() - t0, 1)
        with open("experiments/exp38_unified_aggregation/exp38_unified_aggregation_results.json", "w") as f:
            json.dump(out, f, indent=2)
    print(f"\nExp 38 COMPLETE in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
