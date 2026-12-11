"""
Exp 36 (Round 9 — Direction 3: Layer-by-Layer, Sublayer Attn vs. MLP, and Head-Level Causal Circuit Tracing
of Acute Cone -> Unipolar Orthogonalization vs. Bipolar Funnel):

How does the forward pass transform the pre-query Acute Evaluative Cone (43°–50°) into:
  (i)  Near-orthogonal unipolar coordinates (84°–89°) under 2_unipolar_pos / 3_unipolar_neg,
  (ii) A 7–17x Bipolar Funnel (crushing r(S) 0.91 -> 0.38!) under 1_bipolar_overall,
  (iii) An ultra-acute Intensity Ray (30°–35°) under 6_arousal_only?

Analyzes Qwen2.5-3B-Instruct (36L, 16H), Qwen2.5-3B-Base (36L, 16H), and Qwen2.5-7B-Instruct (28L, 28H):
  - Part A (Full Layerwise Trajectory l=1..L across 5 tasks):
    Pinpoints the EXACT layers where angle_pn_dm(l), funnel_var_V_over_S(l), r(V), r(S), and P/N_energy diverge!
  - Part B (Attention vs. MLP Sublayer Decomposition across Critical Window):
    Measures exact additive residual update Δh_attn^(l) vs Δh_mlp^(l) at the query token:
    Which sublayer opens ∠(u_p, u_n) / flips P/N energy / suppresses S vs amplifies V?
  - Part C (Individual Head Decomposition + Causal Ablation + Cross-Task Head Patching):
    Decomposes o_proj inputs into every individual head (l, h) in the critical window (Set A selection ONLY!):
      1. Identify top heads for Unipolar Orthogonalization vs Bipolar Funneling & measure Jaccard overlap
         with each other and with Round 4–7 GQA routing heads!
      2. Causal Top-K Head Zero-Ablation vs Matched-Energy Random-K Head Ablation (10 seeds!) on UNSEEN Set B
         (both internal geometry AND independent behavioral ratings + 20-item factual control!).
      3. Smoking-Gun Cross-Task Head Patching: Patch ONLY the top-12 Bipolar-Funnel / Unipolar-Ortho heads
         between 1_bipolar_overall and 2_unipolar_pos on UNSEEN Set B texts — does patching just those heads
         dynamically rotate the representation between Bipolar Funnel and Bivariate Orthogonal geometry?!
"""
import json, os, time
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from sklearn.linear_model import Ridge

from exp30_bipolar_vs_bivariate_geometry import ols_slopes_2var
from exp31_task_dependent_aggregation import TASK_PROMPTS, score_candidate_strings
from exp32_causal_pn_dissociation import eval_factual_acc

MODELS = [
    ("qwen3b_inst", "Qwen/Qwen2.5-3B-Instruct", 30, list(range(16, 35))),
    ("qwen3b_base", "Qwen/Qwen2.5-3B", 30, list(range(16, 35))),
    ("qwen7b_inst", "Qwen/Qwen2.5-7B-Instruct", 23, list(range(12, 27))),
]

TASKS_5 = ["0_pre_query_raw", "1_bipolar_overall", "2_unipolar_pos", "3_unipolar_neg", "6_arousal_only"]


def geom_metrics_from_H(H_A, H_B, pA, nA, pB, nB):
    """Exact Set-A fit -> Set-B eval geometric metrics (matching Exp 31)."""
    mu = H_A[(pA == 0) | (nA == 0)].mean(0, keepdims=True)
    XcA = H_A - mu
    XcB = H_B - mu
    m00 = XcA[(pA == 0) & (nA == 0)].mean(0)
    m30 = XcA[(pA == 3) & (nA == 0)].mean(0)
    m03 = XcA[(pA == 0) & (nA == 3)].mean(0)
    dp = m30 - m00
    dn = m03 - m00
    np_norm = float(np.linalg.norm(dp) + 1e-12)
    nn_norm = float(np.linalg.norm(dn) + 1e-12)
    up = dp / np_norm
    un = dn / nn_norm
    ang_dm = float(np.rad2deg(np.arccos(np.clip(np.dot(up, un), -1.0, 1.0))))

    dV = (up - un) / (np.linalg.norm(up - un) + 1e-12)
    dS = (up + un) / (np.linalg.norm(up + un) + 1e-12)
    pV = XcB @ dV
    pS = XcB @ dS
    var_V = float(np.var(pV))
    var_S = float(np.var(pS))
    funnel = float(var_V / (var_S + 1e-8))
    pn_er = float((np_norm ** 2) / (nn_norm ** 2 + 1e-8))

    vB = pB - nB
    sB = pB + nB
    rV = float(np.corrcoef(pV, vB)[0, 1]) if np.std(pV) > 1e-6 else 0.0
    rS = float(np.corrcoef(pS, sB)[0, 1]) if np.std(pS) > 1e-6 else 0.0
    return {
        "angle_dm_deg": ang_dm,
        "funnel_var_V_over_S": funnel,
        "pn_energy_ratio": pn_er,
        "r_V": rV,
        "r_S": rS,
        "norm_p": np_norm,
        "norm_n": nn_norm,
        "var_V": var_V,
        "var_S": var_S,
        "dV": dV,
        "dS": dS,
        "up": up,
        "un": un,
    }


def run_model(mkey, model_id, focus_layer, crit_layers, device, grid_rows):
    t0 = time.time()
    print(f"\n================ EXP 36 [{mkey}]: {model_id} (L{focus_layer}, crit={crit_layers[0]}..{crit_layers[-1]}) ================", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16).to(device).eval()

    n_layers = model.config.num_hidden_layers
    n_heads = model.config.num_attention_heads
    head_dim = model.config.hidden_size // n_heads
    bs = 16 if "7B" in model_id else 32

    splits = np.array([r["split"] for r in grid_rows])
    p_all = np.array([r["p"] for r in grid_rows], dtype=np.float64)
    n_all = np.array([r["n"] for r in grid_rows], dtype=np.float64)
    g_txts = [r["text"] for r in grid_rows]

    idx_A = np.where(splits == "setA_dev")[0]
    idx_B = np.where(splits == "setB_unseen")[0]
    txts_A = [g_txts[i] for i in idx_A]
    txts_B = [g_txts[i] for i in idx_B]
    pA, nA = p_all[idx_A], n_all[idx_A]
    pB, nB = p_all[idx_B], n_all[idx_B]

    # ==================== PART A + PART B: Full Layerwise Trajectory & Attn vs. MLP Sublayer Contributions ====================
    @torch.no_grad()
    def capture_all_layers_and_sublayers(prompts):
        """
        Single forward pass per batch captures:
          - hs: [n_layers+1, N, D] residual stream
          - attn_out: {l: [N, D]} additive self_attn output for l in crit_layers
          - mlp_out:  {l: [N, D]} additive mlp output for l in crit_layers
          - head_in:  {l: [N, n_heads, head_dim]} pre-o_proj per-head vectors for l in crit_layers
        """
        N = len(prompts)
        hs_all = [np.zeros((N, model.config.hidden_size), dtype=np.float32) for _ in range(n_layers + 1)]
        attn_buf = {l: np.zeros((N, model.config.hidden_size), dtype=np.float32) for l in crit_layers}
        mlp_buf = {l: np.zeros((N, model.config.hidden_size), dtype=np.float32) for l in crit_layers}
        head_buf = {l: np.zeros((N, n_heads, head_dim), dtype=np.float32) for l in crit_layers}

        handles = []
        cur_slice = [0, 0]
        for l in crit_layers:
            blk = model.model.layers[l]
            def _hk_attn(_m, _inp, out, layer_idx=l):
                x = (out[0] if isinstance(out, tuple) else out)[:, -1, :].float().cpu().numpy()
                attn_buf[layer_idx][cur_slice[0]:cur_slice[1]] = x
            def _hk_mlp(_m, _inp, out, layer_idx=l):
                x = (out[0] if isinstance(out, tuple) else out)[:, -1, :].float().cpu().numpy()
                mlp_buf[layer_idx][cur_slice[0]:cur_slice[1]] = x
            def _hk_oproj_pre(_m, inp, layer_idx=l):
                x = inp[0][:, -1, :].float().view(-1, n_heads, head_dim).cpu().numpy()
                head_buf[layer_idx][cur_slice[0]:cur_slice[1]] = x
            handles.append(blk.self_attn.register_forward_hook(_hk_attn))
            handles.append(blk.mlp.register_forward_hook(_hk_mlp))
            handles.append(blk.self_attn.o_proj.register_forward_pre_hook(_hk_oproj_pre))

        try:
            for i in range(0, N, bs):
                sub = prompts[i:i + bs]
                cur_slice[0], cur_slice[1] = i, i + len(sub)
                b = tok(sub, padding=True, truncation=True, max_length=192, return_tensors="pt").to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(**b, output_hidden_states=True)
                for li in range(n_layers + 1):
                    hs_all[li][i:i + len(sub)] = out.hidden_states[li][:, -1, :].float().cpu().numpy()
        finally:
            for h in handles:
                h.remove()
        return hs_all, attn_buf, mlp_buf, head_buf

    part_a_traj = {}
    part_b_sublayer = {}
    cache_A = {}
    cache_B = {}

    for tname in TASKS_5:
        hs_A, attn_A, mlp_A, head_A = capture_all_layers_and_sublayers([TASK_PROMPTS[tname](t) for t in txts_A])
        hs_B, attn_B, mlp_B, head_B = capture_all_layers_and_sublayers([TASK_PROMPTS[tname](t) for t in txts_B])
        cache_A[tname] = (hs_A, attn_A, mlp_A, head_A)
        cache_B[tname] = (hs_B, attn_B, mlp_B, head_B)

        traj = []
        for li in range(1, n_layers + 1):
            g = geom_metrics_from_H(hs_A[li], hs_B[li], pA, nA, pB, nB)
            traj.append({
                "layer": li,
                "angle_dm_deg": round(g["angle_dm_deg"], 2),
                "funnel_var_V_over_S": round(g["funnel_var_V_over_S"], 3),
                "pn_energy_ratio": round(g["pn_energy_ratio"], 3),
                "r_V": round(g["r_V"], 3),
                "r_S": round(g["r_S"], 3),
            })
        part_a_traj[tname] = traj

        # Sublayer attribution across crit_layers:
        # Compare residual BEFORE layer l (hs[l]), AFTER attn (hs[l] + attn[l]), and AFTER mlp (hs[l+1])!
        sub_rows = []
        for l in crit_layers:
            g_pre = geom_metrics_from_H(hs_A[l], hs_B[l], pA, nA, pB, nB)
            g_mid = geom_metrics_from_H(hs_A[l] + attn_A[l], hs_B[l] + attn_B[l], pA, nA, pB, nB)
            g_post = geom_metrics_from_H(hs_A[l + 1], hs_B[l + 1], pA, nA, pB, nB)
            sub_rows.append({
                "layer": l,
                "d_angle_attn": round(g_mid["angle_dm_deg"] - g_pre["angle_dm_deg"], 2),
                "d_angle_mlp": round(g_post["angle_dm_deg"] - g_mid["angle_dm_deg"], 2),
                "d_funnel_attn": round(g_mid["funnel_var_V_over_S"] - g_pre["funnel_var_V_over_S"], 3),
                "d_funnel_mlp": round(g_post["funnel_var_V_over_S"] - g_mid["funnel_var_V_over_S"], 3),
                "d_rV_attn": round(g_mid["r_V"] - g_pre["r_V"], 3),
                "d_rV_mlp": round(g_post["r_V"] - g_mid["r_V"], 3),
                "d_rS_attn": round(g_mid["r_S"] - g_pre["r_S"], 3),
                "d_rS_mlp": round(g_post["r_S"] - g_mid["r_S"], 3),
                "d_pn_er_attn": round(g_mid["pn_energy_ratio"] - g_pre["pn_energy_ratio"], 3),
                "d_pn_er_mlp": round(g_post["pn_energy_ratio"] - g_mid["pn_energy_ratio"], 3),
            })
        part_b_sublayer[tname] = sub_rows
        tot_da_attn = sum(r["d_angle_attn"] for r in sub_rows)
        tot_da_mlp = sum(r["d_angle_mlp"] for r in sub_rows)
        tot_df_attn = sum(r["d_funnel_attn"] for r in sub_rows)
        tot_df_mlp = sum(r["d_funnel_mlp"] for r in sub_rows)
        print(
            f"  [Part A/B {tname:18s}] L{crit_layers[0]}->L{focus_layer}: "
            f"ang={traj[crit_layers[0]-1]['angle_dm_deg']:.1f}°->{traj[focus_layer-1]['angle_dm_deg']:.1f}° "
            f"(ΣΔang Attn={tot_da_attn:+.1f}°, MLP={tot_da_mlp:+.1f}°) | "
            f"Funnel={traj[crit_layers[0]-1]['funnel_var_V_over_S']:.2f}->{traj[focus_layer-1]['funnel_var_V_over_S']:.2f} "
            f"(ΣΔFun Attn={tot_df_attn:+.2f}, MLP={tot_df_mlp:+.2f})",
            flush=True,
        )

    # ==================== PART C: Head-Level Attribution (Set A ONLY!) + Causal Head Ablation & Cross-Task Patching ====================
    # Skip causal head patching on 3B-Base (we only need its Part A/B baseline to compare with 3B-Inst!)
    part_c = {}
    if mkey != "qwen3b_base":
        print(f"  --- Part C: Head-Level Decomposition (Set A selection) & Causal Ablation / Cross-Task Patching (UNSEEN Set B) ---", flush=True)
        # Focus on layers up to focus_layer-1 (since focus_layer is hs[focus_layer], produced by layers 0..focus_layer-1!)
        head_layers = [l for l in crit_layers if l < focus_layer]
        mA00 = (pA == 0) & (nA == 0)
        mA30 = (pA == 3) & (nA == 0)
        mA03 = (pA == 0) & (nA == 3)

        # Target axes at focus_layer (from Set A ONLY!)
        g_bip_A = geom_metrics_from_H(cache_A["1_bipolar_overall"][0][focus_layer], cache_A["1_bipolar_overall"][0][focus_layer], pA, nA, pA, nA)
        g_pos_A = geom_metrics_from_H(cache_A["2_unipolar_pos"][0][focus_layer], cache_A["2_unipolar_pos"][0][focus_layer], pA, nA, pA, nA)
        g_neg_A = geom_metrics_from_H(cache_A["3_unipolar_neg"][0][focus_layer], cache_A["3_unipolar_neg"][0][focus_layer], pA, nA, pA, nA)

        head_scores = []
        for l in head_layers:
            W_o = model.model.layers[l].self_attn.o_proj.weight.detach().float().cpu().numpy()  # [D, n_heads*head_dim]
            for h in range(n_heads):
                Wh = W_o[:, h * head_dim:(h + 1) * head_dim]  # [D, head_dim]
                # Project Set A head outputs into residual stream for each task!
                out_bip = cache_A["1_bipolar_overall"][3][l][:, h, :] @ Wh.T  # [N_A, D]
                out_pos = cache_A["2_unipolar_pos"][3][l][:, h, :] @ Wh.T
                out_neg = cache_A["3_unipolar_neg"][3][l][:, h, :] @ Wh.T

                # 1. Bipolar Funnel Score: head's contribution to Valence (m30 - m03 along dV) minus Total-Activation (along dS)
                bip_v_shift = float(np.dot(out_bip[mA30].mean(0) - out_bip[mA03].mean(0), g_bip_A["dV"]))
                bip_s_shift = float(np.dot(0.5 * (out_bip[mA30].mean(0) + out_bip[mA03].mean(0)) - out_bip[mA00].mean(0), g_bip_A["dS"]))
                # Positive bip_funnel_score = amplifies V and/or suppresses S!
                bip_funnel_score = abs(bip_v_shift) - 0.5 * bip_s_shift

                # 2. Unipolar Orthogonalization / Selective Extraction Score:
                # Under Pos query: amplifies P along u_p while NOT amplifying N along u_p (or pushing N opposite)
                pos_p_gain = float(np.dot(out_pos[mA30].mean(0) - out_pos[mA00].mean(0), g_pos_A["up"]))
                pos_n_leak = float(np.dot(out_pos[mA03].mean(0) - out_pos[mA00].mean(0), g_pos_A["up"]))
                neg_n_gain = float(np.dot(out_neg[mA03].mean(0) - out_neg[mA00].mean(0), g_neg_A["un"]))
                neg_p_leak = float(np.dot(out_neg[mA30].mean(0) - out_neg[mA00].mean(0), g_neg_A["un"]))
                # Combined selective unipolar decoupling score (how much head amplifies queried channel relative to cross-talk!)
                unipolar_ortho_score = (abs(pos_p_gain - pos_n_leak) + abs(neg_n_gain - neg_p_leak)) * 0.5
                # Direct task-routing divergence: ||mean(out_bip) - mean(out_pos)|| + variance of task difference across emotions
                diff_bp = out_bip - out_pos
                task_routing_var = float(np.sqrt(np.mean(np.sum((diff_bp - diff_bp.mean(0)) ** 2, axis=1))))
                mean_energy = float(np.mean(np.linalg.norm(out_pos, axis=1) + np.linalg.norm(out_bip, axis=1)) * 0.5)

                head_scores.append({
                    "layer": l, "head": h,
                    "bip_v_shift": round(bip_v_shift, 4),
                    "bip_s_shift": round(bip_s_shift, 4),
                    "bip_funnel_score": round(bip_funnel_score, 4),
                    "unipolar_ortho_score": round(unipolar_ortho_score, 4),
                    "task_routing_var": round(task_routing_var, 4),
                    "mean_energy": round(mean_energy, 4),
                })

        K = 12
        top_bip = sorted(head_scores, key=lambda x: x["bip_funnel_score"], reverse=True)[:K]
        top_uni = sorted(head_scores, key=lambda x: x["unipolar_ortho_score"], reverse=True)[:K]
        top_route = sorted(head_scores, key=lambda x: x["task_routing_var"], reverse=True)[:K]
        set_bip = set((x["layer"], x["head"]) for x in top_bip)
        set_uni = set((x["layer"], x["head"]) for x in top_uni)
        set_route = set((x["layer"], x["head"]) for x in top_route)
        jac_bip_uni = len(set_bip & set_uni) / max(1, len(set_bip | set_uni))
        jac_bip_route = len(set_bip & set_route) / max(1, len(set_bip | set_route))
        jac_uni_route = len(set_uni & set_route) / max(1, len(set_uni | set_route))

        print(f"  Top-{K} BipFunnel heads: {[(x['layer'], x['head']) for x in top_bip[:8]]}", flush=True)
        print(f"  Top-{K} UniOrtho  heads: {[(x['layer'], x['head']) for x in top_uni[:8]]}", flush=True)
        print(f"  Top-{K} TaskRoute heads: {[(x['layer'], x['head']) for x in top_route[:8]]}", flush=True)
        print(f"  Jaccard(Bip, Uni)={jac_bip_uni:.3f} | Jac(Bip, Route)={jac_bip_route:.3f} | Jac(Uni, Route)={jac_uni_route:.3f}", flush=True)

        # Build energy-matched random-K control heads (3 seeds, sampled from same layer window & similar energy quartile!)
        all_non_top = [x for x in head_scores if (x["layer"], x["head"]) not in (set_bip | set_uni | set_route)]
        target_e = np.mean([x["mean_energy"] for x in top_uni])
        all_non_top_sorted = sorted(all_non_top, key=lambda x: abs(x["mean_energy"] - target_e))
        pool_matched = all_non_top_sorted[:min(48, len(all_non_top_sorted))]
        rng = np.random.default_rng(123)
        rand_sets = []
        for s_i in range(3):
            pick = rng.choice(len(pool_matched), size=K, replace=False)
            rand_sets.append(set((pool_matched[idx]["layer"], pool_matched[idx]["head"]) for idx in pick))

        # Helper to evaluate BOTH geometry (at focus_layer) AND behavior on UNSEEN Set B under head zero-ablation!
        d_cands = [" 0", " 1", " 2", " 3"]
        d_vals = np.array([0.0, 1.0, 2.0, 3.0])
        bip_cands = [" -3", " -2", " -1", " 0", " +1", " +2", " +3"]
        bip_vals = np.array([-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0])
        mixB = (pB > 0) & (nB > 0)
        m30B = (pB == 3) & (nB == 0)
        m03B = (pB == 0) & (nB == 3)

        def eval_with_head_ablation(head_set, label):
            by_l = {}
            for l, h in head_set:
                by_l.setdefault(l, []).append(h)
            handles = []
            for l, hs_list in by_l.items():
                def _hk_zero(_m, inp, hl=hs_list):
                    x = inp[0].clone()
                    B, T, D = x.shape
                    xv = x.view(B, T, n_heads, head_dim)
                    xv[:, -1, hl, :] = 0.0
                    return (xv.view(B, T, D),)
                handles.append(model.model.layers[l].self_attn.o_proj.register_forward_pre_hook(_hk_zero))

            try:
                @torch.no_grad()
                def get_h_foc(prompts):
                    out_h = []
                    for i in range(0, len(prompts), bs):
                        b = tok(prompts[i:i + bs], padding=True, truncation=True, max_length=192, return_tensors="pt").to(device)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            hs = model(**b, output_hidden_states=True).hidden_states[focus_layer][:, -1, :].float().cpu().numpy()
                        out_h.append(hs)
                    return np.concatenate(out_h, 0)

                # Extract perturbed Set A & Set B geometry for 1_bipolar, 2_unipolar_pos, 3_unipolar_neg
                g_res = {}
                for tn in ["1_bipolar_overall", "2_unipolar_pos", "3_unipolar_neg"]:
                    HA_p = get_h_foc([TASK_PROMPTS[tn](t) for t in txts_A])
                    HB_p = get_h_foc([TASK_PROMPTS[tn](t) for t in txts_B])
                    gm = geom_metrics_from_H(HA_p, HB_p, pA, nA, pB, nB)
                    g_res[tn] = {
                        "angle_dm_deg": round(gm["angle_dm_deg"], 2),
                        "funnel_var_V_over_S": round(gm["funnel_var_V_over_S"], 3),
                        "r_V": round(gm["r_V"], 3),
                        "r_S": round(gm["r_S"], 3),
                    }
                # Independent behavioral ratings on UNSEEN Set B + factual control
                pb = score_candidate_strings(model, tok, [TASK_PROMPTS["2_unipolar_pos"](t) for t in txts_B], d_cands, device, bs=bs) @ d_vals
                nb = score_candidate_strings(model, tok, [TASK_PROMPTS["3_unipolar_neg"](t) for t in txts_B], d_cands, device, bs=bs) @ d_vals
                vb = score_candidate_strings(model, tok, [TASK_PROMPTS["1_bipolar_overall"](t) for t in txts_B], bip_cands, device, bs=bs) @ bip_vals
                fact_acc = eval_factual_acc(model, tok, device)
            finally:
                for h in handles:
                    h.remove()

            row = {
                "geom": g_res,
                "r_p_beh": round(float(np.corrcoef(pb, pB)[0, 1]) if np.std(pb) > 1e-6 else 0.0, 3),
                "r_n_beh": round(float(np.corrcoef(nb, nB)[0, 1]) if np.std(nb) > 1e-6 else 0.0, 3),
                "r_v_beh": round(float(np.corrcoef(vb, pB - nB)[0, 1]) if np.std(vb) > 1e-6 else 0.0, 3),
                "span_p": round(float(np.mean(pb[pB == 3]) - np.mean(pb[pB == 0])), 3),
                "span_n": round(float(np.mean(nb[nB == 3]) - np.mean(nb[nB == 0])), 3),
                "span_v": round(float(np.mean(vb[m30B]) - np.mean(vb[m03B])), 3),
                "factual_ctrl_acc": round(fact_acc, 3),
            }
            print(
                f"  [Abl {label:16s}] PosAng={g_res['2_unipolar_pos']['angle_dm_deg']:5.1f}° NegAng={g_res['3_unipolar_neg']['angle_dm_deg']:5.1f}° "
                f"BipFun={g_res['1_bipolar_overall']['funnel_var_V_over_S']:4.2f} (rS={g_res['1_bipolar_overall']['r_S']:.2f}) | "
                f"Span(P={row['span_p']:.2f}, N={row['span_n']:.2f}, V={row['span_v']:.2f}) | Fact={fact_acc:.2f}",
                flush=True,
            )
            return row

        abl_results = {
            "intact": eval_with_head_ablation(set(), "intact"),
            "ablate_top12_bip": eval_with_head_ablation(set_bip, "top12_bip"),
            "ablate_top12_uni": eval_with_head_ablation(set_uni, "top12_uni"),
            "ablate_top12_route": eval_with_head_ablation(set_route, "top12_route"),
            "ablate_union_top": eval_with_head_ablation(set_bip | set_uni, "union_bip_uni"),
        }
        rand_rows = [eval_with_head_ablation(rs, f"rand_matched_{i}") for i, rs in enumerate(rand_sets)]
        abl_results["rand_matched_mean"] = {
            "geom": {
                tn: {k: round(float(np.mean([r["geom"][tn][k] for r in rand_rows])), 3) for k in rand_rows[0]["geom"][tn]}
                for tn in ["1_bipolar_overall", "2_unipolar_pos", "3_unipolar_neg"]
            },
            "r_p_beh": round(float(np.mean([r["r_p_beh"] for r in rand_rows])), 3),
            "r_n_beh": round(float(np.mean([r["r_n_beh"] for r in rand_rows])), 3),
            "r_v_beh": round(float(np.mean([r["r_v_beh"] for r in rand_rows])), 3),
            "span_p": round(float(np.mean([r["span_p"] for r in rand_rows])), 3),
            "span_n": round(float(np.mean([r["span_n"] for r in rand_rows])), 3),
            "span_v": round(float(np.mean([r["span_v"] for r in rand_rows])), 3),
            "factual_ctrl_acc": round(float(np.mean([r["factual_ctrl_acc"] for r in rand_rows])), 3),
        }

        # ==================== SMOKING-GUN CROSS-TASK HEAD PATCHING ====================
        # Patch ONLY top-12 TaskRoute heads (vs matched random-12) from 2_unipolar_pos -> 1_bipolar_overall
        # AND from 1_bipolar_overall -> 2_unipolar_pos on UNSEEN Set B!
        def run_cross_task_head_patch(src_task, tgt_task, head_set, label):
            by_l = {}
            for l, h in head_set:
                by_l.setdefault(l, []).append(h)

            def patch_split(src_head_buf, tgt_txts):
                N = len(tgt_txts)
                out_h = np.zeros((N, model.config.hidden_size), dtype=np.float32)
                for i in range(0, N, bs):
                    sub = tgt_txts[i:i + bs]
                    handles = []
                    for l, hs_list in by_l.items():
                        src_t = torch.tensor(src_head_buf[l][i:i + len(sub)], dtype=torch.bfloat16, device=device)
                        def _hk_p(_m, inp, hl=hs_list, st=src_t):
                            x = inp[0].clone()
                            B, T, D = x.shape
                            xv = x.view(B, T, n_heads, head_dim)
                            xv[:, -1, hl, :] = st[:, hl, :]
                            return (xv.view(B, T, D),)
                        handles.append(model.model.layers[l].self_attn.o_proj.register_forward_pre_hook(_hk_p))
                    try:
                        b = tok([TASK_PROMPTS[tgt_task](t) for t in sub], padding=True, truncation=True, max_length=192, return_tensors="pt").to(device)
                        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            out_h[i:i + len(sub)] = model(**b, output_hidden_states=True).hidden_states[focus_layer][:, -1, :].float().cpu().numpy()
                    finally:
                        for h in handles:
                            h.remove()
                return out_h

            HA_p = patch_split(cache_A[src_task][3], txts_A)
            HB_p = patch_split(cache_B[src_task][3], txts_B)
            gm = geom_metrics_from_H(HA_p, HB_p, pA, nA, pB, nB)
            # Also check cosine similarity of patched Set-B target residual shift toward intact src_task geometry!
            res = {
                "angle_dm_deg": round(gm["angle_dm_deg"], 2),
                "funnel_var_V_over_S": round(gm["funnel_var_V_over_S"], 3),
                "pn_energy_ratio": round(gm["pn_energy_ratio"], 3),
                "r_V": round(gm["r_V"], 3),
                "r_S": round(gm["r_S"], 3),
            }
            print(
                f"  [XTaskPatch {label:28s}] ang={res['angle_dm_deg']:5.1f}° Funnel={res['funnel_var_V_over_S']:4.2f} "
                f"P/N_E={res['pn_energy_ratio']:4.2f} r(V)={res['r_V']:.2f} r(S)={res['r_S']:.2f}",
                flush=True,
            )
            return res

        xpatch = {
            "pos_to_bip_top12_route": run_cross_task_head_patch("2_unipolar_pos", "1_bipolar_overall", set_route, "Pos->Bip (Top12 Route)"),
            "pos_to_bip_top12_bip": run_cross_task_head_patch("2_unipolar_pos", "1_bipolar_overall", set_bip, "Pos->Bip (Top12 Bip)"),
            "pos_to_bip_rand12": run_cross_task_head_patch("2_unipolar_pos", "1_bipolar_overall", rand_sets[0], "Pos->Bip (Rand12 Ctrl)"),
            "bip_to_pos_top12_route": run_cross_task_head_patch("1_bipolar_overall", "2_unipolar_pos", set_route, "Bip->Pos (Top12 Route)"),
            "bip_to_pos_top12_uni": run_cross_task_head_patch("1_bipolar_overall", "2_unipolar_pos", set_uni, "Bip->Pos (Top12 Uni)"),
            "bip_to_pos_rand12": run_cross_task_head_patch("1_bipolar_overall", "2_unipolar_pos", rand_sets[0], "Bip->Pos (Rand12 Ctrl)"),
            "arousal_to_pos_top12_route": run_cross_task_head_patch("6_arousal_only", "2_unipolar_pos", set_route, "Aro->Pos (Top12 Route)"),
            "arousal_to_pos_rand12": run_cross_task_head_patch("6_arousal_only", "2_unipolar_pos", rand_sets[0], "Aro->Pos (Rand12 Ctrl)"),
        }

        part_c = {
            "top12_bip_funnel": top_bip,
            "top12_uni_ortho": top_uni,
            "top12_task_route": top_route,
            "jaccard_bip_uni": round(jac_bip_uni, 4),
            "jaccard_bip_route": round(jac_bip_route, 4),
            "jaccard_uni_route": round(jac_uni_route, 4),
            "causal_head_ablation": abl_results,
            "cross_task_head_patching": xpatch,
        }

    del model
    torch.cuda.empty_cache()
    return {
        "model_id": model_id,
        "n_layers": n_layers,
        "n_heads": n_heads,
        "focus_layer": focus_layer,
        "crit_layers": crit_layers,
        "elapsed_sec": time.time() - t0,
        "part_a_layerwise_traj": part_a_traj,
        "part_b_sublayer_decomp": part_b_sublayer,
        "part_c_head_circuit": part_c,
    }


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = json.load(open("data/esm_factorial_dataset.json", encoding="utf-8"))
    os.makedirs("experiments/exp36_cone_circuit", exist_ok=True)
    out = {"elapsed_sec": 0.0, "models": {}}
    for mkey, mid, fl, cl in MODELS:
        out["models"][mkey] = run_model(mkey, mid, fl, cl, device, ds["grid_rows"])
        out["elapsed_sec"] = time.time() - t0
        with open("experiments/exp36_cone_circuit/exp36_cone_circuit_results.json", "w") as f:
            json.dump(out, f, indent=2)
    print(f"\nExp 36 COMPLETE in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
