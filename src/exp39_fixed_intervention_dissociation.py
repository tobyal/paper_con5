"""
Exp 39 (Round 10 — Experiment C: True Functional Dissociation Under ONE FIXED Shared Intervention):
Resolves the key limitation of Exp 32 & Exp 35 (where each task used its own task-fitted LEACE projector).

Tests TWO strictly fixed, zero-task-leakage projector sets (fitted ONCE on Set A and applied UNCHANGED
across ALL evaluation tasks + non-affective controls):
  1. FIXED_HELD_OUT_PROMPT: Fit ONE projector set (P, N, V, S, PN_2D) strictly on 4_primary_emo Set A
     (a completely held-out 5th prompt NEVER used in evaluation!) -> apply IDENTICALLY to:
       * 2_unipolar_pos, 3_unipolar_neg, 1_bipolar_overall, 5_mixed_nonleading,
       * Non-Affective Physical Intensity 0-3 Rating Control (from Exp 37 physical antonyms!),
       * 20-item Factual Recall Control!
  2. FIXED_POOLED_SHARED: Fit ONE projector set on Set A pooled across tasks (single shared subspace).

PLUS 4 Rigorous Mechanistic Controls:
  - Part A (Cross-Task Single-Projector Functional Dissociation + Non-Affective Controls)
  - Part B (Continuous Erasure Strength Sweep λ ∈ {0.0, 0.25, 0.50, 0.75, 1.0, 1.25} with
            EXACT Per-Sample Perturbation-Norm-Matched Random Controls ||Δh_rand|| == ||Δh_LEACE||!)
  - Part C (Within-SAME-Task Independent P vs N Manipulation inside 5_mixed_nonleading AND a unified
            single-prompt dual-rating format: can fixed LEACE_P vs LEACE_N independently shift positive
            vs negative judgment inside the EXACT SAME task?)
  - Part D (Cross-Scenario 1D Positive Restoration: erase P on bittersweet (3,3) of Scenario i using
            fixed LEACE_P, and graft ONLY the 1D P coordinate from pure (3,0) of a COMPLETELY DIFFERENT
            Scenario (i+1)%6 vs same-scenario donor vs pure-negative (0,3) negative-control donor!)

Models: Qwen2.5-7B-Instruct (L23), Qwen2.5-3B-Instruct (L30), Llama-3.2-3B-Instruct (L23).
"""
import json, os, time
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from exp31_task_dependent_aggregation import TASK_PROMPTS
from exp32_causal_pn_dissociation import eval_factual_acc
from exp34_negativity_bias_origin import score_candidates_exact
from exp35_cross_family_leace_and_generation import fit_leace_projector

MODELS = [
    ("qwen7b_inst", "Qwen/Qwen2.5-7B-Instruct", 23),
    ("qwen3b_inst", "Qwen/Qwen2.5-3B-Instruct", 30),
    ("llama32_3b_inst", "unsloth/Llama-3.2-3B-Instruct", 23),
]

NONAFF_PHYS_PROMPT = lambda t: (
    f'Text: "{t}"\n'
    f'Rate the strength of the physical heat, brightness, loudness, speed, wetness, or weight described in this text '
    f'on a scale from 0 (ordinary/none) to 3 (extreme). Output a single digit (0, 1, 2, or 3).\nScore:'
)


def make_leace_hook(Pmat, mu_vec, lam=1.0, rand_dir=None, norm_track=None):
    """
    If rand_dir is None: applies h' = h + lam * ((x - mu) @ P.T + mu - x) = h + lam * delta_leace.
    If rand_dir is provided (unit vector [D]): computes exact per-sample ||delta_leace||_2 and applies
    an EQUAL-NORM perturbation along rand_dir (100% exact per-sample norm-matched random control!).
    """
    Pt = torch.tensor(Pmat.T, dtype=torch.float32)
    mt = torch.tensor(mu_vec, dtype=torch.float32)
    rd = torch.tensor(rand_dir, dtype=torch.float32) if rand_dir is not None else None

    def _hk(_m, _inp, out):
        h = (out[0] if isinstance(out, tuple) else out).clone()
        dev = h.device
        x = h[:, -1, :].float()
        m_d = mt.to(dev)
        P_d = Pt.to(dev)
        delta_l = lam * (((x - m_d) @ P_d + m_d) - x)
        norms = torch.norm(delta_l, dim=-1, keepdim=True)
        if norm_track is not None:
            norm_track.append(float(norms.mean().item()))
        if rd is None:
            h[:, -1, :] = (x + delta_l).to(h.dtype)
        else:
            r_d = rd.to(dev).unsqueeze(0)  # [1, D]
            h[:, -1, :] = (x + norms * r_d).to(h.dtype)
        return (h,) + out[1:] if isinstance(out, tuple) else h

    return _hk


def run_model(mkey, model_id, focus_layer, device, grid_rows, phys_rows):
    t0 = time.time()
    print(f"\n================ EXP 39 [{mkey}]: {model_id} (L{focus_layer}) ================", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16).to(device).eval()

    bs = 16 if "7B" in model_id else 28
    D = model.config.hidden_size
    blk = model.model.layers[focus_layer - 1]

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
    pB, nB, vB, sB, catB = p_all[idx_B], n_all[idx_B], v_all[idx_B], s_all[idx_B], cat4_all[idx_B]
    txts_A = [g_txts[i] for i in idx_A]
    txts_B = [g_txts[i] for i in idx_B]
    m33, m00 = (pB == 3) & (nB == 3), (pB == 0) & (nB == 0)
    m30, m03 = (pB == 3) & (nB == 0), (pB == 0) & (nB == 3)

    # Non-affective control subset (48 physical antonym texts: pure_a=0..3 with b=0, plus extreme (3,3)!)
    phys_ctrl = [r for r in phys_rows if r["b"] == 0 or (r["a"] == 3 and r["b"] == 3)]
    phys_txts = [r["text"] for r in phys_ctrl]
    phys_gt = np.array([r["a"] for r in phys_ctrl], dtype=np.float64)

    @torch.no_grad()
    def extract_h(prompts):
        hs = []
        for i in range(0, len(prompts), bs):
            b = tok(prompts[i:i + bs], padding=True, truncation=True, max_length=192, return_tensors="pt").to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(**b, output_hidden_states=True)
            hs.append(out.hidden_states[focus_layer][:, -1, :].float().cpu().numpy())
        return np.concatenate(hs, 0)

    # ==================== BUILD TWO STRICTLY FIXED SHARED PROJECTOR SETS (ZERO PER-TASK FITTING!) ====================
    # Set 1: FIXED_HELD_OUT_PROMPT — fitted ONLY on 4_primary_emo Set A (never evaluated!)
    HA_heldout = extract_h([TASK_PROMPTS["4_primary_emo"](t) for t in txts_A])
    # Set 2: FIXED_POOLED_SHARED — fitted on Set A pooled across the 4 eval tasks (prompt-mean centered before pooling!)
    eval_tasks = ["2_unipolar_pos", "3_unipolar_neg", "1_bipolar_overall", "5_mixed_nonleading"]
    H_pool_list = []
    for tn in eval_tasks:
        Ht = extract_h([TASK_PROMPTS[tn](t) for t in txts_A])
        H_pool_list.append(Ht - Ht.mean(0, keepdims=True))
    HA_pooled = np.concatenate(H_pool_list, axis=0)
    p_pool = np.tile(pA, len(eval_tasks))
    n_pool = np.tile(nA, len(eval_tasks))
    v_pool = np.tile(vA, len(eval_tasks))
    s_pool = np.tile(sA, len(eval_tasks))

    # Notice: for applying ONE fixed projector across different prompts without prompt-offset distortion,
    # mean-free projection (x @ P.T) OR centering by each prompt's unlabelled neutral/corpus mean?
    # Better: use the EXACT projector's mean mu_fit (strictly zero info from eval tasks!) for FIXED_HELD_OUT_PROMPT,
    # AND test zero-mean orthogonal/oblique action (x - x_prompt_mean) vs fixed mu_fit!
    # Wait: in LEACE, P(x - mu) + mu = P x + (I - P) mu. Because (I - P) is rank-1 along W_inv q,
    # using the held-out prompt's mu_fit could add a constant scalar bias across prompts if mu_prompt != mu_heldout!
    # Wait: what is the cleanest way to avoid ANY prompt-shift bias while keeping the projector 100% FIXED?
    # Center ONLY by the task's unlabelled neutral baseline (or unlabelled prompt mean) — NO labels used — OR compare BOTH!
    # Even simpler: fit mu_unlab_task = mean(H_SetA_unlabelled) (pure prompt centroid, ZERO labels!) while P is 100% IDENTICAL across all 5 tasks!
    mu_unlab_by_task = {tn: extract_h([TASK_PROMPTS[tn](t) for t in txts_A]).mean(0) for tn in eval_tasks}
    mu_unlab_phys = extract_h([NONAFF_PHYS_PROMPT(t) for t in phys_txts]).mean(0)

    def build_fixed_projs(HA, p_y, n_y, v_y, s_y):
        Pp, mu0 = fit_leace_projector(HA, p_y[:, None], eps=1e-3)
        Pn, _ = fit_leace_projector(HA, n_y[:, None], eps=1e-3)
        Pv, _ = fit_leace_projector(HA, v_y[:, None], eps=1e-3)
        Ps, _ = fit_leace_projector(HA, s_y[:, None], eps=1e-3)
        Ppn, _ = fit_leace_projector(HA, np.column_stack([p_y, n_y]), eps=1e-3)
        return {"mu_fit": mu0, "LEACE_P": Pp, "LEACE_N": Pn, "LEACE_V": Pv, "LEACE_S": Ps, "LEACE_PN2D": Ppn}

    fixed_sets = {
        "FIXED_HELD_OUT_4primary": build_fixed_projs(HA_heldout, pA, nA, vA, sA),
        "FIXED_POOLED_SHARED": build_fixed_projs(HA_pooled, p_pool, n_pool, v_pool, s_pool),
    }

    rng = np.random.default_rng(99)
    rand_u = rng.standard_normal(D)
    rand_u = rand_u / np.linalg.norm(rand_u)

    d_cands = [" 0", " 1", " 2", " 3"]
    d_vals = np.array([0.0, 1.0, 2.0, 3.0])
    bip_cands = [" -3", " -2", " -1", " 0", " +1", " +2", " +3"]
    bip_vals = np.array([-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0])
    cat_cands = [" neutral", " positive", " negative", " mixed"]
    cat_keys = ["neutral", "pure_pos", "pure_neg", "mixed"]

    def eval_single_fixed_proj(Pmat, lam=1.0, rand_match=False, run_controls=True):
        norms = []
        def run_t(tn, cands, txts_in, mu_use):
            hd = None
            if Pmat is not None and lam > 0.0:
                hk = make_leace_hook(Pmat, mu_use, lam=lam, rand_dir=(rand_u if rand_match else None), norm_track=norms)
                hd = blk.register_forward_hook(hk)
            try:
                probs = score_candidates_exact(model, tok, txts_in, cands, device, bs=bs)
            finally:
                if hd is not None:
                    hd.remove()
            return probs

        pb = run_t("2_unipolar_pos", d_cands, [TASK_PROMPTS["2_unipolar_pos"](t) for t in txts_B], mu_unlab_by_task["2_unipolar_pos"]) @ d_vals
        nb = run_t("3_unipolar_neg", d_cands, [TASK_PROMPTS["3_unipolar_neg"](t) for t in txts_B], mu_unlab_by_task["3_unipolar_neg"]) @ d_vals
        vb = run_t("1_bipolar_overall", bip_cands, [TASK_PROMPTS["1_bipolar_overall"](t) for t in txts_B], mu_unlab_by_task["1_bipolar_overall"]) @ bip_vals
        pc = run_t("5_mixed_nonleading", cat_cands, [TASK_PROMPTS["5_mixed_nonleading"](t) for t in txts_B], mu_unlab_by_task["5_mixed_nonleading"])

        phys_r, fact_acc = np.nan, np.nan
        if run_controls:
            phb = run_t("phys", d_cands, [NONAFF_PHYS_PROMPT(t) for t in phys_txts], mu_unlab_phys) @ d_vals
            phys_r = float(np.corrcoef(phb, phys_gt)[0, 1]) if np.std(phb) > 1e-6 else 0.0
            hd_f = None
            if Pmat is not None and lam > 0.0:
                hd_f = blk.register_forward_hook(make_leace_hook(Pmat, mu_unlab_by_task["2_unipolar_pos"], lam=lam, rand_dir=(rand_u if rand_match else None)))
            try:
                fact_acc = eval_factual_acc(model, tok, device)
            finally:
                if hd_f is not None:
                    hd_f.remove()

        pred_c = np.array([cat_keys[j] for j in np.argmax(pc, axis=1)])
        return {
            "r_p": round(float(np.corrcoef(pb, pB)[0, 1]) if np.std(pb) > 1e-6 else 0.0, 4),
            "r_n": round(float(np.corrcoef(nb, nB)[0, 1]) if np.std(nb) > 1e-6 else 0.0, 4),
            "r_v": round(float(np.corrcoef(vb, vB)[0, 1]) if np.std(vb) > 1e-6 else 0.0, 4),
            "span_p": round(float(np.mean(pb[pB == 3]) - np.mean(pb[pB == 0])), 4),
            "span_n": round(float(np.mean(nb[nB == 3]) - np.mean(nb[nB == 0])), 4),
            "span_v": round(float(np.mean(vb[m30]) - np.mean(vb[m03])), 4),
            "mix_gap": round(float(np.mean(pc[m33, 3]) - np.mean(pc[m00, 3])), 4),
            "cat4_acc": round(float(np.mean(pred_c == catB)), 4),
            # Within-SAME-TASK 5_mixed_nonleading per-class probabilities! (Part C!)
            "same_task_pPos_on_30": round(float(np.mean(pc[m30, 1])), 4),
            "same_task_pNeg_on_03": round(float(np.mean(pc[m03, 2])), 4),
            "same_task_pMix_on_33": round(float(np.mean(pc[m33, 3])), 4),
            "same_task_pNeu_on_00": round(float(np.mean(pc[m00, 0])), 4),
            "nonaff_phys_r": round(phys_r, 4) if not np.isnan(phys_r) else None,
            "factual_acc": round(fact_acc, 4) if not np.isnan(fact_acc) else None,
            "mean_delta_norm": round(float(np.mean(norms)), 3) if norms else 0.0,
        }

    # ==================== PART A & C: SINGLE FIXED PROJECTOR ACROSS ALL 5 TASKS ====================
    part_a = {}
    intact_row = eval_single_fixed_proj(None, lam=0.0, run_controls=True)
    part_a["intact"] = intact_row
    print(
        f"  [INTACT             ] Span(P={intact_row['span_p']:.2f}, N={intact_row['span_n']:.2f}, V={intact_row['span_v']:.2f}) "
        f"MixGap={intact_row['mix_gap']:+.2f} 4Way={intact_row['cat4_acc']:.2f} | "
        f"SameTask(pP30={intact_row['same_task_pPos_on_30']:.2f}, pN03={intact_row['same_task_pNeg_on_03']:.2f}, pM33={intact_row['same_task_pMix_on_33']:.2f}) | "
        f"Phys_r={intact_row['nonaff_phys_r']:.2f} Fact={intact_row['factual_acc']:.2f}",
        flush=True,
    )

    for sname, fdict in fixed_sets.items():
        part_a[sname] = {}
        print(f"  --- Fixed Projector Set: {sname} (ONE IDENTICAL MATRIX APPLIED TO ALL TASKS!) ---", flush=True)
        for pk in ["LEACE_P", "LEACE_N", "LEACE_V", "LEACE_S", "LEACE_PN2D"]:
            r = eval_single_fixed_proj(fdict[pk], lam=1.0, rand_match=False, run_controls=True)
            part_a[sname][pk] = r
            print(
                f"  [{pk:12s} λ=1.0 ] Span(P={r['span_p']:.2f}, N={r['span_n']:.2f}, V={r['span_v']:.2f}) "
                f"MixGap={r['mix_gap']:+.2f} 4Way={r['cat4_acc']:.2f} | "
                f"SameTask(pP30={r['same_task_pPos_on_30']:.2f}, pN03={r['same_task_pNeg_on_03']:.2f}, pM33={r['same_task_pMix_on_33']:.2f}) | "
                f"Phys_r={r['nonaff_phys_r']:.2f} Fact={r['factual_acc']:.2f} ||Δh||={r['mean_delta_norm']:.1f}",
                flush=True,
            )
        # Exact per-sample norm-matched random control matched to LEACE_V and LEACE_S!
        r_rv = eval_single_fixed_proj(fdict["LEACE_V"], lam=1.0, rand_match=True, run_controls=True)
        r_rs = eval_single_fixed_proj(fdict["LEACE_S"], lam=1.0, rand_match=True, run_controls=True)
        part_a[sname]["RAND_normMatch_V"] = r_rv
        part_a[sname]["RAND_normMatch_S"] = r_rs
        print(
            f"  [RAND_Match_V λ=1.0 ] Span(P={r_rv['span_p']:.2f}, N={r_rv['span_n']:.2f}, V={r_rv['span_v']:.2f}) "
            f"MixGap={r_rv['mix_gap']:+.2f} | Phys_r={r_rv['nonaff_phys_r']:.2f} Fact={r_rv['factual_acc']:.2f} ||Δh||={r_rv['mean_delta_norm']:.1f}",
            flush=True,
        )

    # ==================== PART B: CONTINUOUS ERASURE STRENGTH SWEEP (λ = 0.0 .. 1.25, FIXED_POOLED_SHARED) ====================
    print(f"  --- PART B: Continuous Strength Sweep λ ∈ [0.0, 0.25, 0.50, 0.75, 1.0, 1.25] (FIXED_POOLED_SHARED) ---", flush=True)
    fpool = fixed_sets["FIXED_POOLED_SHARED"]
    lams = [0.0, 0.25, 0.50, 0.75, 1.0, 1.25]
    part_b_sweep = {"LEACE_V": [], "LEACE_S": [], "RAND_Match_V": []}
    for lv in lams:
        rv = eval_single_fixed_proj(fpool["LEACE_V"], lam=lv, rand_match=False, run_controls=(lv in (0.0, 1.0, 1.25)))
        rs = eval_single_fixed_proj(fpool["LEACE_S"], lam=lv, rand_match=False, run_controls=(lv in (0.0, 1.0, 1.25)))
        rr = eval_single_fixed_proj(fpool["LEACE_V"], lam=lv, rand_match=True, run_controls=False)
        rv["lam"] = rs["lam"] = rr["lam"] = lv
        part_b_sweep["LEACE_V"].append(rv)
        part_b_sweep["LEACE_S"].append(rs)
        part_b_sweep["RAND_Match_V"].append(rr)
        print(
            f"  [λ={lv:4.2f}] LEACE_V: Span_V={rv['span_v']:.2f}, MixGap={rv['mix_gap']:+.2f} (||Δ||={rv['mean_delta_norm']:.1f}) | "
            f"LEACE_S: Span_V={rs['span_v']:.2f}, MixGap={rs['mix_gap']:+.2f} (||Δ||={rs['mean_delta_norm']:.1f}) | "
            f"RAND: Span_V={rr['span_v']:.2f}, MixGap={rr['mix_gap']:+.2f}",
            flush=True,
        )

    # ==================== PART D: CROSS-SCENARIO 1D POSITIVE RESTORATION ====================
    print(f"  --- PART D: Cross-Scenario 1D P-Restoration (Pure (3,0) from DIFFERENT Scenario -> Erased (3,3)!) ---", flush=True)
    sc_B = list(dict.fromkeys(grid_rows[i]["scenario_id"] for i in idx_B))
    t33 = [next(r["text"] for r in grid_rows if r["scenario_id"] == s and r["p"] == 3 and r["n"] == 3) for s in sc_B]
    t30 = [next(r["text"] for r in grid_rows if r["scenario_id"] == s and r["p"] == 3 and r["n"] == 0) for s in sc_B]
    t03 = [next(r["text"] for r in grid_rows if r["scenario_id"] == s and r["p"] == 0 and r["n"] == 3) for s in sc_B]

    p33_pr = [TASK_PROMPTS["2_unipolar_pos"](t) for t in t33]
    p30_pr = [TASK_PROMPTS["2_unipolar_pos"](t) for t in t30]
    p03_pr = [TASK_PROMPTS["2_unipolar_pos"](t) for t in t03]

    # Fixed 1D P direction from FIXED_POOLED_SHARED (I - P_P = a b^T; extract unit direction from Set A pooled dm_p!)
    P_p_fixed = fpool["LEACE_P"]
    mu_pos_unlab = mu_unlab_by_task["2_unipolar_pos"]
    H30 = extract_h(p30_pr)
    H03 = extract_h(p03_pr)
    # Cross-scenario rolled donors: Scenario (i+1)%6!
    H30_cross = np.roll(H30, shift=1, axis=0)
    H03_cross = np.roll(H03, shift=1, axis=0)

    def eval_restore(donor_H=None, erase=True):
        hd = None
        if erase:
            Pt = torch.tensor(P_p_fixed.T, dtype=torch.float32, device=device)
            mt = torch.tensor(mu_pos_unlab, dtype=torch.float32, device=device)
            # Notice: x_erased = (x - m) @ P.T + m removes the exact 1D oblique component (x - m) @ (I - P).T!
            # Grafting donor's exact 1D component adds (donor - m) @ (I - P).T!
            It_minus_Pt = torch.eye(D, dtype=torch.float32, device=device) - Pt
            dt_t = torch.tensor(donor_H, dtype=torch.float32, device=device) if donor_H is not None else None
            def _hkr(_m, _inp, out):
                h = (out[0] if isinstance(out, tuple) else out).clone()
                x = h[:, -1, :].float()
                x_new = (x - mt) @ Pt + mt
                if dt_t is not None:
                    x_new = x_new + (dt_t - mt) @ It_minus_Pt
                h[:, -1, :] = x_new.to(h.dtype)
                return (h,) + out[1:] if isinstance(out, tuple) else h
            hd = blk.register_forward_hook(_hkr)
        try:
            pb = score_candidates_exact(model, tok, p33_pr, d_cands, device, bs=6) @ d_vals
        finally:
            if hd is not None:
                hd.remove()
        return round(float(np.mean(pb)), 4)

    part_d_restore = {
        "intact_33_p_beh": eval_restore(None, erase=False),
        "erased_LEACE_P_33": eval_restore(None, erase=True),
        "restored_same_scenario_30": eval_restore(H30, erase=True),
        "restored_CROSS_scenario_30": eval_restore(H30_cross, erase=True),
        "negative_ctrl_CROSS_scenario_03": eval_restore(H03_cross, erase=True),
    }
    print(f"  [Part D Restore] {part_d_restore}", flush=True)

    del model
    torch.cuda.empty_cache()
    return {
        "model_id": model_id,
        "focus_layer": focus_layer,
        "elapsed_sec": round(time.time() - t0, 1),
        "part_a_fixed_dissociation": part_a,
        "part_b_strength_sweep": part_b_sweep,
        "part_d_cross_scenario_restore": part_d_restore,
    }


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = json.load(open("data/esm_factorial_dataset.json", encoding="utf-8"))
    phys_ctrl = json.load(open("experiments/exp37_acute_cone_specificity/non_affective_factorial_controls.json", encoding="utf-8"))["physical_antonyms"]
    os.makedirs("experiments/exp39_fixed_intervention", exist_ok=True)
    out = {"elapsed_sec": 0.0, "models": {}}
    for mkey, mid, fl in MODELS:
        out["models"][mkey] = run_model(mkey, mid, fl, device, ds["grid_rows"], phys_ctrl)
        out["elapsed_sec"] = round(time.time() - t0, 1)
        with open("experiments/exp39_fixed_intervention/exp39_fixed_intervention_results.json", "w") as f:
            json.dump(out, f, indent=2)
    print(f"\nExp 39 COMPLETE in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
