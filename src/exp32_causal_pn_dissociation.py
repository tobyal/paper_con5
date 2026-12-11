"""
Exp 32 (Round 8 — Section 5F & 5G Causal Functional Verification):
Selective P-Only vs. N-Only vs. Bipolar-V-Only vs. Total-S-Only Causal LEACE,
Minimal-Pair Selective P/N Activation Patching & Restoration, and Frequency-Controlled
Unsupervised SAE P/N Causal Dissociation!

Directly tests H1 (Bipolar) vs H2/H3 (Separable Bivariate Substrates + Behavioral Funnel)
using INDEPENDENT UNIPOLAR & BIPOLAR BEHAVIORAL RATINGS (NOT next-token Top-2!),
with Set A (fit) -> UNSEEN Set B (confirm) + Factual Recall non-affective preservation control:

  Part A (Qwen2.5-3B-Instruct & Qwen2.5-7B-Instruct):
    Exact closed-form LEACE projectors fitted on Set A factorial grid (where Cov(p,n)=0):
      - LEACE_P_only (Z=[p])       -> selectively degrades behavioral P while sparing N?
      - LEACE_N_only (Z=[n])       -> selectively degrades behavioral N while sparing P?
      - LEACE_V_bipolar (Z=[p-n])  -> degrades bipolar overall V while sparing P & N?
      - LEACE_S_total (Z=[p+n])    -> degrades Mixed vs Neutral while sparing bipolar V?
      - LEACE_PN_2D (Z=[p,n])      -> degrades all affective ratings
      - RAND_1D & RAND_2D          -> matched-rank zero-effect controls
    Plus 20-item Factual Recall preservation check!

  Part B (Qwen2.5-3B-Instruct):
    Minimal-Pair Selective P-Only Patch [(3,3) -> (0,3)] & N-Only Patch [(3,3) -> (3,0)]
    across layers L16..L34, plus Exact Restoration after LEACE_P_only!

  Part C (Qwen2.5-3B-Instruct L30 Unsupervised Top-K SAE):
    Frequency-matched 1,000-trial random Jaccard null control + Zero-Shot (p,n) matrix tracking
    on UNSEEN Set B/C & Vivid_NonAffective + Causal 0.2% SAE P-Module vs N-Module Ablation on
    behavioral P_beh and N_beh ratings!
"""
import json, os, time
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from scipy.stats import wilcoxon

from exp16_per_rater_mixed_leace import fit_leace_projector
from exp17_unsupervised_sae_modules import TopKSAE
from exp30_bipolar_vs_bivariate_geometry import ols_slopes_2var
from exp31_task_dependent_aggregation import TASK_PROMPTS, score_candidate_strings

FACTUAL_CTRL = [
    ("The capital city of France is", " Paris"),
    ("The chemical symbol for gold is", " Au"),
    ("The largest planet in our solar system is", " Jupiter"),
    ("The author who wrote Hamlet is William", " Shakespeare"),
    ("Water freezes at zero degrees", " Celsius"),
    ("The capital city of Japan is", " Tokyo"),
    ("The square root of sixty-four is", " 8"),
    ("The continent where Brazil is located is South", " America"),
    ("The planet closest to the Sun is", " Mercury"),
    ("The language primarily spoken in Spain is", " Spanish"),
    ("The capital city of Italy is", " Rome"),
    ("The chemical formula for water is", " H"),
    ("There are seven days in a", " week"),
    ("The ocean between Europe and North America is the", " Atlantic"),
    ("The capital city of Germany is", " Berlin"),
    ("The opposite of hot is", " cold"),
    ("Earth orbits around the", " Sun"),
    ("The capital city of Egypt is", " Cairo"),
    ("Twelve divided by three equals", " 4"),
    ("The largest mammal on Earth is the blue", " whale"),
]


def eval_factual_acc(model, tok, device):
    ps = [x[0] for x in FACTUAL_CTRL]
    tids = [tok.encode(x[1], add_special_tokens=False)[0] for x in FACTUAL_CTRL]
    b = tok(ps, padding=True, truncation=True, max_length=64, return_tensors="pt").to(device)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        lg = model(**b).logits[:, -1, :].float()
        preds = torch.argmax(lg, dim=-1).cpu().tolist()
    return float(np.mean([int(preds[i] == tids[i]) for i in range(len(tids))]))


def run_model_part_a(mkey, model_id, focus_layer, device, grid_rows, quartet_rows, do_part_bc=False):
    t0 = time.time()
    print(f"\n================ EXP 32 [{mkey}]: {model_id} (L{focus_layer}) ================", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16).to(device).eval()

    bs = 20 if "7B" in model_id else 36
    splits = np.array([r["split"] for r in grid_rows])
    p_all = np.array([r["p"] for r in grid_rows], dtype=np.float64)
    n_all = np.array([r["n"] for r in grid_rows], dtype=np.float64)
    v_all = p_all - n_all
    s_all = p_all + n_all
    cat4_all = np.array([r["cat4"] for r in grid_rows])

    idx_A = np.where(splits == "setA_dev")[0]
    idx_B = np.where(splits == "setB_unseen")[0]
    idx_C = np.where(splits == "setC_unseen_family")[0]
    g_txts = [r["text"] for r in grid_rows]

    @torch.no_grad()
    def extract_h(prompts):
        hs = []
        for i in range(0, len(prompts), bs):
            b = tok(prompts[i:i + bs], padding=True, truncation=True, max_length=180, return_tensors="pt").to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(**b, output_hidden_states=True)
            hs.append(out.hidden_states[focus_layer][:, -1, :].float().cpu().numpy())
        return np.concatenate(hs, 0)

    # Fit exact closed-form LEACE projectors strictly on Set A for EACH task's own residual geometry!
    # Wait: to test whether ONE shared representation at focus_layer carries separable P, N, V, S across tasks,
    # we fit LEACE on Set A pooled across the 4 behavioral prompt templates (so Cov(p,n)=0 identically across all 4 tasks!)
    # AND also verify task-matched LEACE gives the same selectivity!
    eval_tasks = ["2_unipolar_pos", "3_unipolar_neg", "1_bipolar_overall", "5_mixed_nonleading"]
    H_A_by_task = {tn: extract_h([TASK_PROMPTS[tn](g_txts[i]) for i in idx_A]) for tn in eval_tasks}

    # Build task-specific exact LEACE projectors from Set A (zero leakage to Set B!)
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
            "mu": mu_t,
            "intact": None,
            "LEACE_P_only": Pp,
            "LEACE_N_only": Pn,
            "LEACE_V_bipolar": Pv,
            "LEACE_S_total": Ps,
            "LEACE_PN_2D": Ppn,
            "RAND_1D_ctrl": P_rand1,
            "RAND_2D_ctrl": P_rand2,
        }

    # Precompute UNSEEN Set B prompts
    pB_txts = [g_txts[i] for i in idx_B]
    pB, nB, vB, sB, catB = p_all[idx_B], n_all[idx_B], v_all[idx_B], s_all[idx_B], cat4_all[idx_B]
    m33 = (pB == 3) & (nB == 3)
    m00 = (pB == 0) & (nB == 0)
    m30 = (pB == 3) & (nB == 0)
    m03 = (pB == 0) & (nB == 3)

    d_cands = [" 0", " 1", " 2", " 3"]
    d_vals = np.array([0.0, 1.0, 2.0, 3.0])
    bip_cands = [" -3", " -2", " -1", " 0", " +1", " +2", " +3"]
    bip_vals = np.array([-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0])
    cat_cands = [" neutral", " positive", " negative", " mixed"]
    cat_keys = ["neutral", "pure_pos", "pure_neg", "mixed"]

    blk = model.model.layers[focus_layer - 1]
    cond_names = ["intact", "LEACE_P_only", "LEACE_N_only", "LEACE_V_bipolar", "LEACE_S_total", "LEACE_PN_2D", "RAND_1D_ctrl", "RAND_2D_ctrl"]

    part_a = {}
    for cname in cond_names:
        def run_with_leace(tn, cands):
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
                probs = score_candidate_strings(model, tok, [TASK_PROMPTS[tn](t) for t in pB_txts], cands, device, bs=bs)
            finally:
                if hd is not None:
                    hd.remove()
            return probs

        pb = run_with_leace("2_unipolar_pos", d_cands) @ d_vals
        nb = run_with_leace("3_unipolar_neg", d_cands) @ d_vals
        vb = run_with_leace("1_bipolar_overall", bip_cands) @ bip_vals
        pc = run_with_leace("5_mixed_nonleading", cat_cands)

        # Factual preservation control (apply P_only/V_bipolar/PN_2D projector from 2_unipolar_pos to factual recall!)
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
        r_p = float(np.corrcoef(pb, pB)[0, 1]) if np.std(pb) > 1e-6 else 0.0
        r_n = float(np.corrcoef(nb, nB)[0, 1]) if np.std(nb) > 1e-6 else 0.0
        r_v = float(np.corrcoef(vb, vB)[0, 1]) if np.std(vb) > 1e-6 else 0.0
        # Sensitivity range: mean(p=3) - mean(p=0) for P_beh, and mean(n=3) - mean(n=0) for N_beh!
        span_p = float(np.mean(pb[pB == 3]) - np.mean(pb[pB == 0]))
        span_n = float(np.mean(nb[nB == 3]) - np.mean(nb[nB == 0]))
        span_v = float(np.mean(vb[m30]) - np.mean(vb[m03]))
        # Mixed (3,3) vs Neutral (0,0) probability gap on P(mixed)
        mix_vs_neu_gap = float(np.mean(pc[m33, 3]) - np.mean(pc[m00, 3]))
        row = {
            "r_p_beh": r_p, "r_n_beh": r_n, "r_v_beh": r_v,
            "span_p_3_minus_0": span_p, "span_n_3_minus_0": span_n, "span_v_30_minus_03": span_v,
            "p_beh_on_33": float(np.mean(pb[m33])), "n_beh_on_33": float(np.mean(nb[m33])),
            "v_beh_on_33": float(np.mean(vb[m33])),
            "cat4_overall_acc": float(np.mean(pred_c == catB)),
            "cat4_mixed_acc": float(np.mean(pred_c[catB == "mixed"] == "mixed")),
            "mix_vs_neu_prob_gap": mix_vs_neu_gap,
            "factual_ctrl_acc": fact_acc,
        }
        part_a[cname] = row
        print(
            f"  [Part A {cname:16s}] r(P={r_p:.2f}, N={r_n:.2f}, V={r_v:.2f}) | "
            f"Span(P={span_p:+.2f}, N={span_n:+.2f}, V={span_v:+.2f}) | "
            f"(3,3) P={row['p_beh_on_33']:.2f} N={row['n_beh_on_33']:.2f} | "
            f"4Way={row['cat4_overall_acc']:.2f} MixGap={mix_vs_neu_gap:+.2f} | Fact={fact_acc:.2f}",
            flush=True,
        )

    # ==================== PART B: Selective P-Only & N-Only Causal Activation Patching + Restoration ====================
    part_b = {}
    if do_part_bc:
        print("\n================ PART B: Selective P-Only [(3,3)->(0,3)] & N-Only [(3,3)->(3,0)] Causal Patching ================", flush=True)
        # 6 unseen Set B scenarios!
        sc_B = sorted(list(set(grid_rows[i]["scenario_id"] for i in idx_B)))
        txts_33 = [next(r["text"] for r in grid_rows if r["scenario_id"] == s and r["p"] == 3 and r["n"] == 3) for s in sc_B]
        txts_03 = [next(r["text"] for r in grid_rows if r["scenario_id"] == s and r["p"] == 0 and r["n"] == 3) for s in sc_B]
        txts_30 = [next(r["text"] for r in grid_rows if r["scenario_id"] == s and r["p"] == 3 and r["n"] == 0) for s in sc_B]

        patch_layers = [12, 16, 20, 24, 26, 28, 30, 32, 34]

        def run_selective_patch(src_txts, tgt_txts, pname):
            """Patch residual stream at final token from src -> tgt on BOTH 2_unipolar_pos AND 3_unipolar_neg!"""
            res_p = {}
            for tn, r_key in [("2_unipolar_pos", "p_beh"), ("3_unipolar_neg", "n_beh")]:
                p_src = [TASK_PROMPTS[tn](t) for t in src_txts]
                p_tgt = [TASK_PROMPTS[tn](t) for t in tgt_txts]
                base_src = score_candidate_strings(model, tok, p_src, d_cands, device, bs=12) @ d_vals
                base_tgt = score_candidate_strings(model, tok, p_tgt, d_cands, device, bs=12) @ d_vals
                # Capture src hidden states at all patch_layers
                b_s = tok(p_src, padding=True, truncation=True, max_length=180, return_tensors="pt").to(device)
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    hs_s = model(**b_s, output_hidden_states=True).hidden_states
                by_l = {}
                for li in patch_layers:
                    pv = hs_s[li][:, -1, :].detach()
                    def _phk(_m, _inp, out, v=pv):
                        h = (out[0] if isinstance(out, tuple) else out).clone()
                        h[:, -1, :] = v.to(h.dtype)
                        return (h,) + out[1:] if isinstance(out, tuple) else h
                    hd = model.model.layers[li - 1].register_forward_hook(_phk)
                    try:
                        patched = score_candidate_strings(model, tok, p_tgt, d_cands, device, bs=12) @ d_vals
                    finally:
                        hd.remove()
                    by_l[str(li)] = {
                        "mean_val": float(np.mean(patched)),
                        "delta_from_tgt": float(np.mean(patched - base_tgt)),
                    }
                res_p[r_key] = {
                    "clean_src": float(np.mean(base_src)),
                    "clean_tgt": float(np.mean(base_tgt)),
                    "by_layer": by_l,
                }
            print(f"  [Patch {pname}] Clean Src(P={res_p['p_beh']['clean_src']:.2f}, N={res_p['n_beh']['clean_src']:.2f}) -> "
                  f"Tgt(P={res_p['p_beh']['clean_tgt']:.2f}, N={res_p['n_beh']['clean_tgt']:.2f})", flush=True)
            for li in [20, 26, 30, 34]:
                dp = res_p["p_beh"]["by_layer"][str(li)]["delta_from_tgt"]
                dn = res_p["n_beh"]["by_layer"][str(li)]["delta_from_tgt"]
                print(f"    L{li:02d}: ΔP_beh={dp:+.2f} | ΔN_beh={dn:+.2f}", flush=True)
            return res_p

        part_b["P_only_patch_33_to_03"] = run_selective_patch(txts_33, txts_03, "P-Only (3,3)->(0,3)")
        part_b["N_only_patch_33_to_30"] = run_selective_patch(txts_33, txts_30, "N-Only (3,3)->(3,0)")

        # Exact Restoration Check: Apply LEACE_P_only at L30, then restore ONLY the erased 1D P-component!
        # Since x_restored = ((x-mu)@P + (x-mu)@(I-P)) + mu == x identically, also test CROSS-CELL RESTORATION:
        # Take (3,3) erased by LEACE_P_only, and restore ONLY the 1D P-projection taken from pure (3,0) of the SAME scenario!
        p_pos_33 = [TASK_PROMPTS["2_unipolar_pos"](t) for t in txts_33]
        p_pos_30 = [TASK_PROMPTS["2_unipolar_pos"](t) for t in txts_30]
        H_pos_30 = extract_h(p_pos_30)
        Pp_pos = leace_by_task["2_unipolar_pos"]["LEACE_P_only"]
        mu_pos = leace_by_task["2_unipolar_pos"]["mu"]
        # Pure 1D P-component extracted from UNIVALENT (3,0): (h_30 - mu) @ (I - Pp_pos).T
        I_minus_P = np.eye(D) - Pp_pos
        p_comp_from_30 = torch.tensor((H_pos_30 - mu_pos) @ I_minus_P.T, dtype=torch.float32, device=device)
        Pt_pos = torch.tensor(Pp_pos.T, dtype=torch.float32, device=device)
        mt_pos = torch.tensor(mu_pos, dtype=torch.float32, device=device)

        def _restore_hk(_m, _inp, out):
            h = (out[0] if isinstance(out, tuple) else out).clone()
            x = h[:, -1, :].float()
            x_erased = (x - mt_pos) @ Pt_pos
            x_restored = x_erased + p_comp_from_30 + mt_pos
            h[:, -1, :] = x_restored.to(h.dtype)
            return (h,) + out[1:] if isinstance(out, tuple) else h

        p_intact_33 = float(np.mean(score_candidate_strings(model, tok, p_pos_33, d_cands, device, bs=12) @ d_vals))
        hd_er = blk.register_forward_hook(lambda _m, _i, o: ((lambda h: (h,) + o[1:] if isinstance(o, tuple) else h)(
            torch.cat([o[0][:, :-1, :], (((o[0][:, -1, :].float() - mt_pos) @ Pt_pos + mt_pos).to(o[0].dtype)).unsqueeze(1)], dim=1)
            if isinstance(o, tuple) else torch.cat([o[:, :-1, :], (((o[:, -1, :].float() - mt_pos) @ Pt_pos + mt_pos).to(o.dtype)).unsqueeze(1)], dim=1)
        )))
        try:
            p_erased_33 = float(np.mean(score_candidate_strings(model, tok, p_pos_33, d_cands, device, bs=12) @ d_vals))
        finally:
            hd_er.remove()
        hd_rs = blk.register_forward_hook(_restore_hk)
        try:
            p_restored_33 = float(np.mean(score_candidate_strings(model, tok, p_pos_33, d_cands, device, bs=12) @ d_vals))
        finally:
            hd_rs.remove()
        part_b["cross_cell_1d_P_restoration"] = {
            "intact_33_p_beh": p_intact_33,
            "leace_P_erased_33_p_beh": p_erased_33,
            "restored_from_univalent_30_p_beh": p_restored_33,
        }
        print(f"  [1D P-Restoration on (3,3)] Intact={p_intact_33:.2f} -> LEACE_P={p_erased_33:.2f} -> Restored from Pure (3,0)={p_restored_33:.2f}!", flush=True)

    # ==================== PART C: Frequency-Controlled Unsupervised SAE P/N Modules & Causal Ablation ====================
    part_c = {}
    if do_part_bc:
        print("\n================ PART C: Frequency-Controlled Unsupervised SAE P/N Modules & Causal Ablation ================", flush=True)
        ck = torch.load("/mnt/sda/ubuntu/lkx/papers/paper_con5/experiments/exp25_sae_gqa_bridge/sae_qwen3b_L30.pt",
                        map_location=device, weights_only=False)
        sae = TopKSAE(D, d_sae=8192, k=32).to(device)
        sae.load_state_dict(ck["state_dict"])
        sae.eval()
        smu, srms = ck["sae_mu"], ck["sae_rms"]

        @torch.no_grad()
        def sae_enc(H):
            x = torch.tensor((H - smu) / srms, dtype=torch.float32, device=device)
            z, _ = sae.encode(x)
            return z.cpu().numpy()

        # Use 4_primary_emo (exact prompt domain the unsupervised SAE was trained on!)
        H_grid_sae = extract_h([TASK_PROMPTS["4_primary_emo"](t) for t in g_txts])
        H_quart_sae = extract_h([TASK_PROMPTS["4_primary_emo"](r["text"]) for r in quartet_rows])
        Z_grid = sae_enc(H_grid_sae)
        Z_quart = sae_enc(H_quart_sae)

        # Select Top-16 Positive-only latents strictly from Set A univalent (p>0, n=0) vs (0,0),
        # and Top-16 Negative-only latents strictly from Set A univalent (p=0, n>0) vs (0,0)!
        idx_A_pos = np.where((splits == "setA_dev") & (p_all > 0) & (n_all == 0))[0]
        idx_A_neg = np.where((splits == "setA_dev") & (p_all == 0) & (n_all > 0))[0]
        idx_A_neu = np.where((splits == "setA_dev") & (p_all == 0) & (n_all == 0))[0]

        def select_mod(pos_i, ref_i, K_m=16):
            diff = Z_grid[pos_i].mean(0) - Z_grid[ref_i].mean(0)
            std = np.sqrt(Z_grid[pos_i].var(0) + Z_grid[ref_i].var(0) + 1e-6)
            return np.argsort(-(diff / std))[:K_m].tolist()

        mod_P = select_mod(idx_A_pos, idx_A_neu, 16)
        mod_N = select_mod(idx_A_neg, idx_A_neu, 16)
        obs_jac = len(set(mod_P) & set(mod_N)) / len(set(mod_P) | set(mod_N))

        # 1,000-trial FREQUENCY-MATCHED random module Jaccard null distribution (Section 5G!)
        # Match firing-rate deciles on active latents!
        fire_rates = (Z_grid > 0).mean(0)
        alive = np.where(fire_rates > 0.01)[0]
        # Compute mean firing rate bin of mod_P & mod_N and sample random 16-sets from matched-frequency pool!
        min_fr = max(0.01, float(np.percentile(fire_rates[mod_P + mod_N], 10)))
        max_fr = float(np.percentile(fire_rates[mod_P + mod_N], 90)) + 0.05
        matched_pool = np.where((fire_rates >= min_fr) & (fire_rates <= max_fr))[0]
        if len(matched_pool) < 40:
            matched_pool = alive
        null_jacs = []
        for _ in range(1000):
            s1 = set(rng.choice(matched_pool, size=16, replace=False).tolist())
            s2 = set(rng.choice(matched_pool, size=16, replace=False).tolist())
            null_jacs.append(len(s1 & s2) / len(s1 | s2))

        # Zero-shot evaluation on UNSEEN Set B, UNSEEN Set C, and Vivid_NonAffective!
        sP_B = Z_grid[idx_B][:, mod_P].mean(1)
        sN_B = Z_grid[idx_B][:, mod_N].mean(1)
        mix_mB = (pB > 0) & (nB > 0)
        bpp_s, bpn_s, _ = ols_slopes_2var(sP_B[mix_mB], pB[mix_mB], nB[mix_mB])
        bnp_s, bnn_s, _ = ols_slopes_2var(sN_B[mix_mB], pB[mix_mB], nB[mix_mB])

        sP_C = Z_grid[idx_C][:, mod_P].mean(1)
        sN_C = Z_grid[idx_C][:, mod_N].mean(1)
        pC, nC = p_all[idx_C], n_all[idx_C]
        q_conds = np.array([r["cond"] for r in quartet_rows])
        sP_sim = float(Z_quart[q_conds == "simultaneous"][:, mod_P].mean())
        sN_sim = float(Z_quart[q_conds == "simultaneous"][:, mod_N].mean())
        sP_viv = float(Z_quart[q_conds == "vivid_neutral"][:, mod_P].mean())
        sN_viv = float(Z_quart[q_conds == "vivid_neutral"][:, mod_N].mean())

        # Causal 16-latent (0.2%) SAE P-Module vs N-Module vs Freq-Matched Rand-16 Ablation on Behavioral Ratings!
        smu_t = torch.tensor(smu, dtype=torch.float32, device=device)
        rand16 = rng.choice(matched_pool, size=16, replace=False).tolist()
        sae_ab = {}
        for aname, idxs in [("intact", None), ("ablate_SAE_P_16", mod_P), ("ablate_SAE_N_16", mod_N), ("ablate_RAND_freqmatch_16", rand16)]:
            hd = None
            if idxs is not None:
                it = torch.tensor(idxs, dtype=torch.long, device=device)
                def _shk(_m, _inp, out, idx_t=it):
                    h = (out[0] if isinstance(out, tuple) else out).clone()
                    x = (h[:, -1, :].float() - smu_t) / srms
                    z, _ = sae.encode(x)
                    err = x - sae.decode(z)
                    za = z.clone(); za[:, idx_t] = 0.0
                    h[:, -1, :] = ((sae.decode(za) + err) * srms + smu_t).to(h.dtype)
                    return (h,) + out[1:] if isinstance(out, tuple) else h
                hd = blk.register_forward_hook(_shk)
            try:
                pb_a = score_candidate_strings(model, tok, [TASK_PROMPTS["2_unipolar_pos"](t) for t in pB_txts], d_cands, device, bs=bs) @ d_vals
                nb_a = score_candidate_strings(model, tok, [TASK_PROMPTS["3_unipolar_neg"](t) for t in pB_txts], d_cands, device, bs=bs) @ d_vals
            finally:
                if hd is not None:
                    hd.remove()
            sae_ab[aname] = {
                "r_p_beh": float(np.corrcoef(pb_a, pB)[0, 1]),
                "r_n_beh": float(np.corrcoef(nb_a, nB)[0, 1]),
                "p_beh_on_33": float(np.mean(pb_a[m33])),
                "n_beh_on_33": float(np.mean(nb_a[m33])),
                "span_p": float(np.mean(pb_a[pB == 3]) - np.mean(pb_a[pB == 0])),
                "span_n": float(np.mean(nb_a[nB == 3]) - np.mean(nb_a[nB == 0])),
            }
            print(f"  [SAE Causal {aname:24s}] r(P={sae_ab[aname]['r_p_beh']:.3f}, N={sae_ab[aname]['r_n_beh']:.3f}) | "
                  f"(3,3) P={sae_ab[aname]['p_beh_on_33']:.2f} N={sae_ab[aname]['n_beh_on_33']:.2f} | "
                  f"Span(P={sae_ab[aname]['span_p']:+.2f}, N={sae_ab[aname]['span_n']:+.2f})", flush=True)

        part_c = {
            "obs_jaccard_P_N": float(obs_jac),
            "freq_matched_null_jaccard_mean": float(np.mean(null_jacs)),
            "freq_matched_null_jaccard_p95": float(np.percentile(null_jacs, 95)),
            "freq_matched_pool_size": int(len(matched_pool)),
            "unseen_setB_sae_r_p": float(np.corrcoef(sP_B, pB)[0, 1]),
            "unseen_setB_sae_r_n": float(np.corrcoef(sN_B, nB)[0, 1]),
            "unseen_setB_sae_xtalk_p_from_n": float(bpn_s / (bpp_s + 1e-8)),
            "unseen_setB_sae_xtalk_n_from_p": float(bnp_s / (bnn_s + 1e-8)),
            "unseen_setC_sae_r_p": float(np.corrcoef(sP_C, pC)[0, 1]),
            "unseen_setC_sae_r_n": float(np.corrcoef(sN_C, nC)[0, 1]),
            "sae_act_sim_vs_vivid": {"sim_P": sP_sim, "sim_N": sN_sim, "vivid_P": sP_viv, "vivid_N": sN_viv},
            "causal_sae_ablation_beh": sae_ab,
        }
        print(
            f"  [SAE Zero-Shot] ObsJac={obs_jac:.4f} (Null={np.mean(null_jacs):.4f}, pool={len(matched_pool)}) | "
            f"SetB r(P={part_c['unseen_setB_sae_r_p']:.2f}, N={part_c['unseen_setB_sae_r_n']:.2f}) XTalk({part_c['unseen_setB_sae_xtalk_p_from_n']:+.2f},{part_c['unseen_setB_sae_xtalk_n_from_p']:+.2f}) | "
            f"Sim({sP_sim:.2f},{sN_sim:.2f}) vs VividNeu({sP_viv:.2f},{sN_viv:.2f})",
            flush=True,
        )

    del model
    torch.cuda.empty_cache()
    return {"model_id": model_id, "focus_layer": focus_layer, "elapsed_sec": time.time() - t0,
            "part_a_selective_leace": part_a, "part_b_patching_restoration": part_b, "part_c_sae_pn": part_c}


def main():
    t0 = time.time()
    out_dir = "/mnt/sda/ubuntu/lkx/papers/paper_con5/experiments/exp32_causal_pn_dissociation"
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = json.load(open("/mnt/sda/ubuntu/lkx/papers/paper_con5/data/esm_factorial_dataset.json"))

    out = {"elapsed_sec": 0.0, "models": {}}
    out["models"]["qwen3b_inst"] = run_model_part_a("qwen3b_inst", "Qwen/Qwen2.5-3B-Instruct", 30, device, ds["grid_rows"], ds["quartet_rows"], do_part_bc=True)
    with open(os.path.join(out_dir, "exp32_causal_pn_results.json"), "w") as f:
        json.dump(out, f, indent=2)
    out["models"]["qwen7b_inst"] = run_model_part_a("qwen7b_inst", "Qwen/Qwen2.5-7B-Instruct", 23, device, ds["grid_rows"], ds["quartet_rows"], do_part_bc=False)

    out["elapsed_sec"] = time.time() - t0
    with open(os.path.join(out_dir, "exp32_causal_pn_results.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved Exp 32 results in {out['elapsed_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
