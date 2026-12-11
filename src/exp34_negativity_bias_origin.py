"""
Exp 34 (Round 9 — Direction 1: Origin, Layerwise Emergence, and Causal De-Biasing of Negativity Dominance):
Why do Instruct/RLHF models show strong asymmetric behavioral negativity bias (XTalk P<-N = -0.41 / -0.55
while N<-P ≈ 0) compared to Base models (-0.09), and why does LEACE_V release suppressed Positive ratings
on bittersweet (3,3) texts?

Tests 3 Matched Base vs. Instruct Pairs Across 3 Distinct Model Families (6 models):
  1. Qwen/Qwen2.5-3B               vs.  Qwen/Qwen2.5-3B-Instruct
  2. unsloth/Llama-3.2-3B          vs.  unsloth/Llama-3.2-3B-Instruct
  3. unsloth/gemma-2-2b            vs.  unsloth/gemma-2-2b-it
Plus Qwen/Qwen2.5-7B-Instruct (cached) as scale reference!

4 Controlled Analyses (Set A fit ONLY -> UNSEEN Set B & Set C evaluation):
  - Part A (Behavioral Negativity Dominance): Unipolar P_beh, N_beh, Bipolar V_beh, XTalk P<-N vs N<-P,
    Asymmetry Index = |XTalk P<-N| - |XTalk N<-P|, and Positive Suppression ΔP_supp = P(3,0) - P(3,3)
    vs Negative Suppression ΔN_supp = N(0,3) - N(3,3) (paired Wilcoxon across scenarios).
  - Part B (Layerwise Logit-Lens Trajectory): Project every layer h^(l) through final norm + lm_head
    on 2_unipolar_pos & 3_unipolar_neg to pinpoint EXACTLY where ΔP_supp(l) and XTalk P<-N emerge!
  - Part C (Readout-Axis Alignment Mechanism Test): Inside 2_unipolar_pos vs 3_unipolar_neg at focus_layer,
    measure cosine alignment of the unembedding rating direction w_rat = W_U[" 3"] - W_U[" 0"] (and final-layer
    effective readout gradient) with univalent axes u_p, u_n, bipolar d_V = norm(u_p - u_n), and d_S = norm(u_p + u_n).
    Tests Mechanism M1 (Bipolar Leakage): Does Instruct align Pos-query readout toward d_V (which subtracts n!)
    while keeping Neg-query readout aligned purely with u_n?
  - Part D (Causal Surgical De-Biasing): During 2_unipolar_pos on unseen Set B, compare:
    intact vs LEACE_N_only (fit on Set A) vs LEACE_V_bipolar vs RAND_1D.
    Does erasing N-only during the positive prompt causally eliminate negativity bias (XTalk P<-N -> ~0,
    restoring P(3,3) toward P(3,0)) WITHOUT raising false positives on (0,0) or (0,3) and WITHOUT harming
    or even improving mixed r(P_beh, p)?
"""
import json, os, time
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from sklearn.linear_model import Ridge
from scipy.stats import wilcoxon

from exp16_per_rater_mixed_leace import fit_leace_projector
from exp30_bipolar_vs_bivariate_geometry import ols_slopes_2var
from exp31_task_dependent_aggregation import TASK_PROMPTS
from exp32_causal_pn_dissociation import eval_factual_acc

MODELS = [
    ("qwen3b_base", "Qwen/Qwen2.5-3B", "qwen2.5", "base", 30),
    ("qwen3b_inst", "Qwen/Qwen2.5-3B-Instruct", "qwen2.5", "instruct", 30),
    ("llama32_3b_base", "unsloth/Llama-3.2-3B", "llama3.2", "base", 23),
    ("llama32_3b_inst", "unsloth/Llama-3.2-3B-Instruct", "llama3.2", "instruct", 23),
    ("gemma2_2b_base", "unsloth/gemma-2-2b", "gemma2", "base", 21),
    ("gemma2_2b_inst", "unsloth/gemma-2-2b-it", "gemma2", "instruct", 21),
    ("qwen7b_inst", "Qwen/Qwen2.5-7B-Instruct", "qwen2.5", "instruct", 23),
]


@torch.no_grad()
def score_candidates_exact(model, tok, prompts, cand_strings, device, bs=24):
    """Exact sequence log-probability for arbitrary 1..k token candidates (safe for BPE & SentencePiece)."""
    cand_ids = [tok.encode(c, add_special_tokens=False) for c in cand_strings]
    max_clen = max(len(c) for c in cand_ids)
    N = len(prompts)
    C = len(cand_strings)
    logp_mat = np.zeros((N, C), dtype=np.float64)

    if max_clen == 1:
        tids = [c[0] for c in cand_ids]
        for i in range(0, N, bs):
            b = tok(prompts[i:i + bs], padding=True, truncation=True, max_length=192, return_tensors="pt").to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg = F.log_softmax(model(**b).logits[:, -1, :].float(), dim=-1)[:, tids].cpu().numpy()
            logp_mat[i:i + len(lg)] = lg
    else:
        for i in range(0, N, bs):
            sub_p = prompts[i:i + bs]
            b = tok(sub_p, padding=True, truncation=True, max_length=192, return_tensors="pt").to(device)
            bsz = b["input_ids"].shape[0]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lp0 = F.log_softmax(model(**b).logits[:, -1, :].float(), dim=-1)
            for ci, cseq in enumerate(cand_ids):
                tot = lp0[:, cseq[0]].clone()
                for step in range(1, len(cseq)):
                    prefix = torch.tensor([cseq[:step]], dtype=torch.long, device=device).expand(bsz, -1)
                    full_ids = torch.cat([b["input_ids"], prefix], dim=1)
                    full_am = torch.cat([b["attention_mask"], torch.ones((bsz, step), dtype=b["attention_mask"].dtype, device=device)], dim=1)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        lps = F.log_softmax(model(input_ids=full_ids, attention_mask=full_am).logits[:, -1, :].float(), dim=-1)
                    tot = tot + lps[:, cseq[step]]
                logp_mat[i:i + bsz, ci] = tot.cpu().numpy()

    m = logp_mat.max(axis=1, keepdims=True)
    probs = np.exp(logp_mat - m)
    probs = probs / (probs.sum(axis=1, keepdims=True) + 1e-12)
    return probs


def get_digit_token_ids(tok):
    """Find cleanest single-token IDs for digits 0..3 (preferring ' 0' if single-token, else '0')."""
    sp = [tok.encode(f" {d}", add_special_tokens=False) for d in range(4)]
    if all(len(x) == 1 for x in sp):
        return [f" {d}" for d in range(4)], [x[0] for x in sp]
    raw = [tok.encode(f"{d}", add_special_tokens=False) for d in range(4)]
    return [f"{d}" for d in range(4)], [x[-1] for x in raw]


def run_model(mkey, model_id, family, variant, focus_layer, device, grid_rows):
    t0 = time.time()
    print(f"\n================ EXP 34 [{mkey}]: {model_id} (L{focus_layer}) ================", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16).to(device).eval()

    n_layers = model.config.num_hidden_layers
    bs = 16 if ("7B" in model_id or "gemma" in model_id.lower()) else 32

    splits = np.array([r["split"] for r in grid_rows])
    p_all = np.array([r["p"] for r in grid_rows], dtype=np.float64)
    n_all = np.array([r["n"] for r in grid_rows], dtype=np.float64)
    v_all = p_all - n_all
    g_txts = [r["text"] for r in grid_rows]

    idx_A = np.where(splits == "setA_dev")[0]
    idx_A_unipos = np.where((splits == "setA_dev") & (n_all == 0))[0]
    idx_A_unineg = np.where((splits == "setA_dev") & (p_all == 0))[0]
    idx_A_unival = np.where((splits == "setA_dev") & ((p_all == 0) | (n_all == 0)))[0]
    idx_B = np.where(splits == "setB_unseen")[0]
    idx_C = np.where(splits == "setC_unseen_family")[0]

    # Candidate digits — check exact tokenization!
    d_cands_sp = [" 0", " 1", " 2", " 3"]
    d_lens_sp = [len(tok.encode(c, add_special_tokens=False)) for c in d_cands_sp]
    d_cands_lens_str = f"sp_lens={d_lens_sp}"
    d_cands_1t, d_tids_1t = get_digit_token_ids(tok)
    d_vals = np.array([0.0, 1.0, 2.0, 3.0])
    bip_cands = [" -3", " -2", " -1", " 0", " +1", " +2", " +3"]
    bip_vals = np.array([-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0])
    print(f"  Tokenizer check: {d_cands_lens_str}, 1-tok digits={d_cands_1t} ({d_tids_1t})", flush=True)

    # ==================== PART A: Behavioral Negativity Dominance on UNSEEN Set B & Set C ====================
    def eval_beh_subset(idxs, label):
        txts = [g_txts[i] for i in idxs]
        ps, ns, vs = p_all[idxs], n_all[idxs], v_all[idxs]
        mix_m = (ps > 0) & (ns > 0)
        pb = score_candidates_exact(model, tok, [TASK_PROMPTS["2_unipolar_pos"](t) for t in txts], d_cands_sp, device, bs=bs) @ d_vals
        nb = score_candidates_exact(model, tok, [TASK_PROMPTS["3_unipolar_neg"](t) for t in txts], d_cands_sp, device, bs=bs) @ d_vals
        vb = score_candidates_exact(model, tok, [TASK_PROMPTS["1_bipolar_overall"](t) for t in txts], bip_cands, device, bs=bs) @ bip_vals

        bpp, bpn, _ = ols_slopes_2var(pb[mix_m], ps[mix_m], ns[mix_m])
        bnp, bnn, _ = ols_slopes_2var(nb[mix_m], ps[mix_m], ns[mix_m])
        xt_pn = float(bpn / (bpp + 1e-8))
        xt_np = float(bnp / (bnn + 1e-8))
        # Also compute slopes across ALL 16 cells (including pure cells!)
        bpp_a, bpn_a, _ = ols_slopes_2var(pb, ps, ns)
        bnp_a, bnn_a, _ = ols_slopes_2var(nb, ps, ns)
        xt_pn_all = float(bpn_a / (bpp_a + 1e-8))
        xt_np_all = float(bnp_a / (bnn_a + 1e-8))

        # Scenario-paired suppression: P(3,0) - P(3,3) vs N(0,3) - N(3,3)
        p30 = pb[(ps == 3) & (ns == 0)]
        p33 = pb[(ps == 3) & (ns == 3)]
        p00 = pb[(ps == 0) & (ns == 0)]
        p03 = pb[(ps == 0) & (ns == 3)]
        n03 = nb[(ps == 0) & (ns == 3)]
        n33 = nb[(ps == 3) & (ns == 3)]
        n00 = nb[(ps == 0) & (ns == 0)]
        n30 = nb[(ps == 3) & (ns == 0)]

        dp_supp = float(np.mean(p30 - p33))
        dn_supp = float(np.mean(n03 - n33))
        try:
            w_p = float(wilcoxon(p30, p33).pvalue) if len(p30) >= 5 else 1.0
        except Exception:
            w_p = 1.0
        try:
            w_asym = float(wilcoxon(p30 - p33, n03 - n33).pvalue) if len(p30) >= 5 else 1.0
        except Exception:
            w_asym = 1.0

        # Bipolar V_beh slope asymmetry: does N weigh more heavily than P in V_beh?
        bvp, bvn, _ = ols_slopes_2var(vb, ps, ns)
        bip_neg_ratio = float(abs(bvn) / (abs(bvp) + 1e-8))

        res = {
            "r_p_all": float(np.corrcoef(pb, ps)[0, 1]) if np.std(pb) > 1e-6 else 0.0,
            "r_n_all": float(np.corrcoef(nb, ns)[0, 1]) if np.std(nb) > 1e-6 else 0.0,
            "r_p_mixed": float(np.corrcoef(pb[mix_m], ps[mix_m])[0, 1]) if np.std(pb[mix_m]) > 1e-6 else 0.0,
            "r_n_mixed": float(np.corrcoef(nb[mix_m], ns[mix_m])[0, 1]) if np.std(nb[mix_m]) > 1e-6 else 0.0,
            "r_v_all": float(np.corrcoef(vb, vs)[0, 1]) if np.std(vb) > 1e-6 else 0.0,
            "xtalk_p_from_n_mixed": xt_pn,
            "xtalk_n_from_p_mixed": xt_np,
            "xtalk_p_from_n_all": xt_pn_all,
            "xtalk_n_from_p_all": xt_np_all,
            "asymmetry_index_mixed": float(abs(xt_pn) - abs(xt_np)),
            "asymmetry_index_all": float(abs(xt_pn_all) - abs(xt_np_all)),
            "p_30": float(np.mean(p30)), "p_33": float(np.mean(p33)), "p_00": float(np.mean(p00)), "p_03": float(np.mean(p03)),
            "n_03": float(np.mean(n03)), "n_33": float(np.mean(n33)), "n_00": float(np.mean(n00)), "n_30": float(np.mean(n30)),
            "delta_p_supp_30_minus_33": dp_supp,
            "delta_n_supp_03_minus_33": dn_supp,
            "wilcoxon_p_supp": w_p,
            "wilcoxon_asym_dp_vs_dn": w_asym,
            "bipolar_slope_p": float(bvp),
            "bipolar_slope_n": float(bvn),
            "bipolar_neg_to_pos_weight_ratio": bip_neg_ratio,
        }
        print(
            f"  [Part A {label}] r_mix(P={res['r_p_mixed']:.2f}, N={res['r_n_mixed']:.2f}, V={res['r_v_all']:.2f}) | "
            f"XTalk_mix(P<-N={xt_pn:+.2f}, N<-P={xt_np:+.2f}) | "
            f"ΔP_supp={dp_supp:+.2f} vs ΔN_supp={dn_supp:+.2f} (p_asym={w_asym:.3f}) | Bip |bN/bP|={bip_neg_ratio:.2f}",
            flush=True,
        )
        return res

    part_a_setB = eval_beh_subset(idx_B, "SetB")
    part_a_setC = eval_beh_subset(idx_C, "SetC")

    # ==================== PART B: Layerwise Logit-Lens Emergence of Negativity Suppression ====================
    # Note: For Gemma-2, final_logit_softcapping applies if present, and digits might be single tokens '0'..'3'
    # We use d_tids_1t (exact single tokens for 0..3) so logit lens works cleanly at EVERY layer!
    norm_mod = model.model.norm
    lm_head = model.lm_head
    tids_t = torch.tensor(d_tids_1t, dtype=torch.long, device=device)

    @torch.no_grad()
    def extract_all_layers_and_lens(prompts):
        """Returns: focus_H [N, D] AND logit_lens_exp [n_layers+1, N] expected digit 0..3 at each layer!"""
        N = len(prompts)
        lens_exp = np.zeros((n_layers + 1, N), dtype=np.float64)
        focus_hs = []
        for i in range(0, N, bs):
            b = tok(prompts[i:i + bs], padding=True, truncation=True, max_length=192, return_tensors="pt").to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(**b, output_hidden_states=True)
                hs_all = out.hidden_states  # tuple of n_layers+1, each [B, T, D]
                focus_hs.append(hs_all[focus_layer][:, -1, :].float().cpu().numpy())
                for li in range(n_layers + 1):
                    h_last = hs_all[li][:, -1, :]
                    h_norm = norm_mod(h_last)
                    lg = lm_head(h_norm)[:, tids_t].float()
                    pr = F.softmax(lg, dim=-1).cpu().numpy()
                    lens_exp[li, i:i + len(pr)] = pr @ d_vals
        return np.concatenate(focus_hs, 0), lens_exp

    txts_A = [g_txts[i] for i in idx_A]
    txts_B = [g_txts[i] for i in idx_B]
    HA_pos, _ = extract_all_layers_and_lens([TASK_PROMPTS["2_unipolar_pos"](t) for t in txts_A])
    HA_neg, _ = extract_all_layers_and_lens([TASK_PROMPTS["3_unipolar_neg"](t) for t in txts_A])
    HB_pos, lens_B_pos = extract_all_layers_and_lens([TASK_PROMPTS["2_unipolar_pos"](t) for t in txts_B])
    HB_neg, lens_B_neg = extract_all_layers_and_lens([TASK_PROMPTS["3_unipolar_neg"](t) for t in txts_B])

    pB, nB = p_all[idx_B], n_all[idx_B]
    m30 = (pB == 3) & (nB == 0)
    m03 = (pB == 0) & (nB == 3)
    m33 = (pB == 3) & (nB == 3)
    m00 = (pB == 0) & (nB == 0)
    mixB = (pB > 0) & (nB > 0)

    part_b_lens = []
    for li in range(1, n_layers + 1):
        pl = lens_B_pos[li]
        nl = lens_B_neg[li]
        bpp, bpn, _ = ols_slopes_2var(pl[mixB], pB[mixB], nB[mixB])
        bnp, bnn, _ = ols_slopes_2var(nl[mixB], pB[mixB], nB[mixB])
        xt_p = float(bpn / (bpp + 1e-6)) if abs(bpp) > 0.05 else 0.0
        xt_n = float(bnp / (bnn + 1e-6)) if abs(bnn) > 0.05 else 0.0
        part_b_lens.append({
            "layer": li,
            "depth_frac": round(li / n_layers, 3),
            "r_p": float(np.corrcoef(pl, pB)[0, 1]) if np.std(pl) > 1e-6 else 0.0,
            "r_n": float(np.corrcoef(nl, nB)[0, 1]) if np.std(nl) > 1e-6 else 0.0,
            "dp_supp_30_minus_33": float(np.mean(pl[m30] - pl[m33])),
            "dn_supp_03_minus_33": float(np.mean(nl[m03] - nl[m33])),
            "span_p": float(np.mean(pl[pB == 3]) - np.mean(pl[pB == 0])),
            "span_n": float(np.mean(nl[nB == 3]) - np.mean(nl[nB == 0])),
            "xtalk_p_from_n": float(np.clip(xt_p, -3.0, 3.0)),
            "xtalk_n_from_p": float(np.clip(xt_n, -3.0, 3.0)),
        })
    # Print final 6 layers of logit lens
    tail_str = " | ".join(
        f"L{r['layer']}:dP={r['dp_supp_30_minus_33']:+.2f}/dN={r['dn_supp_03_minus_33']:+.2f}"
        for r in part_b_lens[-6:]
    )
    print(f"  [Part B Logit-Lens Last 6L] {tail_str}", flush=True)

    # ==================== PART C: Mechanism M1 — Unembedding & Residual Readout Alignment ====================
    # Does 2_unipolar_pos align with Bipolar d_V (causing N to subtract from P!), while 3_unipolar_neg aligns purely with u_n?
    W_u = lm_head.weight.detach().float().cpu().numpy()  # [V, D]
    w_rat = W_u[d_tids_1t[3]] - W_u[d_tids_1t[0]]
    w_rat = w_rat / (np.linalg.norm(w_rat) + 1e-12)

    pA, nA = p_all[idx_A], n_all[idx_A]
    mA_up = (nA == 0)
    mA_un = (pA == 0)
    mA_00 = (pA == 0) & (nA == 0)
    mA_30 = (pA == 3) & (nA == 0)
    mA_03 = (pA == 0) & (nA == 3)

    def axis_alignment_stats(HA, HB, task_label):
        mu = HA[(pA == 0) | (nA == 0)].mean(0, keepdims=True)
        XcA = HA - mu
        XcB = HB - mu
        dm_p = XcA[mA_30].mean(0) - XcA[mA_00].mean(0)
        dm_n = XcA[mA_03].mean(0) - XcA[mA_00].mean(0)
        up = dm_p / (np.linalg.norm(dm_p) + 1e-12)
        un = dm_n / (np.linalg.norm(dm_n) + 1e-12)
        dV = (up - un) / (np.linalg.norm(up - un) + 1e-12)
        dS = (up + un) / (np.linalg.norm(up + un) + 1e-12)
        ang = float(np.rad2deg(np.arccos(np.clip(np.dot(up, un), -1.0, 1.0))))
        # Also fit effective linear readout direction on Set B behavioral scores (Wait: NO, fit on Set A behavioral or check unembedding w_rat!)
        # Even cleaner: project normalized HB onto w_rat AND check raw cos(w_rat, up/un/dV/dS)!
        # Plus compute direct projection of m33 - m30 (the ACTUAL negative-addition shift!) onto up and w_rat!
        shift_addN_to_P = XcB[m33].mean(0) - XcB[m30].mean(0)  # what adding n=3 does to a p=3 text
        shift_addP_to_N = XcB[m33].mean(0) - XcB[m03].mean(0)  # what adding p=3 does to an n=3 text
        # Normalize by unit step along up/un
        norm_p = np.linalg.norm(dm_p) + 1e-12
        norm_n = np.linalg.norm(dm_n) + 1e-12
        # Projection of adding-N onto the Positive axis (in units of 1 full P step) vs adding-P onto Negative axis!
        n_inhib_on_up = float(np.dot(shift_addN_to_P, up) / norm_p)
        p_inhib_on_un = float(np.dot(shift_addP_to_N, un) / norm_n)
        return {
            "angle_dm_deg": ang,
            "cos_wrat_up": float(np.dot(w_rat, up)),
            "cos_wrat_un": float(np.dot(w_rat, un)),
            "cos_wrat_dV": float(np.dot(w_rat, dV)),
            "cos_wrat_dS": float(np.dot(w_rat, dS)),
            "shift_addN_proj_on_up": n_inhib_on_up,
            "shift_addP_proj_on_un": p_inhib_on_un,
            "norm_p_over_norm_n": float(norm_p / norm_n),
        }

    part_c_align = {
        "2_unipolar_pos": axis_alignment_stats(HA_pos, HB_pos, "pos"),
        "3_unipolar_neg": axis_alignment_stats(HA_neg, HB_neg, "neg"),
    }
    cp = part_c_align["2_unipolar_pos"]
    cn = part_c_align["3_unipolar_neg"]
    print(
        f"  [Part C Align] PosQuery: ang={cp['angle_dm_deg']:.1f}° cos(w_rat, u_p={cp['cos_wrat_up']:+.2f}, u_n={cp['cos_wrat_un']:+.2f}, dV={cp['cos_wrat_dV']:+.2f}) | "
        f"addN->u_p={cp['shift_addN_proj_on_up']:+.2f} || NegQuery: ang={cn['angle_dm_deg']:.1f}° cos(w_rat, u_p={cn['cos_wrat_up']:+.2f}, u_n={cn['cos_wrat_un']:+.2f}) | addP->u_n={cn['shift_addP_proj_on_un']:+.2f}",
        flush=True,
    )

    # ==================== PART D: Causal Surgical De-Biasing on 2_unipolar_pos (UNSEEN Set B) ====================
    # Fit LEACE_N_only, LEACE_V_bipolar, LEACE_P_only, RAND_1D on Set A HA_pos ONLY -> evaluate on UNSEEN Set B!
    vA = pA - nA
    Pn_pos, mu_pos = fit_leace_projector(HA_pos, nA[:, None], eps=1e-3)
    Pv_pos, _ = fit_leace_projector(HA_pos, vA[:, None], eps=1e-3)
    Pp_pos, _ = fit_leace_projector(HA_pos, pA[:, None], eps=1e-3)
    rng = np.random.default_rng(42)
    D = model.config.hidden_size
    Q1, _ = np.linalg.qr(rng.standard_normal((D, 1)))
    Prand = np.eye(D) - Q1 @ Q1.T

    blk = model.model.layers[focus_layer - 1]
    prompts_B_pos = [TASK_PROMPTS["2_unipolar_pos"](t) for t in txts_B]

    part_d_debias = {}
    for cname, Pmat in [("intact", None), ("LEACE_N_only", Pn_pos), ("LEACE_V_bipolar", Pv_pos), ("LEACE_P_only", Pp_pos), ("RAND_1D_ctrl", Prand)]:
        hd = None
        if Pmat is not None:
            Pt = torch.tensor(Pmat.T, dtype=torch.float32, device=device)
            mt = torch.tensor(mu_pos, dtype=torch.float32, device=device)
            def _hk(_m, _inp, out, P_t=Pt, m_t=mt):
                h = (out[0] if isinstance(out, tuple) else out).clone()
                x = h[:, -1, :].float()
                h[:, -1, :] = ((x - m_t) @ P_t + m_t).to(h.dtype)
                return (h,) + out[1:] if isinstance(out, tuple) else h
            hd = blk.register_forward_hook(_hk)
        try:
            pb = score_candidates_exact(model, tok, prompts_B_pos, d_cands_sp, device, bs=bs) @ d_vals
            fact_acc = eval_factual_acc(model, tok, device)
        finally:
            if hd is not None:
                hd.remove()

        bpp, bpn, _ = ols_slopes_2var(pb[mixB], pB[mixB], nB[mixB])
        xt_pn = float(bpn / (bpp + 1e-8))
        dp_supp = float(np.mean(pb[m30] - pb[m33]))
        row = {
            "r_p_all": float(np.corrcoef(pb, pB)[0, 1]) if np.std(pb) > 1e-6 else 0.0,
            "r_p_mixed": float(np.corrcoef(pb[mixB], pB[mixB])[0, 1]) if np.std(pb[mixB]) > 1e-6 else 0.0,
            "xtalk_p_from_n_mixed": xt_pn,
            "span_p": float(np.mean(pb[pB == 3]) - np.mean(pb[pB == 0])),
            "p_30": float(np.mean(pb[m30])),
            "p_33": float(np.mean(pb[m33])),
            "p_00": float(np.mean(pb[m00])),
            "p_03": float(np.mean(pb[m03])),
            "delta_p_supp_30_minus_33": dp_supp,
            "factual_ctrl_acc": fact_acc,
        }
        part_d_debias[cname] = row
        print(
            f"  [Part D {cname:16s}] r_mix={row['r_p_mixed']:.3f} XTalk_P<-N={xt_pn:+.2f} | "
            f"P(3,0)={row['p_30']:.2f} P(3,3)={row['p_33']:.2f} ΔSupp={dp_supp:+.2f} | "
            f"FP: P(0,0)={row['p_00']:.2f} P(0,3)={row['p_03']:.2f} | Fact={fact_acc:.2f}",
            flush=True,
        )

    del model
    torch.cuda.empty_cache()
    return {
        "model_id": model_id,
        "family": family,
        "variant": variant,
        "n_layers": n_layers,
        "focus_layer": focus_layer,
        "elapsed_sec": time.time() - t0,
        "part_a_setB": part_a_setB,
        "part_a_setC": part_a_setC,
        "part_b_logit_lens": part_b_lens,
        "part_c_alignment": part_c_align,
        "part_d_causal_debias": part_d_debias,
    }


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = json.load(open("data/esm_factorial_dataset.json", encoding="utf-8"))
    os.makedirs("experiments/exp34_negativity_bias", exist_ok=True)
    out = {"elapsed_sec": 0.0, "models": {}}
    for mkey, mid, fam, var, fl in MODELS:
        out["models"][mkey] = run_model(mkey, mid, fam, var, fl, device, ds["grid_rows"])
        out["elapsed_sec"] = time.time() - t0
        with open("experiments/exp34_negativity_bias/exp34_negativity_bias_results.json", "w") as f:
            json.dump(out, f, indent=2)
    print(f"\nExp 34 COMPLETE in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
