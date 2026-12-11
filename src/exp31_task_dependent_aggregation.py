"""
Exp 31 (Round 8 — Testing H3: Task-Dependent Affective Aggregation / Cacioppo's Behavioral Funnel):
Does the Model Maintain Separable (p, n) Representations Pre-Query & Under Unipolar Queries,
Yet Funnel Them Into a Bipolar Axis Under Overall Summary Judgment?

Evaluates the EXACT SAME 240 factorial (p, n) texts (Set A fit -> UNSEEN Set B & UNSEEN Set C eval)
+ 48 Larsen & McGraw (2011) quartets under 7 strictly controlled prompt conditions across 4 models:
  - Qwen2.5-3B-Instruct (L30)
  - Qwen2.5-3B-Base (L30)
  - Qwen2.5-7B-Instruct (L23)
  - SmolLM2-1.7B-Instruct (L22)

7 Controlled Conditions (identical text content, controlled readout position):
  0. pre_query_raw      (raw text end, ZERO prompt — respects causal mask!)
  1. bipolar_overall    (single bipolar net sentiment score -3 to +3)
  2. unipolar_pos       (ONLY positive emotion intensity 0 to 3)
  3. unipolar_neg       (ONLY negative emotion intensity 0 to 3)
  4. primary_emo        (primary single emotion label — Seed Paper task)
  5. mixed_nonleading   (spontaneous 4-way classification: neutral / positive / negative / mixed)
  6. arousal_only       (emotional intensity/arousal 0 to 3 — tests s = p+n vs Arousal on Set C!)

Measures BOTH:
  - Internal Geometry per Task: ∠(u_p, u_n), cross-talk slopes on unseen Set B mixed cells,
    and Variance Funnel Ratio E_V / E_S (Valence energy vs Total-Activation energy) & E_P / E_N!
  - Independent Behavioral Ratings: probability-weighted E[p_beh], E[n_beh], E[v_beh], E[a_beh],
    and spontaneous 4-way accuracy (Neutral / PurePos / PureNeg / Mixed) + Vivid Non-Affective control!
"""
import json, os, time
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from sklearn.linear_model import Ridge
from scipy.stats import spearmanr

from exp30_bipolar_vs_bivariate_geometry import ols_slopes_2var, orthonormal_basis_2d

MODELS = [
    ("qwen3b_inst", "Qwen/Qwen2.5-3B-Instruct", 30),
    ("qwen3b_base", "Qwen/Qwen2.5-3B", 30),
    ("qwen7b_inst", "Qwen/Qwen2.5-7B-Instruct", 23),
    ("smollm2_inst", "HuggingFaceTB/SmolLM2-1.7B-Instruct", 22),
]

TASK_PROMPTS = {
    "0_pre_query_raw": lambda t: t,
    "1_bipolar_overall": lambda t: (
        f'Text: "{t}"\n'
        f'Rate the overall net sentiment of this text on a single bipolar scale from -3 (very negative) to +3 (very positive), '
        f'with 0 meaning neutral or balanced. Output a single integer from -3, -2, -1, 0, +1, +2, +3.\nScore:'
    ),
    "2_unipolar_pos": lambda t: (
        f'Text: "{t}"\n'
        f'Ignoring any negative feelings, rate ONLY the strength of positive emotion present in this text '
        f'on a scale from 0 (none) to 3 (very strong). Output a single digit (0, 1, 2, or 3).\nScore:'
    ),
    "3_unipolar_neg": lambda t: (
        f'Text: "{t}"\n'
        f'Ignoring any positive feelings, rate ONLY the strength of negative emotion present in this text '
        f'on a scale from 0 (none) to 3 (very strong). Output a single digit (0, 1, 2, or 3).\nScore:'
    ),
    "4_primary_emo": lambda t: f'Text: "{t}"\nThe primary emotion expressed in this text is',
    "5_mixed_nonleading": lambda t: (
        f'Text: "{t}"\n'
        f'Classify the emotional state of the speaker into one category: neutral, positive, negative, or mixed.\nCategory:'
    ),
    "6_arousal_only": lambda t: (
        f'Text: "{t}"\n'
        f'Rate the overall emotional arousal or physiological excitement/intensity of this text '
        f'from 0 (completely calm or flat) to 3 (extremely intense). Output a single digit (0, 1, 2, or 3).\nScore:'
    ),
}


def expected_digit_rating(logits_row, tok, vals):
    """Probability-weighted expected numeric rating over candidate integer strings (handles leading space)."""
    logps = []
    # For signed integers like -3, +3, check first token or sequence log-prob?
    # Note: in Qwen/SmolLM2 BPE, "0","1","2","3" are single tokens; "-3" is "-" then "3", so for bipolar we score " -3" via single-token or 2-token?
    # Even cleaner: for 0..3 digits, each digit (" 0" or "0") is a single token; for bipolar -3..+3, we can ALSO evaluate clean 1-to-7 bipolar scale OR score exact 2-token logprobs!
    pass


@torch.no_grad()
def score_candidate_strings(model, tok, prompts, cand_strings, device, bs=24):
    """
    Exact sequence log-probability for arbitrary multi-token candidate strings (e.g. ' -3', ' +3', ' 0', ' mixed')!
    Guarantees 100% tokenization fairness for signed integers (-3..+3) AND category words!
    Returns [N, len(cand_strings)] normalized probabilities over the candidate set.
    """
    cand_ids = [tok.encode(c, add_special_tokens=False) for c in cand_strings]
    max_clen = max(len(c) for c in cand_ids)
    N = len(prompts)
    C = len(cand_strings)
    logp_mat = np.zeros((N, C), dtype=np.float64)

    if max_clen == 1:
        # Fast single-forward path!
        tids = [c[0] for c in cand_ids]
        for i in range(0, N, bs):
            b = tok(prompts[i:i + bs], padding=True, truncation=True, max_length=180, return_tensors="pt").to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg = F.log_softmax(model(**b).logits[:, -1, :].float(), dim=-1)[:, tids].cpu().numpy()
            logp_mat[i:i + len(lg)] = lg
    else:
        # Exact KV-cached multi-token log-prob scoring!
        for i in range(0, N, bs):
            sub_p = prompts[i:i + bs]
            b = tok(sub_p, padding=True, truncation=True, max_length=180, return_tensors="pt").to(device)
            bsz = b["input_ids"].shape[0]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out0 = model(**b, use_cache=True)
            lp0 = F.log_softmax(out0.logits[:, -1, :].float(), dim=-1)
            for ci, cseq in enumerate(cand_ids):
                tot = lp0[:, cseq[0]].clone()
                if len(cseq) > 1:
                    # Append token cseq[0] and score cseq[1]
                    am = torch.cat([b["attention_mask"], torch.ones((bsz, 1), dtype=b["attention_mask"].dtype, device=device)], dim=1)
                    nxt = torch.full((bsz, 1), cseq[0], dtype=torch.long, device=device)
                    # Note: transformers DynamicCache mutates in place if reused! Instead just concatenate tokens (max 2 tokens -> super fast!)
                    full_ids = torch.cat([b["input_ids"], torch.tensor([cseq[:-1]], dtype=torch.long, device=device).expand(bsz, -1)], dim=1)
                    full_am = torch.cat([b["attention_mask"], torch.ones((bsz, len(cseq) - 1), dtype=b["attention_mask"].dtype, device=device)], dim=1)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        out_c = model(input_ids=full_ids, attention_mask=full_am)
                    lp_c = F.log_softmax(out_c.logits[:, -1, :].float(), dim=-1)
                    tot = tot + lp_c[:, cseq[-1]]
                logp_mat[i:i + bsz, ci] = tot.cpu().numpy()

    # Softmax across candidates
    m = logp_mat.max(axis=1, keepdims=True)
    probs = np.exp(logp_mat - m)
    probs = probs / (probs.sum(axis=1, keepdims=True) + 1e-12)
    return probs


def run_model(mkey, model_id, focus_layer, device, grid_rows, quartet_rows):
    t0 = time.time()
    print(f"\n================ EXP 31 [{mkey}]: {model_id} (L{focus_layer}) ================", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16).to(device).eval()

    bs = 20 if "7B" in model_id else 36

    @torch.no_grad()
    def extract_h(prompts):
        hs = []
        for i in range(0, len(prompts), bs):
            b = tok(prompts[i:i + bs], padding=True, truncation=True, max_length=180, return_tensors="pt").to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(**b, output_hidden_states=True)
            hs.append(out.hidden_states[focus_layer][:, -1, :].float().cpu().numpy())
        return np.concatenate(hs, 0)

    splits = np.array([r["split"] for r in grid_rows])
    p_all = np.array([r["p"] for r in grid_rows], dtype=np.float64)
    n_all = np.array([r["n"] for r in grid_rows], dtype=np.float64)
    v_all = p_all - n_all
    s_all = p_all + n_all
    cat4_all = np.array([r["cat4"] for r in grid_rows])

    idx_A_unipos = np.where((splits == "setA_dev") & (n_all == 0))[0]
    idx_A_unineg = np.where((splits == "setA_dev") & (p_all == 0))[0]
    idx_A_unival = np.where((splits == "setA_dev") & ((p_all == 0) | (n_all == 0)))[0]
    idx_B = np.where(splits == "setB_unseen")[0]
    idx_C = np.where(splits == "setC_unseen_family")[0]
    mix_B = idx_B[(p_all[idx_B] > 0) & (n_all[idx_B] > 0)]
    q_conds = np.array([r["cond"] for r in quartet_rows])

    g_txts = [r["text"] for r in grid_rows]
    q_txts = [r["text"] for r in quartet_rows]

    # ==================== PART 1: INTERNAL GEOMETRY ACROSS ALL 7 CONTROLLED TASKS ====================
    task_geom = {}
    for tname, tfn in TASK_PROMPTS.items():
        H = extract_h([tfn(t) for t in g_txts])
        mu = H[idx_A_unival].mean(0, keepdims=True)
        Xc = H - mu

        # Univalent-ONLY Ridge axes & diff-of-means axes INSIDE THIS TASK!
        pr_p = Ridge(alpha=50.0).fit(Xc[idx_A_unipos], p_all[idx_A_unipos])
        pr_n = Ridge(alpha=50.0).fit(Xc[idx_A_unineg], n_all[idx_A_unineg])
        u_p = pr_p.coef_ / (np.linalg.norm(pr_p.coef_) + 1e-12)
        u_n = pr_n.coef_ / (np.linalg.norm(pr_n.coef_) + 1e-12)
        ang_pn = float(np.rad2deg(np.arccos(np.clip(np.dot(u_p, u_n), -1.0, 1.0))))

        m00 = Xc[(splits == "setA_dev") & (p_all == 0) & (n_all == 0)].mean(0)
        m30 = Xc[(splits == "setA_dev") & (p_all == 3) & (n_all == 0)].mean(0)
        m03 = Xc[(splits == "setA_dev") & (p_all == 0) & (n_all == 3)].mean(0)
        dm_p = (m30 - m00) / (np.linalg.norm(m30 - m00) + 1e-12)
        dm_n = (m03 - m00) / (np.linalg.norm(m03 - m00) + 1e-12)
        ang_dm = float(np.rad2deg(np.arccos(np.clip(np.dot(dm_p, dm_n), -1.0, 1.0))))

        # Variance Funnel Ratios on UNSEEN Set B!
        # Orthogonal Valence vs Total-Activation axes constructed directly from univalent (dm_p, dm_n):
        #   d_V = normalize(dm_p - dm_n)  [pure bipolar axis]
        #   d_S = normalize(dm_p + dm_n)  [pure coactivation / total-affect axis, EXACTLY orthogonal to d_V since ||dm_p||=||dm_n||=1!]
        d_V = (dm_p - dm_n) / (np.linalg.norm(dm_p - dm_n) + 1e-12)
        d_S = (dm_p + dm_n) / (np.linalg.norm(dm_p + dm_n) + 1e-12)
        proj_V = Xc[idx_B] @ d_V
        proj_S = Xc[idx_B] @ d_S
        var_V = float(np.var(proj_V))
        var_S = float(np.var(proj_S))
        funnel_ratio_V_over_S = float(var_V / (var_S + 1e-8))
        # Also compare raw norm ratio ||m30 - m00|| / ||m03 - m00|| (asymmetric P vs N amplification under unipolar queries!)
        norm_p = float(np.linalg.norm(m30 - m00))
        norm_n = float(np.linalg.norm(m03 - m00))
        pn_energy_ratio = float((norm_p ** 2) / (norm_n ** 2 + 1e-8))

        # Zero-shot univalent-to-mixed predictions on UNSEEN Set B!
        hp_B = pr_p.predict(Xc[mix_B])
        hn_B = pr_n.predict(Xc[mix_B])
        bpp, bpn, _ = ols_slopes_2var(hp_B, p_all[mix_B], n_all[mix_B])
        bnp, bnn, _ = ols_slopes_2var(hn_B, p_all[mix_B], n_all[mix_B])
        xt_p = float(bpn / (bpp + 1e-8))
        xt_n = float(bnp / (bnn + 1e-8))

        # Iso-valence diagonal (0,0)->(3,3) monotonic tracking inside this task
        diag_B = idx_B[p_all[idx_B] == n_all[idx_B]]
        rho_p_d = float(spearmanr(p_all[diag_B], pr_p.predict(Xc[diag_B])).statistic)
        rho_n_d = float(spearmanr(n_all[diag_B], pr_n.predict(Xc[diag_B])).statistic)
        # Also check R^2 of V-projection vs S-projection on Set B!
        r_V = float(np.corrcoef(proj_V, v_all[idx_B])[0, 1])
        r_S = float(np.corrcoef(proj_S, s_all[idx_B])[0, 1])

        task_geom[tname] = {
            "angle_pn_ridge_deg": ang_pn,
            "angle_pn_diffmean_deg": ang_dm,
            "funnel_var_V_over_S": funnel_ratio_V_over_S,
            "pn_energy_ratio": pn_energy_ratio,
            "r_proj_V_with_v": r_V,
            "r_proj_S_with_s": r_S,
            "mixed_r_p": float(np.corrcoef(hp_B, p_all[mix_B])[0, 1]),
            "mixed_r_n": float(np.corrcoef(hn_B, n_all[mix_B])[0, 1]),
            "xtalk_p_from_n": xt_p,
            "xtalk_n_from_p": xt_n,
            "diag_rho_p": rho_p_d,
            "diag_rho_n": rho_n_d,
        }
        print(
            f"  [Geom {tname:18s}] ∠(u_p,u_n): Ridge={ang_pn:5.1f}° (DM={ang_dm:5.1f}°) | "
            f"Funnel Var(V/S)={funnel_ratio_V_over_S:5.2f} P/N_E={pn_energy_ratio:4.2f} | "
            f"r(V)={r_V:+.2f} r(S)={r_S:+.2f} | MixXTalk(p<-n={xt_p:+.2f}, n<-p={xt_n:+.2f}) | Diagρ({rho_p_d:.2f},{rho_n_d:.2f})",
            flush=True,
        )

    # ==================== PART 2: INDEPENDENT BEHAVIORAL RATINGS ON UNSEEN SET B, SET C, & QUARTETS ====================
    print(f"  --- Running Part 2: Independent Behavioral Ratings (Unipolar P, Unipolar N, Bipolar V, 4-Way Mixed, Arousal) ---", flush=True)
    # 2A. Unipolar Positive (0,1,2,3) & Unipolar Negative (0,1,2,3) & Arousal (0,1,2,3)
    d_cands = [" 0", " 1", " 2", " 3"]
    d_vals = np.array([0.0, 1.0, 2.0, 3.0])
    p_pos_grid = score_candidate_strings(model, tok, [TASK_PROMPTS["2_unipolar_pos"](t) for t in g_txts], d_cands, device, bs=bs) @ d_vals
    p_neg_grid = score_candidate_strings(model, tok, [TASK_PROMPTS["3_unipolar_neg"](t) for t in g_txts], d_cands, device, bs=bs) @ d_vals
    p_aro_grid = score_candidate_strings(model, tok, [TASK_PROMPTS["6_arousal_only"](t) for t in g_txts], d_cands, device, bs=bs) @ d_vals

    p_pos_q = score_candidate_strings(model, tok, [TASK_PROMPTS["2_unipolar_pos"](t) for t in q_txts], d_cands, device, bs=bs) @ d_vals
    p_neg_q = score_candidate_strings(model, tok, [TASK_PROMPTS["3_unipolar_neg"](t) for t in q_txts], d_cands, device, bs=bs) @ d_vals

    # 2B. Bipolar Overall (-3..+3)
    bip_cands = [" -3", " -2", " -1", " 0", " +1", " +2", " +3"]
    bip_vals = np.array([-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0])
    p_bip_grid = score_candidate_strings(model, tok, [TASK_PROMPTS["1_bipolar_overall"](t) for t in g_txts], bip_cands, device, bs=bs) @ bip_vals
    p_bip_q = score_candidate_strings(model, tok, [TASK_PROMPTS["1_bipolar_overall"](t) for t in q_txts], bip_cands, device, bs=bs) @ bip_vals

    # 2C. Spontaneous Non-Leading 4-Way Classification (neutral, positive, negative, mixed)
    cat_cands = [" neutral", " positive", " negative", " mixed"]
    cat_keys = ["neutral", "pure_pos", "pure_neg", "mixed"]
    p_cat_grid = score_candidate_strings(model, tok, [TASK_PROMPTS["5_mixed_nonleading"](t) for t in g_txts], cat_cands, device, bs=bs)
    p_cat_q = score_candidate_strings(model, tok, [TASK_PROMPTS["5_mixed_nonleading"](t) for t in q_txts], cat_cands, device, bs=bs)

    def summarize_behavioral(idxs, tag):
        pb, nb, vb, ab = p_pos_grid[idxs], p_neg_grid[idxs], p_bip_grid[idxs], p_aro_grid[idxs]
        pt, nt, vt, st = p_all[idxs], n_all[idxs], v_all[idxs], s_all[idxs]
        mm = (pt > 0) & (nt > 0)
        bpp, bpn, _ = ols_slopes_2var(pb[mm], pt[mm], nt[mm])
        bnp, bnn, _ = ols_slopes_2var(nb[mm], pt[mm], nt[mm])
        # Bipolar funnel check: regress behavioral v on p and n!
        bvp, bvn, r2v = ols_slopes_2var(vb, pt, nt)
        # Diagonal (0,0) -> (3,3) behavioral values!
        diag_beh = {}
        for k in range(4):
            km = (pt == k) & (nt == k)
            diag_beh[f"{k}_{k}"] = {
                "p_beh": float(np.mean(pb[km])),
                "n_beh": float(np.mean(nb[km])),
                "v_beh": float(np.mean(vb[km])),
                "a_beh": float(np.mean(ab[km])),
                "p_mixed_cat": float(np.mean(p_cat_grid[idxs][km, 3])),
                "p_neutral_cat": float(np.mean(p_cat_grid[idxs][km, 0])),
            }
        # Spontaneous 4-way accuracy by true category
        pred_cat = np.array([cat_keys[j] for j in np.argmax(p_cat_grid[idxs], axis=1)])
        true_cat = cat4_all[idxs]
        acc_by_cat = {c: float(np.mean(pred_cat[true_cat == c] == c)) for c in cat_keys}
        return {
            "r_p_beh_all": float(np.corrcoef(pb, pt)[0, 1]),
            "r_n_beh_all": float(np.corrcoef(nb, nt)[0, 1]),
            "r_p_beh_mixed": float(np.corrcoef(pb[mm], pt[mm])[0, 1]),
            "r_n_beh_mixed": float(np.corrcoef(nb[mm], nt[mm])[0, 1]),
            "xtalk_beh_p_from_n": float(bpn / (bpp + 1e-8)),
            "xtalk_beh_n_from_p": float(bnp / (bnn + 1e-8)),
            "r_v_beh_with_v": float(np.corrcoef(vb, vt)[0, 1]),
            "bipolar_slopes_p_n": [bvp, bvn, r2v],
            "r_arousal_with_s": float(np.corrcoef(ab, st)[0, 1]),
            "r_arousal_with_p_n": [float(np.corrcoef(ab, pt)[0, 1]), float(np.corrcoef(ab, nt)[0, 1])],
            "diag_00_to_33": diag_beh,
            "spontaneous_4way_overall": float(np.mean(pred_cat == true_cat)),
            "spontaneous_4way_by_cat": acc_by_cat,
        }

    beh_B = summarize_behavioral(idx_B, "SetB")
    beh_C = summarize_behavioral(idx_C, "SetC")

    beh_Q = {}
    for c in ["simultaneous", "vacillation", "two_entity", "vivid_neutral"]:
        cm = q_conds == c
        beh_Q[c] = {
            "p_beh": float(np.mean(p_pos_q[cm])),
            "n_beh": float(np.mean(p_neg_q[cm])),
            "v_beh": float(np.mean(p_bip_q[cm])),
            "p_mixed_cat": float(np.mean(p_cat_q[cm, 3])),
            "p_neutral_cat": float(np.mean(p_cat_q[cm, 0])),
        }

    print(
        f"  [Beh SetB] r(P_beh={beh_B['r_p_beh_mixed']:.2f}, N_beh={beh_B['r_n_beh_mixed']:.2f}) XTalk({beh_B['xtalk_beh_p_from_n']:+.2f},{beh_B['xtalk_beh_n_from_p']:+.2f}) | "
        f"Bip r(V)={beh_B['r_v_beh_with_v']:.2f} | (0,0)->(3,3) P:{beh_B['diag_00_to_33']['0_0']['p_beh']:.2f}->{beh_B['diag_00_to_33']['3_3']['p_beh']:.2f}, "
        f"N:{beh_B['diag_00_to_33']['0_0']['n_beh']:.2f}->{beh_B['diag_00_to_33']['3_3']['n_beh']:.2f}, V:{beh_B['diag_00_to_33']['0_0']['v_beh']:+.2f}->{beh_B['diag_00_to_33']['3_3']['v_beh']:+.2f} | "
        f"4Way={beh_B['spontaneous_4way_overall']:.2f} (Mix={beh_B['spontaneous_4way_by_cat']['mixed']:.2f}, Neu={beh_B['spontaneous_4way_by_cat']['neutral']:.2f})",
        flush=True,
    )
    print(
        f"  [Beh SetC (Calm/Relief vs Fear/Disgust)] Arousal r(s)={beh_C['r_arousal_with_s']:.2f} r(p,n)=({beh_C['r_arousal_with_p_n'][0]:+.2f},{beh_C['r_arousal_with_p_n'][1]:+.2f}) | "
        f"r(P_beh={beh_C['r_p_beh_mixed']:.2f}, N_beh={beh_C['r_n_beh_mixed']:.2f}) | 4Way Mix={beh_C['spontaneous_4way_by_cat']['mixed']:.2f}",
        flush=True,
    )
    print(
        f"  [Beh Quartet] Sim(P={beh_Q['simultaneous']['p_beh']:.2f},N={beh_Q['simultaneous']['n_beh']:.2f},Pmix={beh_Q['simultaneous']['p_mixed_cat']:.2f}) | "
        f"Vac(P={beh_Q['vacillation']['p_beh']:.2f},N={beh_Q['vacillation']['n_beh']:.2f},Pmix={beh_Q['vacillation']['p_mixed_cat']:.2f}) | "
        f"VividNeu(P={beh_Q['vivid_neutral']['p_beh']:.2f},N={beh_Q['vivid_neutral']['n_beh']:.2f},Pneu={beh_Q['vivid_neutral']['p_neutral_cat']:.2f})",
        flush=True,
    )

    del model
    torch.cuda.empty_cache()
    return {
        "model_id": model_id, "focus_layer": focus_layer, "elapsed_sec": time.time() - t0,
        "part1_task_geometry": task_geom,
        "part2_behavioral_setB": beh_B,
        "part2_behavioral_setC": beh_C,
        "part2_behavioral_quartet": beh_Q,
    }


def main():
    t0 = time.time()
    out_dir = "/mnt/sda/ubuntu/lkx/papers/paper_con5/experiments/exp31_task_aggregation"
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = json.load(open("/mnt/sda/ubuntu/lkx/papers/paper_con5/data/esm_factorial_dataset.json"))

    out = {"elapsed_sec": 0.0, "models": {}}
    for mkey, mid, fl in MODELS:
        out["models"][mkey] = run_model(mkey, mid, fl, device, ds["grid_rows"], ds["quartet_rows"])
        with open(os.path.join(out_dir, "exp31_task_aggregation_results.json"), "w") as f:
            json.dump(out, f, indent=2)

    out["elapsed_sec"] = time.time() - t0
    with open(os.path.join(out_dir, "exp31_task_aggregation_results.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved Exp 31 results in {out['elapsed_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
