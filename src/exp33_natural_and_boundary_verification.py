"""
Exp 33 (Round 8 — Section 5A & 5H Independent Natural Verification & Cross-Concept Boundary):
Zero-Shot Transfer of Univalent-Fit Bivariate Axes & Independent Behavioral Ratings to
Real-World Per-Rater GoEmotions (Stratified by Human Rater Consensus!) + Cross-Concept Boundary!

Strictly separates real-world Reddit texts (from raw 211,225 GoEmotions rater rows) into:
  1. Unanimous Neutral (n=180, 100% rater consensus, p=0, n=0)
  2. Unanimous Pure Positive (n=150, 100% rater consensus positive-only)
  3. Unanimous Pure Negative (n=150, 100% rater consensus negative-only)
  4. High-Consensus Within-Rater Opposite Coexistence (>=2 human raters EACH select BOTH pos & neg! n=17)
  5. Single-Rater Within-Rater Opposite Coexistence (1 human rater selects BOTH pos & neg, n=142)
  6. Pure Inter-Rater Opposite Disagreement (ZERO human rater selects both! Aggregation artifact, n=20)
  7. Emotion-vs-Neutral Uncertainty (n=150)

Tests on Qwen2.5-3B-Instruct (L30) and Qwen2.5-7B-Instruct (L23):
  - Part 1: Zero-Shot transfer of UNIVALENT-ONLY (u_p, u_n) axes (fit ONLY on Unanimous Neutral + Pure Pos + Pure Neg,
            NEVER seeing a single mixed Reddit text!) to natural opposite coexistence vs disagreement vs neutral!
            Reports exact angle ∠(u_p, u_n) on NATURAL Reddit text + Mann-Whitney/Bootstrap 95% CIs!
  - Part 2: Independent Behavioral Ratings (Unipolar P 0-3, Unipolar N 0-3, Bipolar V -3..+3,
            Spontaneous 4-Way Mixed/Neutral/Pos/Neg) on real-world Reddit texts across all 7 strata!
  - Part 3: Cross-Concept Univalent Angle Check — compare ∠(u_p, u_n) on Natural Emotions vs.
            Schwartz Moral Values (Freedom vs Security) vs. Physical Compass (North vs South)!
"""
import json, os, time
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.model_selection import cross_val_score
from scipy.stats import mannwhitneyu

from metrics import ECM12_POLARITY, l2_normalize
from exp30_bipolar_vs_bivariate_geometry import paired_bootstrap_ci
from exp31_task_dependent_aggregation import TASK_PROMPTS, score_candidate_strings
from exp28_moral_dilemma_vs_physical_circle import build_domain_values, build_domain_compass

MODELS = [
    ("qwen3b_inst", "Qwen/Qwen2.5-3B-Instruct", 30),
    ("qwen7b_inst", "Qwen/Qwen2.5-7B-Instruct", 23),
]


def run_model_natural(mkey, model_id, focus_layer, device, curated, dom_val, dom_comp):
    t0 = time.time()
    print(f"\n================ EXP 33 [{mkey}]: {model_id} (L{focus_layer}) — NATURAL GOEMOTIONS & BOUNDARY ================", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16).to(device).eval()
    bs = 20 if "7B" in model_id else 36

    @torch.no_grad()
    def extract_raw(txts):
        hs = []
        for i in range(0, len(txts), bs):
            b = tok(txts[i:i + bs], padding=True, truncation=True, max_length=160, return_tensors="pt").to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(**b, output_hidden_states=True)
            hs.append(out.hidden_states[focus_layer][:, -1, :].float().cpu().numpy())
        return np.concatenate(hs, 0)

    # Stratify real-world per-rater GoEmotions cleanly!
    neu_txts = [r["text"] for r in curated["unanimous_neutral"][:180]]
    pos_txts = [r["text"] for r in curated["unanimous_single_ecm"] if ECM12_POLARITY[r["label"]] == "pos"][:150]
    neg_txts = [r["text"] for r in curated["unanimous_single_ecm"] if ECM12_POLARITY[r["label"]] == "neg"][:150]

    coex_opp_2p = [r for r in curated["within_rater_coexist_2plus"] if r["group"] == "opposite_150_180"]
    set_2p_texts = set(r["text"] for r in coex_opp_2p)
    coex_opp_1r = [r for r in curated["within_rater_coexist"] if r["group"] == "opposite_150_180" and r["text"] not in set_2p_texts]
    dis_opp = [r for r in curated["inter_rater_disagree_relaxed"] if r["group"] == "opposite_150_180"]
    unc_txts = [r["text"] for r in curated["emo_vs_neutral_uncertain"][:120]]

    print(f"  Natural Strata Sizes: Neu={len(neu_txts)}, PurePos={len(pos_txts)}, PureNeg={len(neg_txts)}, "
          f"CoexOpp_2+Raters={len(coex_opp_2p)}, CoexOpp_1Rater={len(coex_opp_1r)}, InterRaterDisOpp={len(dis_opp)}, Uncert={len(unc_txts)}", flush=True)

    # Split Unanimous Neutral / PurePos / PureNeg into 60% fit (univalent axes ONLY!) & 40% held-out eval!
    n_fit_neu, n_fit_p, n_fit_n = 108, 90, 90
    H_neu = extract_raw(neu_txts)
    H_pos = extract_raw(pos_txts)
    H_neg = extract_raw(neg_txts)
    H_2p = extract_raw([r["text"] for r in coex_opp_2p])
    H_1r = extract_raw([r["text"] for r in coex_opp_1r])
    H_dis = extract_raw([r["text"] for r in dis_opp])
    H_unc = extract_raw(unc_txts)

    # Fit UNIVALENT-ONLY (u_p, u_n) axes on NATURAL Reddit univalent training split!
    X_fit_p = np.concatenate([H_neu[:n_fit_neu], H_pos[:n_fit_p]], 0)
    y_fit_p = np.array([0.0] * n_fit_neu + [1.0] * n_fit_p)
    X_fit_n = np.concatenate([H_neu[:n_fit_neu], H_neg[:n_fit_n]], 0)
    y_fit_n = np.array([0.0] * n_fit_neu + [1.0] * n_fit_n)

    mu = H_neu[:n_fit_neu].mean(0, keepdims=True)
    pr_p = Ridge(alpha=100.0).fit(X_fit_p - mu, y_fit_p)
    pr_n = Ridge(alpha=100.0).fit(X_fit_n - mu, y_fit_n)
    u_p = pr_p.coef_ / (np.linalg.norm(pr_p.coef_) + 1e-12)
    u_n = pr_n.coef_ / (np.linalg.norm(pr_n.coef_) + 1e-12)
    ang_nat_ridge = float(np.rad2deg(np.arccos(np.clip(np.dot(u_p, u_n), -1.0, 1.0))))

    dm_p = (H_pos[:n_fit_p].mean(0) - H_neu[:n_fit_neu].mean(0))
    dm_n = (H_neg[:n_fit_n].mean(0) - H_neu[:n_fit_neu].mean(0))
    dm_p /= (np.linalg.norm(dm_p) + 1e-12)
    dm_n /= (np.linalg.norm(dm_n) + 1e-12)
    ang_nat_dm = float(np.rad2deg(np.arccos(np.clip(np.dot(dm_p, dm_n), -1.0, 1.0))))

    # Evaluate ZERO-SHOT on held-out Natural Neutral, PurePos, PureNeg, 2+Rater Coex, 1-Rater Coex, Disagree, Uncert!
    strata = {
        "1_HeldOut_Neutral": (neu_txts[n_fit_neu:], H_neu[n_fit_neu:]),
        "2_HeldOut_PurePos": (pos_txts[n_fit_p:], H_pos[n_fit_p:]),
        "3_HeldOut_PureNeg": (neg_txts[n_fit_n:], H_neg[n_fit_n:]),
        "4_CoexOpp_2PlusRaters": ([r["text"] for r in coex_opp_2p], H_2p),
        "5_CoexOpp_1Rater": ([r["text"] for r in coex_opp_1r], H_1r),
        "6_InterRater_DisOpp": ([r["text"] for r in dis_opp], H_dis),
        "7_EmoVsNeu_Uncert": (unc_txts, H_unc),
    }

    part1_geom = {"natural_angle_pn_ridge_deg": ang_nat_ridge, "natural_angle_pn_diffmean_deg": ang_nat_dm, "strata": {}}
    d_cands = [" 0", " 1", " 2", " 3"]
    d_vals = np.array([0.0, 1.0, 2.0, 3.0])
    bip_cands = [" -3", " -2", " -1", " 0", " +1", " +2", " +3"]
    bip_vals = np.array([-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0])
    cat_cands = [" neutral", " positive", " negative", " mixed"]

    part2_beh = {}
    raw_scores_store = {}
    for sname, (txts, Hs) in strata.items():
        hp = pr_p.predict(Hs - mu)
        hn = pr_n.predict(Hs - mu)
        min_pn = np.minimum(hp, hn)  # Coactivation index: high ONLY when BOTH p and n are simultaneously elevated!
        raw_scores_store[sname] = {"hp": hp, "hn": hn, "min_pn": min_pn}

        # Behavioral ratings on REAL natural Reddit texts!
        pb = score_candidate_strings(model, tok, [TASK_PROMPTS["2_unipolar_pos"](t) for t in txts], d_cands, device, bs=bs) @ d_vals
        nb = score_candidate_strings(model, tok, [TASK_PROMPTS["3_unipolar_neg"](t) for t in txts], d_cands, device, bs=bs) @ d_vals
        vb = score_candidate_strings(model, tok, [TASK_PROMPTS["1_bipolar_overall"](t) for t in txts], bip_cands, device, bs=bs) @ bip_vals
        pc = score_candidate_strings(model, tok, [TASK_PROMPTS["5_mixed_nonleading"](t) for t in txts], cat_cands, device, bs=bs)
        min_beh = np.minimum(pb, nb)
        raw_scores_store[sname].update({"pb": pb, "nb": nb, "vb": vb, "min_beh": min_beh, "pmix": pc[:, 3]})

        part1_geom["strata"][sname] = {
            "n": len(txts),
            "hat_p_mean": float(np.mean(hp)), "hat_p_ci95": paired_bootstrap_ci(hp, stat_fn=np.mean),
            "hat_n_mean": float(np.mean(hn)), "hat_n_ci95": paired_bootstrap_ci(hn, stat_fn=np.mean),
            "min_pn_mean": float(np.mean(min_pn)),
        }
        part2_beh[sname] = {
            "n": len(txts),
            "p_beh_mean": float(np.mean(pb)), "p_beh_ci95": paired_bootstrap_ci(pb, stat_fn=np.mean),
            "n_beh_mean": float(np.mean(nb)), "n_beh_ci95": paired_bootstrap_ci(nb, stat_fn=np.mean),
            "min_beh_mean": float(np.mean(min_beh)),
            "v_beh_mean": float(np.mean(vb)),
            "p_mixed_cat_mean": float(np.mean(pc[:, 3])),
            "p_neutral_cat_mean": float(np.mean(pc[:, 0])),
        }
        print(
            f"  [{sname:22s} n={len(txts):3d}] Geom(p={np.mean(hp):.2f}, n={np.mean(hn):.2f}, min={np.mean(min_pn):.2f}) | "
            f"Beh(P={np.mean(pb):.2f}, N={np.mean(nb):.2f}, min={np.mean(min_beh):.2f}, V={np.mean(vb):+.2f}, Pmix={np.mean(pc[:,3]):.2f})",
            flush=True,
        )

    # Rigorous non-parametric Mann-Whitney U tests on natural coactivation index (min(p,n) & P(mixed)):
    stats_tests = {}
    for cmp_name, g1, g2, field in [
        ("Geom_minPN: 2+RaterCoex > Neutral", "4_CoexOpp_2PlusRaters", "1_HeldOut_Neutral", "min_pn"),
        ("Geom_minPN: 1RaterCoex > Neutral", "5_CoexOpp_1Rater", "1_HeldOut_Neutral", "min_pn"),
        ("Geom_minPN: 2+RaterCoex > Disagree", "4_CoexOpp_2PlusRaters", "6_InterRater_DisOpp", "min_pn"),
        ("Beh_minPN: 2+RaterCoex > Neutral", "4_CoexOpp_2PlusRaters", "1_HeldOut_Neutral", "min_beh"),
        ("Beh_minPN: 1RaterCoex > Neutral", "5_CoexOpp_1Rater", "1_HeldOut_Neutral", "min_beh"),
        ("Beh_Pmix: 2+RaterCoex > Neutral", "4_CoexOpp_2PlusRaters", "1_HeldOut_Neutral", "pmix"),
        ("Beh_Pmix: 2+RaterCoex > Disagree", "4_CoexOpp_2PlusRaters", "6_InterRater_DisOpp", "pmix"),
        ("Beh_Pmix: 2+RaterCoex > PurePos", "4_CoexOpp_2PlusRaters", "2_HeldOut_PurePos", "pmix"),
    ]:
        a, b = raw_scores_store[g1][field], raw_scores_store[g2][field]
        u_stat, p_val = mannwhitneyu(a, b, alternative="greater")
        stats_tests[cmp_name] = {"diff": float(np.mean(a) - np.mean(b)), "p_val": float(p_val)}
    print(f"  [Natural Angles] Ridge={ang_nat_ridge:.1f}°, DiffMean={ang_nat_dm:.1f}°", flush=True)
    for k, v in stats_tests.items():
        print(f"    [MWU] {k:38s}: diff={v['diff']:+.3f}, p={v['p_val']:.2e}", flush=True)

    # ==================== PART 3: CROSS-CONCEPT UNIVALENT ANGLE BOUNDARY (Values vs Compass, RAW text end!) ====================
    part3_boundary = {}
    for dom, pair_list in [
        (dom_val, [("freedom", "security"), ("adventure", "tradition"), ("pleasure", "kindness"), ("success", "equality")]),
        (dom_comp, [("north", "south"), ("east", "west"), ("northeast", "southwest"), ("southeast", "northwest")]),
    ]:
        Hs_d = extract_raw(dom["singles"])
        Hn_d = extract_raw(dom["neutrals"])
        yd = np.array(dom["y_sgl"])
        mu_d = Hn_d.mean(0)
        angs_dm, angs_rg = [], []
        for a_lbl, b_lbl in pair_list:
            Ha = Hs_d[yd == a_lbl]
            Hb = Hs_d[yd == b_lbl]
            da = Ha.mean(0) - mu_d
            db = Hb.mean(0) - mu_d
            da /= (np.linalg.norm(da) + 1e-12)
            db /= (np.linalg.norm(db) + 1e-12)
            angs_dm.append(float(np.rad2deg(np.arccos(np.clip(np.dot(da, db), -1.0, 1.0)))))
            ra = Ridge(alpha=50.0).fit(np.concatenate([Hn_d, Ha], 0) - mu_d, np.array([0.0] * len(Hn_d) + [1.0] * len(Ha))).coef_
            rb = Ridge(alpha=50.0).fit(np.concatenate([Hn_d, Hb], 0) - mu_d, np.array([0.0] * len(Hn_d) + [1.0] * len(Hb))).coef_
            ra /= (np.linalg.norm(ra) + 1e-12)
            rb /= (np.linalg.norm(rb) + 1e-12)
            angs_rg.append(float(np.rad2deg(np.arccos(np.clip(np.dot(ra, rb), -1.0, 1.0)))))
        part3_boundary[dom["name"]] = {
            "mean_univalent_angle_dm_deg": float(np.mean(angs_dm)),
            "mean_univalent_angle_ridge_deg": float(np.mean(angs_rg)),
            "per_pair_dm": {f"{a}_{b}": round(ang, 1) for (a, b), ang in zip(pair_list, angs_dm)},
        }
        print(f"  [Boundary {dom['name']:18s}] Univalent Opp-Pair Angle: DM={np.mean(angs_dm):.1f}°, Ridge={np.mean(angs_rg):.1f}°", flush=True)

    del model
    torch.cuda.empty_cache()
    return {
        "model_id": model_id, "focus_layer": focus_layer, "elapsed_sec": time.time() - t0,
        "part1_natural_geometry": part1_geom,
        "part2_natural_behavioral": part2_beh,
        "mann_whitney_tests": stats_tests,
        "part3_cross_concept_angles": part3_boundary,
    }


def main():
    t0 = time.time()
    out_dir = "/mnt/sda/ubuntu/lkx/papers/paper_con5/experiments/exp33_natural_boundary"
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    curated = json.load(open("/mnt/sda/ubuntu/lkx/papers/paper_con5/data/goemotions_raw/per_rater_curated.json"))
    dom_val = build_domain_values()
    dom_comp = build_domain_compass()

    out = {"elapsed_sec": 0.0, "models": {}}
    for mkey, mid, fl in MODELS:
        out["models"][mkey] = run_model_natural(mkey, mid, fl, device, curated, dom_val, dom_comp)
        with open(os.path.join(out_dir, "exp33_natural_boundary_results.json"), "w") as f:
            json.dump(out, f, indent=2)

    out["elapsed_sec"] = time.time() - t0
    with open(os.path.join(out_dir, "exp33_natural_boundary_results.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved Exp 33 results in {out['elapsed_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
