"""
Generate Round 8 publication-quality figures (Fig 24 - Fig 27):
  - Fig 24 (Exp 30): Acute Evaluative Cone Across 5 Models (1.4B SSM -> 7B) — Univalent ∠(u_p, u_n),
                     Iso-Valence (0,0)->(3,3) Trajectory, Zero-Param Composition & Vivid Neutral Audit
  - Fig 25 (Exp 31): Task-Driven Orthogonalization (85°-89° Unipolar) vs. Bipolar Funnel (Var(V/S) 16x),
                     Behavioral Negativity Bias (XTalk P<-N vs N<-P), and Total Activation s != Arousal (Set C)
  - Fig 26 (Exp 32): Exact Causal 4-Way Functional Dissociation (LEACE_P, LEACE_N, LEACE_V vs LEACE_S
                     Double Dissociation!), Selective P/N Patching & Cross-Cell 1D P-Restoration
  - Fig 27 (Exp 33): Zero-Shot Real-World Per-Rater GoEmotions Stratified by Human Consensus
                     (2+ Rater Coexistence vs 1-Rater vs Pure Disagreement vs Neutral) & Cross-Concept Angles
"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R8_ROOT = r"e:\0_antigravity_projects\paper_con5\results\round8"
FIG_LOCAL = r"e:\0_antigravity_projects\paper_con5\results\figures"
FIG_ART = r"C:\Users\tobyal\.gemini\antigravity\brain\bc98c0a7-5076-4271-94aa-3662478258a8"
os.makedirs(FIG_LOCAL, exist_ok=True)
os.makedirs(FIG_ART, exist_ok=True)

plt.rcParams.update({
    "font.size": 9.0,
    "axes.titlesize": 9.6,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 160,
})


def save_both(fig, fname):
    for d in [FIG_LOCAL, FIG_ART]:
        fig.savefig(os.path.join(d, fname), dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {fname} -> local & artifact dir")


def make_fig24():
    d30 = json.load(open(os.path.join(R8_ROOT, "exp30_bipolar_vs_bivariate_results.json")))["models"]
    m_ord = [
        ("mamba14_ssm", "Mamba-1.4B\n(SSM)"),
        ("smollm2_inst", "SmolLM2\n1.7B"),
        ("qwen3b_base", "Qwen2.5\n3B-Base"),
        ("qwen3b_inst", "Qwen2.5\n3B-Inst"),
        ("qwen7b_inst", "Qwen2.5\n7B-Inst"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(17.6, 5.1))

    # Panel A: Pre-Query Acute Evaluative Cone ∠(u_p, u_n) across all 5 models (Neither 180° Bipolar nor 90° Orthogonal!)
    ax = axes[0]
    x = np.arange(len(m_ord))
    w = 0.34
    ang_r = [d30[k]["by_layer"][str(d30[k]["main_layer"])]["angle_pn_ridge_deg"] for k, _ in m_ord]
    ang_d = [d30[k]["by_layer"][str(d30[k]["main_layer"])]["angle_pn_diffmean_deg"] for k, _ in m_ord]
    ax.bar(x - w / 2, ang_r, w, label="Univalent Ridge ∠(u_p, u_n)", color="#4C78A8", edgecolor="white")
    ax.bar(x + w / 2, ang_d, w, label="Diff-of-Means ∠(u_p, u_n)", color="#F58518", edgecolor="white")
    for xi, (vr, vd) in enumerate(zip(ang_r, ang_d)):
        ax.text(xi - w / 2, vr + 2.0, f"{vr:.1f}°", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
        ax.text(xi + w / 2, vd + 2.0, f"{vd:.1f}°", ha="center", va="bottom", fontsize=7.0)
    ax.axhline(90, color="#2CA02C", ls="--", lw=1.2, label="H2 Orthogonal Bivariate (90°)")
    ax.axhline(180, color="#E45756", ls=":", lw=1.3, label="H1 Pure Bipolar (180°)")
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in m_ord], fontsize=7.8)
    ax.set_ylim(0, 195)
    ax.set_ylabel("Univalent-Only Axis Angle ∠(u_p, u_n) (deg)")
    ax.set_title("A. Pre-Query Raw Affect Forms an Acute Evaluative Cone:\n54°–67° Across All 5 Models (Falsifies Both 180° H1 & 90° H2!)")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", loc="upper left", fontsize=6.9)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Iso-Valence Diagonal (0,0) -> (3,3) Zero-Shot Univalent Predictions + Vivid Neutral Control (Qwen2.5-7B)
    ax = axes[1]
    q7 = d30["qwen7b_inst"]["by_layer"][str(d30["qwen7b_inst"]["main_layer"])]
    diag = q7["zero_shot_setB"]["iso_valence_diag_means"]
    qrt = q7["larsen_mcgraw_quartet"]
    steps = ["(0,0)\nNeutral", "(1,1)\nMild Mix", "(2,2)\nMod Mix", "(3,3)\nStrong Mix", "Vivid\nNon-Affect"]
    xs = np.arange(len(steps))
    hp_vals = [diag["0_0"]["hat_p"], diag["1_1"]["hat_p"], diag["2_2"]["hat_p"], diag["3_3"]["hat_p"], qrt["vivid_neutral"]["hat_p_mean"]]
    hn_vals = [diag["0_0"]["hat_n"], diag["1_1"]["hat_n"], diag["2_2"]["hat_n"], diag["3_3"]["hat_n"], qrt["vivid_neutral"]["hat_n_mean"]]
    hv_vals = [diag["0_0"]["hat_v"], diag["1_1"]["hat_v"], diag["2_2"]["hat_v"], diag["3_3"]["hat_v"], qrt["vivid_neutral"]["hat_v_mean"]]
    ax.plot(xs[:4], hp_vals[:4], "o-", color="#2CA02C", lw=2.1, markersize=6, label="Zero-Shot Univalent P-Probe (ρ=0.97)")
    ax.plot(xs[:4], hn_vals[:4], "s-", color="#E45756", lw=2.1, markersize=6, label="Zero-Shot Univalent N-Probe (ρ=0.96)")
    ax.plot(xs[:4], hv_vals[:4], "^--", color="#7F7F7F", lw=1.7, markersize=5, label="Bipolar V-Probe (Flat near 0!)")
    ax.bar(4 - 0.16, hp_vals[4], 0.28, color="#2CA02C", alpha=0.55, edgecolor="#1E7A1E")
    ax.bar(4 + 0.16, hn_vals[4], 0.28, color="#E45756", alpha=0.55, edgecolor="#900000")
    ax.axvline(3.5, color="gray", ls=":", lw=1.0)
    ax.axhline(0, color="black", lw=0.7)
    ax.set_xticks(xs)
    ax.set_xticklabels(steps, fontsize=7.6)
    ax.set_ylabel("Zero-Shot Probe Score (Fit ONLY on Univalent Set A)")
    ax.set_ylim(-0.6, 4.3)
    ax.set_title("B. Iso-Valence Diagonal (v≡0) & H4 Vivid Control (7B):\nBoth P & N Rise Monotonically; Vivid Neutral Leaks Partially (1.18)")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", loc="upper left", fontsize=6.8)
    ax.grid(alpha=0.25)

    # Panel C: Zero-Param Out-of-Sample Composition (Bipolar Damped Avg vs Unscaled Bivariate Offset)
    ax = axes[2]
    r2_off = [d30[k]["by_layer"][str(d30[k]["main_layer"])]["zero_param_composition"]["SetB"]["shift_r2_bivariate_offset"] for k, _ in m_ord]
    r2_avg = [d30[k]["by_layer"][str(d30[k]["main_layer"])]["zero_param_composition"]["SetB"]["shift_r2_bipolar_avg"] for k, _ in m_ord]
    ax.bar(x - w / 2, r2_off, w, label="Unscaled Offset: h(p,0)+h(0,n)-h(0,0)", color="#4C78A8", edgecolor="white")
    ax.bar(x + w / 2, r2_avg, w, label="Sub-Additive Blend: 0.5[h(p,0)+h(0,n)]", color="#2CA02C", edgecolor="white")
    for xi, (vo, va) in enumerate(zip(r2_off, r2_avg)):
        ax.text(xi - w / 2, vo + 0.015, f"{vo:.2f}", ha="center", va="bottom", fontsize=7.0)
        ax.text(xi + w / 2, va + 0.015, f"{va:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in m_ord], fontsize=7.8)
    ax.set_ylim(0.0, 0.88)
    ax.set_ylabel("Zero-Param Out-of-Sample Shift R² (UNSEEN Set B)")
    ax.set_title("C. Sub-Additive Composition (All 5 Models, p<0.004):\nDamped Blend Beats Unscaled Sum (Avoids 2× Shared-s Overshoot)")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", loc="upper left", fontsize=6.9)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Figure 24 (Exp 30): Pre-Query Evaluative Space Geometry — Acute Evaluative Cone, Iso-Valence Diagonal, and Sub-Additive Composition", fontsize=11.5, fontweight="bold", y=1.03)
    plt.tight_layout()
    save_both(fig, "fig24_acute_evaluative_cone.png")


def make_fig25():
    d31 = json.load(open(os.path.join(R8_ROOT, "exp31_task_aggregation_results.json")))["models"]
    q3 = d31["qwen3b_inst"]
    q7 = d31["qwen7b_inst"]

    fig, axes = plt.subplots(1, 3, figsize=(17.6, 5.1))

    # Panel A: Task-Driven Geometric Reorganization (Raw Acute Cone -> 85-89° Unipolar Orthogonalization vs Arousal Collapse!)
    ax = axes[0]
    t_ord = [
        ("0_pre_query_raw", "Raw\nPreQuery"),
        ("6_arousal_only", "Arousal\nRating"),
        ("4_primary_emo", "Primary\nEmotion"),
        ("5_mixed_nonleading", "4-Way\nMixed"),
        ("2_unipolar_pos", "Unipolar\nPos"),
        ("3_unipolar_neg", "Unipolar\nNeg"),
        ("1_bipolar_overall", "Bipolar\nOverall"),
    ]
    x = np.arange(len(t_ord))
    w = 0.34
    ang3 = [q3["part1_task_geometry"][k]["angle_pn_diffmean_deg"] for k, _ in t_ord]
    ang7 = [q7["part1_task_geometry"][k]["angle_pn_diffmean_deg"] for k, _ in t_ord]
    ax.bar(x - w / 2, ang3, w, label="Qwen2.5-3B-Inst (DM Angle)", color="#4C78A8", edgecolor="white")
    ax.bar(x + w / 2, ang7, w, label="Qwen2.5-7B-Inst (DM Angle)", color="#F58518", edgecolor="white")
    ax.axhline(90, color="#2CA02C", ls="--", lw=1.1, label="Exact Orthogonality (90°)")
    for xi, (v3, v7) in enumerate(zip(ang3, ang7)):
        y3 = v3 + 3.2 if 85 <= v3 <= 91 else v3 + 1.6
        y7 = v7 + 3.2 if 85 <= v7 <= 91 else v7 + 1.6
        ax.text(xi - w / 2, y3, f"{v3:.0f}°", ha="center", va="bottom", fontsize=6.7, fontweight="bold" if v3 >= 84 else "normal")
        ax.text(xi + w / 2, y7, f"{v7:.0f}°", ha="center", va="bottom", fontsize=6.7, fontweight="bold" if v7 >= 84 else "normal")
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in t_ord], fontsize=7.2)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Univalent Diff-of-Means Angle ∠(u_p, u_n) (deg)")
    ax.set_title("A. Task-Driven Orthogonalization vs. Cone Collapse:\nArousal (30–35°) vs. Unipolar P/N (84–89°) & Bipolar (73–96°)")
    ax.legend(frameon=True, facecolor="white", framealpha=0.90, edgecolor="none", loc="upper left", fontsize=6.8)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Behavioral Funnel Ratio Var(V)/Var(S) & r(V) vs r(S) on Qwen2.5-7B!
    ax = axes[1]
    rv7 = [q7["part1_task_geometry"][k]["r_proj_V_with_v"] for k, _ in t_ord]
    rs7 = [q7["part1_task_geometry"][k]["r_proj_S_with_s"] for k, _ in t_ord]
    fv7 = [q7["part1_task_geometry"][k]["funnel_var_V_over_S"] for k, _ in t_ord]
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax.bar(x - 0.18, rv7, 0.34, label="r(Proj_V, v=p-n) [Valence]", color="#E45756", edgecolor="white")
    ax.bar(x + 0.18, rs7, 0.34, label="r(Proj_S, s=p+n) [Total Act]", color="#4C78A8", edgecolor="white")
    ax2.plot(x, fv7, "ko-", lw=1.8, markersize=5.2, label="Funnel Ratio Var(V)/Var(S)")
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in t_ord], fontsize=7.2)
    ax.set_ylim(0, 1.15)
    ax2.set_ylim(0, 3.2)
    ax.set_ylabel("Zero-Shot Correlation r (UNSEEN Set B)")
    ax2.set_ylabel("Variance Funnel Ratio Var(V) / Var(S)")
    ax.set_title("B. Cacioppo's Behavioral Funnel (Qwen2.5-7B):\nBipolar Query Crushes r(S) (0.91→0.38) & Boosts r(V) (0.67→0.94)")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=True, facecolor="white", framealpha=0.90, edgecolor="none", loc="upper left", fontsize=6.6)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Behavioral Negativity Dominance (XTalk P<-N vs N<-P) & Set C Arousal != Total Activation s
    ax = axes[2]
    m_b = [("qwen3b_base", "3B-Base"), ("qwen3b_inst", "3B-Inst"), ("qwen7b_inst", "7B-Inst")]
    xb = np.arange(len(m_b))
    wb = 0.22
    rp = [d31[k]["part2_behavioral_setB"]["r_p_beh_mixed"] for k, _ in m_b]
    rn = [d31[k]["part2_behavioral_setB"]["r_n_beh_mixed"] for k, _ in m_b]
    xt_pn = [d31[k]["part2_behavioral_setB"]["xtalk_beh_p_from_n"] for k, _ in m_b]
    xt_np = [d31[k]["part2_behavioral_setB"]["xtalk_beh_n_from_p"] for k, _ in m_b]
    ax.bar(xb - 1.5 * wb, rp, wb, label="Beh r(P_beh, p) Mixed", color="#2CA02C", edgecolor="white")
    ax.bar(xb - 0.5 * wb, rn, wb, label="Beh r(N_beh, n) Mixed", color="#4C78A8", edgecolor="white")
    ax.bar(xb + 0.5 * wb, xt_pn, wb, label="XTalk P←N (Negativity Bias!)", color="#E45756", edgecolor="white")
    ax.bar(xb + 1.5 * wb, xt_np, wb, label="XTalk N←P (~0 Immune!)", color="#F58518", edgecolor="white")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(xb)
    ax.set_xticklabels([l for _, l in m_b], fontsize=8.2)
    ax.set_ylim(-0.72, 1.15)
    ax.set_ylabel("Behavioral Correlation r / Cross-Talk Slope")
    ax.set_title("C. Behavioral Negativity Dominance on UNSEEN Set B:\nN_beh Immune to P (-0.02/-0.16); P_beh Inhibited by N (-0.41/-0.55)")
    ax.legend(frameon=True, facecolor="white", framealpha=0.90, edgecolor="none", loc="lower left", fontsize=6.7, ncol=2)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Figure 25 (Exp 31): Task-Dependent Affective Aggregation — Unipolar Orthogonalization, Bipolar Funnel, and Negativity Bias", fontsize=11.5, fontweight="bold", y=1.03)
    plt.tight_layout()
    save_both(fig, "fig25_task_aggregation_funnel.png")


def make_fig26():
    d32 = json.load(open(os.path.join(R8_ROOT, "exp32_causal_pn_results.json")))["models"]
    q7 = d32["qwen7b_inst"]["part_a_selective_leace"]
    q3a = d32["qwen3b_inst"]["part_a_selective_leace"]
    q3b = d32["qwen3b_inst"]["part_b_patching_restoration"]

    fig, axes = plt.subplots(1, 3, figsize=(17.6, 5.1))

    # Panel A: Exact Causal 4-Way Functional Dissociation on Qwen2.5-7B (UNSEEN Set B, Factual=0.80 across ALL!)
    ax = axes[0]
    c_ord = [
        ("intact", "Intact"),
        ("RAND_1D_ctrl", "RAND\n1D Ctrl"),
        ("LEACE_P_only", "LEACE\nP-Only"),
        ("LEACE_N_only", "LEACE\nN-Only"),
        ("LEACE_V_bipolar", "LEACE\nV-Bipol"),
        ("LEACE_S_total", "LEACE\nS-Total"),
        ("LEACE_PN_2D", "LEACE\nPN-2D"),
    ]
    x = np.arange(len(c_ord))
    w = 0.21
    sp = [q7[k]["span_p_3_minus_0"] / q7["intact"]["span_p_3_minus_0"] for k, _ in c_ord]
    sn = [q7[k]["span_n_3_minus_0"] / q7["intact"]["span_n_3_minus_0"] for k, _ in c_ord]
    sv = [q7[k]["span_v_30_minus_03"] / q7["intact"]["span_v_30_minus_03"] for k, _ in c_ord]
    sm = [q7[k]["mix_vs_neu_prob_gap"] / (q7["intact"]["mix_vs_neu_prob_gap"] + 1e-8) for k, _ in c_ord]

    ax.bar(x - 1.5 * w, sp, w, label="Unipolar P Span (rel.)", color="#2CA02C", edgecolor="white")
    ax.bar(x - 0.5 * w, sn, w, label="Unipolar N Span (rel.)", color="#F58518", edgecolor="white")
    ax.bar(x + 0.5 * w, sv, w, label="Bipolar V Span (rel.)", color="#E45756", edgecolor="white")
    ax.bar(x + 1.5 * w, sm, w, label="Mixed-vs-Neutral Gap (rel.)", color="#4C78A8", edgecolor="white")
    ax.axhline(1.0, color="gray", ls="--", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in c_ord], fontsize=7.0)
    ax.set_ylim(0.0, 1.32)
    ax.set_ylabel("Retained Behavioral Sensitivity (Intact = 1.0, Fact = 0.80)")
    ax.set_title("A. Causal 4-Way Functional Dissociation (Qwen2.5-7B):\nLEACE_V Crushes Bipolar (-67%) Only; LEACE_S Crushes Mixed (-75%) Only!")
    ax.legend(frameon=True, facecolor="white", framealpha=0.90, edgecolor="none", loc="upper right", fontsize=6.5, ncol=2)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Qwen2.5-3B Selective LEACE (4-Way Mirror!) + Cross-Cell 1D P-Restoration from Pure (3,0) -> Bittersweet (3,3)
    ax = axes[1]
    sp3 = [q3a[k]["span_p_3_minus_0"] / (q3a["intact"]["span_p_3_minus_0"] + 1e-8) for k, _ in c_ord]
    sn3 = [q3a[k]["span_n_3_minus_0"] / (q3a["intact"]["span_n_3_minus_0"] + 1e-8) for k, _ in c_ord]
    sv3 = [q3a[k]["span_v_30_minus_03"] / (q3a["intact"]["span_v_30_minus_03"] + 1e-8) for k, _ in c_ord]
    sm3 = [q3a[k]["mix_vs_neu_prob_gap"] / (q3a["intact"]["mix_vs_neu_prob_gap"] + 1e-8) for k, _ in c_ord]
    ax.bar(x - 1.5 * w, sp3, w, label="Unipolar P Span (rel.)", color="#2CA02C", edgecolor="white")
    ax.bar(x - 0.5 * w, sn3, w, label="Unipolar N Span (rel.)", color="#F58518", edgecolor="white")
    ax.bar(x + 0.5 * w, sv3, w, label="Bipolar V Span (rel.)", color="#E45756", edgecolor="white")
    ax.bar(x + 1.5 * w, sm3, w, label="Mixed-vs-Neutral Gap (rel.)", color="#4C78A8", edgecolor="white")
    ax.axhline(1.0, color="gray", ls="--", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in c_ord], fontsize=7.0)
    ax.set_ylim(0.0, 1.32)
    ax.set_ylabel("Retained Behavioral Sensitivity (Qwen2.5-3B, Intact = 1.0)")
    ax.set_title("B. Replication on Qwen2.5-3B + Cross-Cell Restoration:\nLEACE_V Boosts Mixed (+7%); LEACE_S Cuts Mixed (-42%) Only!")
    ax.legend(frameon=True, facecolor="white", framealpha=0.90, edgecolor="none", loc="upper right", fontsize=6.5, ncol=2)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Selective Minimal-Pair P-Only [(3,3)->(0,3)] & N-Only [(3,3)->(3,0)] Causal Activation Patching (Qwen2.5-3B)
    ax = axes[2]
    pp = q3b["P_only_patch_33_to_03"]
    pn = q3b["N_only_patch_33_to_30"]
    ls = sorted([int(k) for k in pp["p_beh"]["by_layer"].keys()])
    ax.plot(ls, [pp["p_beh"]["by_layer"][str(l)]["delta_from_tgt"] for l in ls], "o-", color="#2CA02C", lw=2.1, label="P-Patch [(3,3)→(0,3)]: On-Target ΔP_beh ↑")
    ax.plot(ls, [pp["n_beh"]["by_layer"][str(l)]["delta_from_tgt"] for l in ls], "o--", color="#98DF8A", lw=1.6, label="P-Patch [(3,3)→(0,3)]: Off-Target ΔN_beh (~0)")
    ax.plot(ls, [pn["n_beh"]["by_layer"][str(l)]["delta_from_tgt"] for l in ls], "s-", color="#E45756", lw=2.1, label="N-Patch [(3,3)→(3,0)]: On-Target ΔN_beh ↑")
    ax.plot(ls, [pn["p_beh"]["by_layer"][str(l)]["delta_from_tgt"] for l in ls], "s--", color="#FF9896", lw=1.6, label="N-Patch [(3,3)→(3,0)]: Off-Target ΔP_beh")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("Patched Layer Index (UNSEEN Set B Minimal Pairs)")
    ax.set_ylabel("Causal Behavioral Rating Shift ΔScore (0–3 Scale)")
    ax.set_title("C. Minimal-Pair Selective P-Only & N-Only Patching:\nOn-Target P/N Ratings Shift Strongly While Off-Target Stays Flat")
    ax.legend(frameon=True, facecolor="white", framealpha=0.90, edgecolor="none", loc="upper left", fontsize=6.6)
    ax.grid(alpha=0.25)

    fig.suptitle("Figure 26 (Exp 32): Causal Functional Dissociation of Positive (P), Negative (N), Bipolar (V), and Total-Activation (S) Substrates", fontsize=11.5, fontweight="bold", y=1.03)
    plt.tight_layout()
    save_both(fig, "fig26_causal_pn_dissociation.png")


def make_fig27():
    d33 = json.load(open(os.path.join(R8_ROOT, "exp33_natural_boundary_results.json")))["models"]
    q7 = d33["qwen7b_inst"]
    q3 = d33["qwen3b_inst"]

    fig, axes = plt.subplots(1, 3, figsize=(17.6, 5.1))

    strata_ord = [
        ("1_HeldOut_Neutral", "Unan.\nNeutral"),
        ("7_EmoVsNeu_Uncert", "Emo/Neu\nUncert"),
        ("2_HeldOut_PurePos", "Unan.\nPurePos"),
        ("3_HeldOut_PureNeg", "Unan.\nPureNeg"),
        ("6_InterRater_DisOpp", "Inter-Rater\nDisagree"),
        ("5_CoexOpp_1Rater", "1-Rater\nCoexist"),
        ("4_CoexOpp_2PlusRaters", "2+ Rater\nCoexist"),
    ]
    x = np.arange(len(strata_ord))
    w = 0.27

    # Panel A: Zero-Shot Univalent-Only Geometric Coordinates (hat_p, hat_n, min(p,n)) on Real-World Reddit (Qwen2.5-7B)
    ax = axes[0]
    g7 = q7["part1_natural_geometry"]["strata"]
    ax.bar(x - w, [g7[k]["hat_p_mean"] for k, _ in strata_ord], w, label="Zero-Shot Univalent hat_p", color="#2CA02C", edgecolor="white")
    ax.bar(x, [g7[k]["hat_n_mean"] for k, _ in strata_ord], w, label="Zero-Shot Univalent hat_n", color="#E45756", edgecolor="white")
    ax.bar(x + w, [g7[k]["min_pn_mean"] for k, _ in strata_ord], w, label="Coactivation min(p, n) ↑", color="#4C78A8", edgecolor="white")
    ax.axhline(0, color="black", lw=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in strata_ord], fontsize=6.9)
    ax.set_ylim(-0.15, 0.96)
    ax.set_ylabel("Zero-Shot Univalent Probe Score (Real Reddit)")
    ax.set_title("A. Real-World GoEmotions Zero-Shot Geometry (7B):\nmin(p,n) Scales With Rater Consensus (2+R > Dis p=0.033)")
    ax.legend(frameon=True, facecolor="white", framealpha=0.90, edgecolor="none", loc="upper left", fontsize=6.8)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Independent Behavioral Unipolar Ratings & Spontaneous P(mixed) on Real-World Reddit (Qwen2.5-7B)
    ax = axes[1]
    b7 = q7["part2_natural_behavioral"]
    ax.bar(x - w, [b7[k]["p_beh_mean"] / 3.0 for k, _ in strata_ord], w, label="Unipolar P_beh (÷3)", color="#2CA02C", edgecolor="white")
    ax.bar(x, [b7[k]["n_beh_mean"] / 3.0 for k, _ in strata_ord], w, label="Unipolar N_beh (÷3)", color="#E45756", edgecolor="white")
    ax.bar(x + w, [b7[k]["p_mixed_cat_mean"] for k, _ in strata_ord], w, label="Spontaneous P(mixed) ↑", color="#9467BD", edgecolor="white")
    ax.annotate("2+ Rater Coexist (0.59)\nvs. Disagree (0.23)\np = 0.0011!", xy=(6 + w, 0.60), xytext=(3.0, 0.72),
                fontsize=7.1, fontweight="bold", color="#5B2C6F",
                arrowprops=dict(arrowstyle="->", color="#5B2C6F", lw=1.0))
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in strata_ord], fontsize=6.9)
    ax.set_ylim(0.0, 0.96)
    ax.set_ylabel("Normalized Rating / Spontaneous P(mixed)")
    ax.set_title("B. Real-World Behavioral Stratification (Qwen2.5-7B):\n2+Rater (0.59) > 1-Rater (0.49) > Disagree (0.23) > Pure (0.03)")
    ax.legend(frameon=True, facecolor="white", framealpha=0.90, edgecolor="none", loc="upper left", fontsize=6.8)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Cross-Concept Univalent Opposite-Pair Angle Boundary (Natural Emotions vs Schwartz Values vs Physical Compass)
    ax = axes[2]
    doms = ["Natural Reddit\nEmotions", "Schwartz Moral\nValues", "Physical\nCompass"]
    xd = np.arange(len(doms))
    w3 = 0.32
    a3 = [
        q3["part1_natural_geometry"]["natural_angle_pn_ridge_deg"],
        q3["part3_cross_concept_angles"]["schwartz_values"]["mean_univalent_angle_ridge_deg"],
        q3["part3_cross_concept_angles"]["physical_compass"]["mean_univalent_angle_ridge_deg"],
    ]
    a7 = [
        q7["part1_natural_geometry"]["natural_angle_pn_ridge_deg"],
        q7["part3_cross_concept_angles"]["schwartz_values"]["mean_univalent_angle_ridge_deg"],
        q7["part3_cross_concept_angles"]["physical_compass"]["mean_univalent_angle_ridge_deg"],
    ]
    ax.bar(xd - w3 / 2, a3, w3, label="Qwen2.5-3B-Inst (Ridge Angle)", color="#4C78A8", edgecolor="white")
    ax.bar(xd + w3 / 2, a7, w3, label="Qwen2.5-7B-Inst (Ridge Angle)", color="#F58518", edgecolor="white")
    for xi, (v3, v7) in enumerate(zip(a3, a7)):
        ax.text(xi - w3 / 2, v3 + 1.5, f"{v3:.1f}°", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
        ax.text(xi + w3 / 2, v7 + 1.5, f"{v7:.1f}°", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    ax.axhline(90, color="#2CA02C", ls="--", lw=1.0, label="90° Orthogonal Reference")
    ax.set_xticks(xd)
    ax.set_xticklabels(doms, fontsize=8.0)
    ax.set_ylim(0, 102)
    ax.set_ylabel("Univalent Opposite-Pair Angle (Raw Text End)")
    ax.set_title("C. Cross-Concept Univalent Separation Gradient:\nEmotions (73–75°) > Moral Values (35°) > Physical Compass (20°)")
    ax.legend(frameon=True, facecolor="white", framealpha=0.90, edgecolor="none", loc="upper right", fontsize=6.9)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Figure 27 (Exp 33): Independent Natural GoEmotions Consensus Verification and Cross-Concept Univalent Boundary", fontsize=11.5, fontweight="bold", y=1.03)
    plt.tight_layout()
    save_both(fig, "fig27_natural_consensus_verification.png")


if __name__ == "__main__":
    targets = sys.argv[1:] if len(sys.argv) > 1 else ["24", "25", "26", "27"]
    if "24" in targets:
        make_fig24()
    if "25" in targets:
        make_fig25()
    if "26" in targets:
        make_fig26()
    if "27" in targets:
        make_fig27()
