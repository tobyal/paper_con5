"""
Generate Round 10 publication-quality figures (Fig 31 - Fig 34):
  - Fig 31 (Exp 37 — Experiment A): Falsification of Emotion-Specific ~60° Angle vs. Confirmation of
                                    Domain-Specific Affective Activation Ray e_s^affect (5 Models)
  - Fig 32 (Exp 38 — Experiment B): Unified Fixed-Raw Coordinate Task Aggregation (Var Funnel 10-49x,
                                    Rotation vs. Full-D S-Retention, and Causal Narrative-End 2D Transport)
  - Fig 33 (Exp 39 + 39B — Experiment C): Single Fixed Projector Dissociation (Pre-Query narrative_end
                                          vs. Pooled Shared Readout), Continuous Strength Sweep λ, &
                                          Cross-Scenario 1D Positive Restoration
  - Fig 34 (Exp 40 — Experiment D): Zero-Shot Artificial-Set-A Generalization to 5 Independent Contrasts
                                    (Including Zero-Emotion-Word Implicit Pragmatics!) & Real-World GoEmotions
"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R10_ROOT = r"e:\0_antigravity_projects\paper_con5\results\round10"
FIG_LOCAL = r"e:\0_antigravity_projects\paper_con5\results\figures"
FIG_ART = r"C:\Users\tobyal\.gemini\antigravity\brain\bc98c0a7-5076-4271-94aa-3662478258a8"
os.makedirs(FIG_LOCAL, exist_ok=True)
os.makedirs(FIG_ART, exist_ok=True)

plt.rcParams.update({
    "font.size": 9.0,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 160,
})


def save_both(fig, fname):
    for d in [FIG_LOCAL, FIG_ART]:
        fig.savefig(os.path.join(d, fname), dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {fname} -> local & artifact dir")


def make_fig31():
    d37 = json.load(open(os.path.join(R10_ROOT, "exp37_acute_cone_specificity_results.json")))["models"]
    m_ord = [
        ("qwen3b_base", "Qwen2.5\n3B-Base"),
        ("qwen3b_inst", "Qwen2.5\n3B-Inst"),
        ("qwen7b_inst", "Qwen2.5\n7B-Inst"),
        ("llama32_3b_inst", "Llama-3.2\n3B-Inst"),
        ("gemma2_2b_inst", "Gemma-2\n2B-it"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(17.8, 5.15))

    # Panel A: Direct Angle Falsification — Affect vs Physical Antonyms vs Orthogonal Vividness (Ridge 0->3)
    ax = axes[0]
    x = np.arange(len(m_ord))
    w = 0.25
    a_aff = [d37[k]["domains"]["1_affect_pn"]["angle_ridge_0to3_deg"] for k, _ in m_ord]
    a_phy = [d37[k]["domains"]["2_physical_antonyms"]["angle_ridge_0to3_deg"] for k, _ in m_ord]
    a_viv = [d37[k]["domains"]["3_orthogonal_vivid"]["angle_ridge_0to3_deg"] for k, _ in m_ord]
    ax.bar(x - w, a_aff, w, label="Affect (Pos vs Neg)", color="#E45756", edgecolor="white")
    ax.bar(x, a_phy, w, label="Non-Affect Physical Antonyms", color="#4C78A8", edgecolor="white")
    ax.bar(x + w, a_viv, w, label="Non-Affect Visual×Acoustic Vivid", color="#2CA02C", edgecolor="white")
    ax.axhline(90, color="gray", ls="--", lw=1.0, label="90° Orthogonal Ref")
    for xi, (v1, v2, v3) in enumerate(zip(a_aff, a_phy, a_viv)):
        ax.text(xi - w, v1 + 1.4, f"{v1:.0f}°", ha="center", va="bottom", fontsize=6.4, fontweight="bold")
        ax.text(xi, v2 + 1.4, f"{v2:.0f}°", ha="center", va="bottom", fontsize=6.3)
        ax.text(xi + w, v3 + 1.4, f"{v3:.0f}°", ha="center", va="bottom", fontsize=6.3)
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in m_ord], fontsize=7.6)
    ax.set_ylim(0, 104)
    ax.set_ylabel("Univalent-Only Ridge Angle ∠(u_a, u_b) (deg)")
    ax.set_title("A. Falsification of Emotion-Specific ~60° Angle:\nNon-Affective Physical & Vividness Controls Form Same 59°–74° Cone!")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", loc="upper left", fontsize=6.5)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Anchor-Free (1->3) vs Anchor-Included (0->3) & Non-Affect Projection Removal
    ax = axes[1]
    dm03 = [d37[k]["domains"]["1_affect_pn"]["angle_dm_0to3_deg"] for k, _ in m_ord]
    dm_po = [d37[k]["shared_ray_decomposition"]["aff_dm_angle_after_projout_both_nonaff_eS"] for k, _ in m_ord]
    dm13 = [d37[k]["domains"]["1_affect_pn"]["angle_inc_dm_1to3_deg"] for k, _ in m_ord]
    ax.bar(x - w, dm03, w, label="Affect DM (0→3, Anchored)", color="#F58518", edgecolor="white")
    ax.bar(x, dm_po, w, label="Affect DM Minus Non-Aff e_s", color="#9467BD", edgecolor="white")
    ax.bar(x + w, dm13, w, label="Affect Anchor-Free (1→3)", color="#2CA02C", edgecolor="white")
    ax.axhline(90, color="gray", ls="--", lw=1.0)
    for xi, (v1, v2, v3) in enumerate(zip(dm03, dm_po, dm13)):
        ax.text(xi - w, v1 + 1.4, f"{v1:.0f}°", ha="center", va="bottom", fontsize=6.4)
        ax.text(xi, v2 + 1.4, f"{v2:.0f}°", ha="center", va="bottom", fontsize=6.4)
        ax.text(xi + w, v3 + 1.4, f"{v3:.0f}°", ha="center", va="bottom", fontsize=6.4, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in m_ord], fontsize=7.6)
    ax.set_ylim(0, 102)
    ax.set_ylabel("Affective Diff-of-Means Angle ∠(u_p, u_n) (deg)")
    ax.set_title("B. Anchor-Free Widening (+9°–17°) vs Non-Affect Removal (+1°):\nCone Reflects Shared Affect-Presence Jump, NOT Generic Vividness")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", loc="upper left", fontsize=6.5)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Semantic Specificity of Shared Affective Ray e_s^affect!
    ax = axes[2]
    c_viv = [d37[k]["shared_ray_decomposition"]["cos_eS_aff_vs_eS_ortho_vivid"] for k, _ in m_ord]
    c_phy = [d37[k]["shared_ray_decomposition"]["cos_eS_aff_vs_eS_phys"] for k, _ in m_ord]
    c_clm = [d37[k]["shared_ray_decomposition"]["cos_eS_aff_vs_calm_low_arousal"] for k, _ in m_ord]
    c_fer = [d37[k]["shared_ray_decomposition"]["cos_eS_aff_vs_fear_high_arousal"] for k, _ in m_ord]
    w4 = 0.20
    ax.bar(x - 1.5 * w4, c_viv, w4, label="cos(e_s^aff, e_s^vivid) [Non-Aff]", color="#7F7F7F", edgecolor="white")
    ax.bar(x - 0.5 * w4, c_phy, w4, label="cos(e_s^aff, e_s^phys) [Non-Aff]", color="#B0B0B0", edgecolor="white")
    ax.bar(x + 0.5 * w4, c_clm, w4, label="cos(e_s^aff, Unseen Calm) [Low-Aro]", color="#2CA02C", edgecolor="white")
    ax.bar(x + 1.5 * w4, c_fer, w4, label="cos(e_s^aff, Unseen Fear) [High-Aro]", color="#E45756", edgecolor="white")
    for xi in range(len(m_ord)):
        ax.text(xi - 1.5 * w4, c_viv[xi] + 0.015, f"{c_viv[xi]:.2f}", ha="center", va="bottom", fontsize=5.9)
        ax.text(xi + 0.5 * w4, c_clm[xi] + 0.015, f"{c_clm[xi]:.2f}", ha="center", va="bottom", fontsize=5.9, fontweight="bold")
        ax.text(xi + 1.5 * w4, c_fer[xi] + 0.015, f"{c_fer[xi]:.2f}", ha="center", va="bottom", fontsize=5.9, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in m_ord], fontsize=7.6)
    ax.set_ylim(0.0, 0.94)
    ax.set_ylabel("Cosine Alignment With Shared Ray e_s^affect")
    ax.set_title("C. Domain-Specific Semantics of e_s^affect:\nOrthogonal to Non-Aff Vividness (0.06–0.22); Equal Calm & Fear (+0.42–0.74)!")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", loc="upper right", fontsize=6.3)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Figure 31 (Exp 37 — Experiment A): Acute-Cone Specificity Audit — Geometry Is Generic Across Attributes, While Shared Ray e_s^affect Is Affect-Specific", fontsize=11.1, fontweight="bold", y=1.03)
    plt.tight_layout()
    save_both(fig, "fig31_acute_cone_specificity.png")


def make_fig32():
    d38 = json.load(open(os.path.join(R10_ROOT, "exp38_unified_aggregation_results.json")))["models"]
    fig, axes = plt.subplots(1, 3, figsize=(17.8, 5.15))

    # Panel A: Fixed Raw-Basis Funnel Surge Across Positions (narr_end -> prompt_mid -> ans_readout) & Models!
    ax = axes[0]
    m_ord = [
        ("qwen7b_inst", "Qwen2.5\n7B-Inst"),
        ("qwen3b_inst", "Qwen2.5\n3B-Inst"),
        ("qwen3b_base", "Qwen2.5\n3B-Base"),
        ("llama32_3b_inst", "Llama-3.2\n3B-Inst"),
    ]
    x = np.arange(len(m_ord))
    w = 0.25
    f_raw = [d38[k]["part1_unified_focus"]["0_pre_query_raw"]["ans_readout"]["funnel_raw_V_over_S"] for k, _ in m_ord]
    f_mid = [d38[k]["part1_unified_focus"]["1_bipolar_overall"]["prompt_mid"]["funnel_raw_V_over_S"] for k, _ in m_ord]
    f_ans = [d38[k]["part1_unified_focus"]["1_bipolar_overall"]["ans_readout"]["funnel_raw_V_over_S"] for k, _ in m_ord]
    ax.bar(x - w, f_raw, w, label="Raw Pre-Query (Fixed Raw Basis)", color="#7F7F7F", edgecolor="white")
    ax.bar(x, f_mid, w, label="Bipolar Prompt-Mid (Fixed Raw Basis)", color="#F58518", edgecolor="white")
    ax.bar(x + w, f_ans, w, label="Bipolar Answer-Readout (Fixed Raw Basis)", color="#E45756", edgecolor="white")
    for xi, (vr, vm, va) in enumerate(zip(f_raw, f_mid, f_ans)):
        ax.text(xi - w, vr + 0.35, f"{vr:.2f}", ha="center", va="bottom", fontsize=6.5)
        ax.text(xi, vm + 0.35, f"{vm:.2f}", ha="center", va="bottom", fontsize=6.5)
        ax.text(xi + w, va + 0.35, f"{va:.1f}\n({va/vr:.0f}×)", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color="#900000")
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in m_ord], fontsize=7.8)
    ax.set_ylim(0, 22.0)
    ax.set_ylabel("Fixed-Raw Variance Ratio Var(V_raw) / Var(S_raw)")
    ax.set_title("A. Fixed Unified-Basis Bipolar Funnel Surge (10×–50×):\nEmerges Sharply Only at Final Answer-Readout Token!")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", loc="upper right", fontsize=6.5)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Rotation vs. Compression Disentanglement (Qwen2.5-7B-Inst, Fixed Raw vs Full-D Ridge)
    ax = axes[1]
    t_ord = [
        ("0_pre_query_raw", "Raw"),
        ("6_arousal_only", "Arousal"),
        ("5_mixed_nonleading", "Mixed"),
        ("2_unipolar_pos", "Uni-Pos"),
        ("3_unipolar_neg", "Uni-Neg"),
        ("1_bipolar_overall", "Bipolar"),
    ]
    q7 = d38["qwen7b_inst"]["part1_unified_focus"]
    xt = np.arange(len(t_ord))
    wt = 0.25
    rV_raw = [q7[k]["ans_readout"]["rV_raw_axis"] for k, _ in t_ord]
    rS_full = [q7[k]["ans_readout"]["rS_full_Ddim"] for k, _ in t_ord]
    pa1 = [q7[k]["ans_readout"]["subspace_principal_angles_deg"][0] / 90.0 for k, _ in t_ord]
    ax.bar(xt - wt, rV_raw, wt, label="Fixed-Raw Axis r(V_raw, v)", color="#E45756", edgecolor="white")
    ax.bar(xt, rS_full, wt, label="Full-D Unconstrained r(S_full, s)", color="#4C78A8", edgecolor="white")
    ax.bar(xt + wt, pa1, wt, label="Principal Angle ÷ 90° (Rotation!)", color="#2CA02C", edgecolor="white")
    for xi, (rv, rs, pa) in enumerate(zip(rV_raw, rS_full, pa1)):
        ax.text(xi, rs + 0.015, f"{rs:.2f}", ha="center", va="bottom", fontsize=6.2, fontweight="bold")
        if pa > 0.1:
            ax.text(xi + wt, pa + 0.015, f"{pa*90:.0f}°", ha="center", va="bottom", fontsize=6.1)
    ax.set_xticks(xt)
    ax.set_xticklabels([l for _, l in t_ord], fontsize=7.5)
    ax.set_ylim(0, 1.30)
    ax.set_ylabel("Correlation r / Normalized Principal Angle (Qwen7B)")
    ax.set_title("B. Rotation + Variance Attenuation, NOT Erasure (7B):\nTasks Rotate Readout 74°–86°, Yet Full-D r(S) Stays 0.96–0.98!")
    ax.legend(frameon=True, facecolor="white", framealpha=0.94, edgecolor="none", loc="upper left", fontsize=6.3)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Smoking-Gun Causal Cross-Position Transport (Patching ONLY 2D Raw Plane at narrative_end -> Downstream Behavior!)
    ax = axes[2]
    tr = d38["qwen7b_inst"]["part4_causal_transport"]
    p_ord = [
        ("intact_00", "Intact\n(0,0)"),
        ("patch_33_rand2D", "Rand2D\nCtrl"),
        ("patch_30_raw2D", "Patch\n(3,0) 2D"),
        ("patch_03_raw2D", "Patch\n(0,3) 2D"),
        ("patch_33_raw2D", "Patch\n(3,3) 2D"),
        ("patch_30_raw1D_V", "Patch\n(3,0) 1D-V"),
        ("patch_33_raw1D_S", "Patch\n(3,3) 1D-S"),
    ]
    xp = np.arange(len(p_ord))
    wp = 0.25
    pb = [tr[k]["2_unipolar_pos"] for k, _ in p_ord]
    nb = [tr[k]["3_unipolar_neg"] for k, _ in p_ord]
    vb = [tr[k]["1_bipolar_overall"] for k, _ in p_ord]
    ax.bar(xp - wp, pb, wp, label="Downstream Unipolar P_beh (0–3)", color="#2CA02C", edgecolor="white")
    ax.bar(xp, nb, wp, label="Downstream Unipolar N_beh (0–3)", color="#F58518", edgecolor="white")
    ax.bar(xp + wp, vb, wp, label="Downstream Bipolar V_beh (-3..+3)", color="#E45756", edgecolor="white")
    ax.axhline(0, color="black", lw=0.8)
    for xi, (vp, vn, vv) in enumerate(zip(pb, nb, vb)):
        ax.text(xi + wp, vv + (0.06 if vv >= 0 else -0.06), f"{vv:+.1f}", ha="center", va="bottom" if vv >= 0 else "top", fontsize=6.2, fontweight="bold")
    ax.set_xticks(xp)
    ax.set_xticklabels([l for _, l in p_ord], fontsize=6.9)
    ax.set_ylim(-1.65, 2.95)
    ax.set_ylabel("Downstream Behavioral Rating (Qwen7B, Neutral (0,0) Host)")
    ax.set_title("C. Causal Cross-Position Transport (Patching ONLY narrative_end!):\nPre-Query 2D Raw Plane Drives P, N & Bipolar V (Rand2D = 0.00!)")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", loc="lower right", fontsize=6.3)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Figure 32 (Exp 38 — Experiment B): Unified Fixed-Raw Coordinate Tracking, Rotation vs. Compression, and Causal Cross-Position Transport", fontsize=11.1, fontweight="bold", y=1.03)
    plt.tight_layout()
    save_both(fig, "fig32_unified_coordinate_aggregation.png")


def make_fig33():
    d39 = json.load(open(os.path.join(R10_ROOT, "exp39_fixed_intervention_results.json")))["models"]
    d39b = json.load(open(os.path.join(R10_ROOT, "exp39b_prequery_fixed_leace_results.json")))["models"]
    fig, axes = plt.subplots(1, 3, figsize=(17.8, 5.15))

    # Panel A: Pre-Query Fixed LEACE at narrative_end (ZERO Prompt Knowledge!) — Qwen7B & Llama-3.2
    ax = axes[0]
    m2 = [("qwen7b_inst", "Qwen2.5-7B\n(Phys=0.82)"), ("llama32_3b_inst", "Llama-3.2-3B\n(Phys=0.83)")]
    x = np.arange(len(m2))
    w = 0.19
    v_V = [d39b[k]["results"]["LEACE_V_prequery"]["span_v"] / d39b[k]["results"]["intact"]["span_v"] for k, _ in m2]
    m_V = [d39b[k]["results"]["LEACE_V_prequery"]["mix_gap"] / d39b[k]["results"]["intact"]["mix_gap"] for k, _ in m2]
    v_S = [d39b[k]["results"]["LEACE_S_prequery"]["span_v"] / d39b[k]["results"]["intact"]["span_v"] for k, _ in m2]
    m_S = [d39b[k]["results"]["LEACE_S_prequery"]["mix_gap"] / d39b[k]["results"]["intact"]["mix_gap"] for k, _ in m2]
    ax.bar(x - 1.5 * w, v_V, w, label="PreQuery LEACE_V -> Span_V", color="#E45756", edgecolor="white")
    ax.bar(x - 0.5 * w, m_V, w, label="PreQuery LEACE_V -> MixGap (Intact!)", color="#9ECAE1", edgecolor="#4C78A8", lw=0.8)
    ax.bar(x + 0.5 * w, v_S, w, label="PreQuery LEACE_S -> Span_V (100%!)", color="#FFBE7D", edgecolor="#E45756", lw=0.8)
    ax.bar(x + 1.5 * w, m_S, w, label="PreQuery LEACE_S -> MixGap (-45/-55%!)", color="#4C78A8", edgecolor="white")
    ax.axhline(1.0, color="gray", ls="--", lw=1.0)
    for xi in range(len(m2)):
        for off, val in [(-1.5 * w, v_V[xi]), (-0.5 * w, m_V[xi]), (0.5 * w, v_S[xi]), (1.5 * w, m_S[xi])]:
            ax.text(xi + off, val + 0.02, f"{val:.2f}", ha="center", va="bottom", fontsize=6.8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in m2], fontsize=8.2)
    ax.set_ylim(0.0, 1.34)
    ax.set_ylabel("Retained Downstream Sensitivity (Intact = 1.0)")
    ax.set_title("A. Pre-Query Fixed LEACE @ narrative_end (Zero Prompt Info):\nLEACE_S Cuts MixGap -45% to -55% While Span_V Stays 100%!")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", loc="upper right", fontsize=6.1)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Continuous Strength Sweep λ (ONE Fixed Shared Matrix — Symmetric Mirror Curves!)
    ax = axes[1]
    sw_l = d39["llama32_3b_inst"]["part_b_strength_sweep"]
    sw_7 = d39["qwen7b_inst"]["part_b_strength_sweep"]
    lams = [r["lam"] for r in sw_l["LEACE_V"]]
    l_v_sv = [r["span_v"] / sw_l["LEACE_V"][0]["span_v"] for r in sw_l["LEACE_V"]]
    l_v_mg = [r["mix_gap"] / sw_l["LEACE_V"][0]["mix_gap"] for r in sw_l["LEACE_V"]]
    l_s_mg = [r["mix_gap"] / sw_l["LEACE_S"][0]["mix_gap"] for r in sw_l["LEACE_S"]]
    l_s_sv = [r["span_v"] / sw_l["LEACE_S"][0]["span_v"] for r in sw_l["LEACE_S"]]
    q7_s_mg = [r["mix_gap"] / sw_7["LEACE_S"][0]["mix_gap"] for r in sw_7["LEACE_S"]]
    l_r_sv = [r["span_v"] / sw_l["RAND_Match_V"][0]["span_v"] for r in sw_l["RAND_Match_V"]]

    ax.plot(lams, l_v_sv, "o-", color="#E45756", lw=2.2, label="Llama3.2 Fixed LEACE_V → Span_V (-39%!)")
    ax.plot(lams, l_v_mg, "o--", color="#FF9D9A", lw=1.6, label="Llama3.2 Fixed LEACE_V → MixGap (102% Flat)")
    ax.plot(lams, l_s_mg, "s-", color="#4C78A8", lw=2.2, label="Llama3.2 Fixed LEACE_S → MixGap (-35%!)")
    ax.plot(lams, l_s_sv, "s--", color="#9ECAE1", lw=1.6, label="Llama3.2 Fixed LEACE_S → Span_V (96% Flat)")
    ax.plot(lams, q7_s_mg, "^-", color="#1F4E79", lw=2.0, label="Qwen7B Fixed LEACE_S → MixGap (-59%!)")
    ax.plot(lams, l_r_sv, "d:", color="#7F7F7F", lw=1.6, label="Norm-Matched RAND_1D (Flat 1.0!)")
    ax.axhline(1.0, color="gray", ls="--", lw=0.8)
    ax.set_xlabel("Continuous Erasure Strength λ (Exact Per-Sample Norm Matched)")
    ax.set_ylabel("Retained Sensitivity (λ=0.0 = 1.0)")
    ax.set_ylim(0.32, 1.15)
    ax.set_title("B. Continuous Strength Sweep λ (ONE Fixed Pooled Matrix):\nMonotonic Dose-Response Mirror Dissociation (Norm-Matched Rand Flat!)")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", loc="lower left", fontsize=6.0)
    ax.grid(alpha=0.25)

    # Panel C: Cross-Scenario 1D Positive Restoration Across All 3 Models (Pure (3,0) Scenario j -> Erased (3,3) Scenario i!)
    ax = axes[2]
    m3 = [("qwen7b_inst", "Qwen7B"), ("qwen3b_inst", "Qwen3B"), ("llama32_3b_inst", "Llama3.2")]
    xc = np.arange(len(m3))
    wc = 0.19
    r_int = [d39[k]["part_d_cross_scenario_restore"]["intact_33_p_beh"] for k, _ in m3]
    r_era = [d39[k]["part_d_cross_scenario_restore"]["erased_LEACE_P_33"] for k, _ in m3]
    r_crs = [d39[k]["part_d_cross_scenario_restore"]["restored_CROSS_scenario_30"] for k, _ in m3]
    r_neg = [d39[k]["part_d_cross_scenario_restore"]["negative_ctrl_CROSS_scenario_03"] for k, _ in m3]
    ax.bar(xc - 1.5 * wc, r_int, wc, label="Intact Bittersweet (3,3)", color="#7F7F7F", edgecolor="white")
    ax.bar(xc - 0.5 * wc, r_era, wc, label="Erased (Fixed LEACE_P)", color="#E45756", edgecolor="white")
    ax.bar(xc + 0.5 * wc, r_crs, wc, label="Restored From DIFF-Scenario (3,0) ↑", color="#2CA02C", edgecolor="white")
    ax.bar(xc + 1.5 * wc, r_neg, wc, label="Neg Ctrl: DIFF-Scenario (0,3) ↓", color="#F58518", edgecolor="white")
    for xi in range(len(m3)):
        for off, val in [(-1.5 * wc, r_int[xi]), (-0.5 * wc, r_era[xi]), (0.5 * wc, r_crs[xi]), (1.5 * wc, r_neg[xi])]:
            ax.text(xi + off, val + 0.04, f"{val:.2f}", ha="center", va="bottom", fontsize=6.1, fontweight="bold")
    ax.set_xticks(xc)
    ax.set_xticklabels([l for _, l in m3], fontsize=8.0)
    ax.set_ylim(0, 3.25)
    ax.set_ylabel("Unipolar Positive Rating P_beh on Bittersweet (3,3)")
    ax.set_title("C. Cross-Scenario 1D Positive Restoration (Zero Scenario Overlap):\n1D P From Unrelated (3,0) Story Restores Erased (3,3) (Ctrl (0,3) Fails!)")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", loc="lower right", fontsize=6.1)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Figure 33 (Exp 39 + 39B — Experiment C): Single Fixed-Projector Causal Dissociation, Continuous Strength Sweep λ, and Cross-Scenario Restoration", fontsize=11.0, fontweight="bold", y=1.03)
    plt.tight_layout()
    save_both(fig, "fig33_fixed_intervention_dissociation.png")


def make_fig34():
    d40 = json.load(open(os.path.join(R10_ROOT, "exp40_independent_diagnostics_results.json")))["models"]
    fig, axes = plt.subplots(1, 3, figsize=(17.8, 5.15))

    m3 = [("qwen7b_inst", "Qwen2.5-7B"), ("llama32_3b_inst", "Llama-3.2-3B"), ("gemma2_2b_inst", "Gemma-2-2B")]

    # Panel A: Zero-Shot Artificial-Set-A Geometry vs Behavior Across ALL 5 Independent Contrasts (Qwen7B & Llama3.2 & Gemma2)
    ax = axes[0]
    c_specs = [
        ("C1_neu_vs_coex", "coexist_vs_neutral", "C1: Neutral\nvs Coexist"),
        ("C4_vivid_vs_strong_coex", "strong_coex_vs_vivid", "C4: Vivid\nvs Coexist"),
        ("C5_implicit_no_emoword", "imp_mixed_vs_imp_neutral", "C5: Implicit\n(0 Emo Words)"),
        ("C2_same_vs_two_entity", "same_vs_two_entity", "C2: Same vs\nTwo-Entity"),
        ("C3_sim_vs_vacillation", "sim_vs_vacillation", "C3: Simul. vs\nVacillation"),
    ]
    x = np.arange(len(c_specs))
    w = 0.25
    g7 = [d40["qwen7b_inst"]["contrasts"][cn]["tests"][tk]["geom_min_pn"]["auc"] for cn, tk, _ in c_specs]
    gl = [d40["llama32_3b_inst"]["contrasts"][cn]["tests"][tk]["geom_min_pn"]["auc"] for cn, tk, _ in c_specs]
    pm7 = [d40["qwen7b_inst"]["contrasts"][cn]["tests"][tk]["beh_p_mixed"]["auc"] for cn, tk, _ in c_specs]
    ax.bar(x - w, g7, w, label="Zero-Shot Geom min(p,n) AUC (Qwen7B)", color="#4C78A8", edgecolor="white")
    ax.bar(x, gl, w, label="Zero-Shot Geom min(p,n) AUC (Llama3.2)", color="#F58518", edgecolor="white")
    ax.bar(x + w, pm7, w, label="Spontaneous P(mixed) AUC (Qwen7B)", color="#2CA02C", edgecolor="white")
    ax.axhline(0.5, color="gray", ls=":", lw=1.0, label="Chance (0.50)")
    for xi, (v1, v2, v3) in enumerate(zip(g7, gl, pm7)):
        ax.text(xi - w, v1 + 0.015, f"{v1:.2f}", ha="center", va="bottom", fontsize=6.1, fontweight="bold")
        ax.text(xi + w, v3 + 0.015, f"{v3:.2f}", ha="center", va="bottom", fontsize=6.1, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, _, l in c_specs], fontsize=7.0)
    ax.set_ylim(0.35, 1.15)
    ax.set_ylabel("ROC-AUC (Zero-Shot From 42 Artificial Set-A Texts)")
    ax.set_title("A. 5 Independent Theoretical Contrasts (Zero Training Exposure):\nC1/C4/C5=1.00; C2/C3 Need Binding Beyond Pure min(p,n)!")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", loc="lower left", fontsize=6.1)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Contrast 5 — Implicit Zero-Emotion-Word Quartet Across ALL 3 Families!
    ax = axes[1]
    xb = np.arange(len(m3))
    wb = 0.20
    c5_gmix = [d40[k]["contrasts"]["C5_implicit_no_emoword"]["tests"]["imp_mixed_vs_imp_neutral"]["geom_min_pn"]["auc"] for k, _ in m3]
    c5_bmix = [d40[k]["contrasts"]["C5_implicit_no_emoword"]["tests"]["imp_mixed_vs_imp_neutral"]["beh_min_pn"]["auc"] for k, _ in m3]
    c5_gpol = [d40[k]["contrasts"]["C5_implicit_no_emoword"]["tests"]["imp_pure_pos_vs_imp_pure_neg"]["geom_dV"]["auc"] for k, _ in m3]
    c5_bpol = [d40[k]["contrasts"]["C5_implicit_no_emoword"]["tests"]["imp_pure_pos_vs_imp_pure_neg"]["beh_v"]["auc"] for k, _ in m3]
    ax.bar(xb - 1.5 * wb, c5_gmix, wb, label="Zero-Shot Geom: ImpMix vs ImpNeu", color="#4C78A8", edgecolor="white")
    ax.bar(xb - 0.5 * wb, c5_bmix, wb, label="Behavioral min(P,N): ImpMix vs ImpNeu", color="#9ECAE1", edgecolor="#4C78A8", lw=0.7)
    ax.bar(xb + 0.5 * wb, c5_gpol, wb, label="Zero-Shot Geom dV: ImpPos vs ImpNeg", color="#E45756", edgecolor="white")
    ax.bar(xb + 1.5 * wb, c5_bpol, wb, label="Behavioral V: ImpPos vs ImpNeg", color="#FFBE7D", edgecolor="#E45756", lw=0.7)
    for xi in range(len(m3)):
        for off, val in [(-1.5 * wb, c5_gmix[xi]), (-0.5 * wb, c5_bmix[xi]), (0.5 * wb, c5_gpol[xi]), (1.5 * wb, c5_bpol[xi])]:
            ax.text(xi + off, val + 0.012, f"{val:.2f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold")
    ax.set_xticks(xb)
    ax.set_xticklabels([l for _, l in m3], fontsize=8.0)
    ax.set_ylim(0.50, 1.15)
    ax.set_ylabel("Zero-Shot ROC-AUC (0 Emotion Words Permitted!)")
    ax.set_title("B. Implicit Pragmatic Affect (0 Forbidden Emotion Words):\n0.94–1.00 Zero-Shot AUC Proves Semantic Understanding, Not Lexicon!")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", loc="lower right", fontsize=6.1)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Synthetic Set-A (42 Texts) -> Real-World Per-Rater GoEmotions (491 Reddit Texts) Zero-Shot Transfer!
    ax = axes[2]
    mw_specs = [
        ("Syn2Nat_minPN: 2+RaterCoex > Neutral", "2+Rater Coex\n> Neutral"),
        ("Syn2Nat_minPN: 2+RaterCoex > Disagree", "2+Rater Coex\n> Disagree"),
        ("Syn2Nat_dV: PurePos > PureNeg", "PurePos > PureNeg\n(dV Axis)"),
    ]
    xc = np.arange(len(mw_specs))
    wc = 0.25
    a7 = [d40["qwen7b_inst"]["synthetic_to_natural_goemotions"]["mann_whitney"][k]["auc"] for k, _ in mw_specs]
    al = [d40["llama32_3b_inst"]["synthetic_to_natural_goemotions"]["mann_whitney"][k]["auc"] for k, _ in mw_specs]
    ag = [d40["gemma2_2b_inst"]["synthetic_to_natural_goemotions"]["mann_whitney"][k]["auc"] for k, _ in mw_specs]
    ax.bar(xc - wc, a7, wc, label="Qwen2.5-7B-Inst (p=0.0038 on Dis)", color="#4C78A8", edgecolor="white")
    ax.bar(xc, al, wc, label="Llama-3.2-3B-Inst (p=0.10 on Dis)", color="#F58518", edgecolor="white")
    ax.bar(xc + wc, ag, wc, label="Gemma-2-2B-it (p=0.021 on Dis)", color="#2CA02C", edgecolor="white")
    ax.axhline(0.5, color="gray", ls=":", lw=1.0)
    for xi, (v1, v2, v3) in enumerate(zip(a7, al, ag)):
        ax.text(xi - wc, v1 + 0.015, f"{v1:.2f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold")
        ax.text(xi, v2 + 0.015, f"{v2:.2f}", ha="center", va="bottom", fontsize=6.4)
        ax.text(xi + wc, v3 + 0.015, f"{v3:.2f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold")
    ax.set_xticks(xc)
    ax.set_xticklabels([l for _, l in mw_specs], fontsize=7.6)
    ax.set_ylim(0.42, 1.06)
    ax.set_ylabel("Zero-Shot Transfer AUC (Synthetic Set-A → Real Reddit)")
    ax.set_title("C. Zero-Shot Synthetic → Real-World GoEmotions Transfer:\n42 Synthetic Texts Separate 2+Rater Coexistence From Disagreement!")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", loc="upper left", fontsize=6.2)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Figure 34 (Exp 40 — Experiment D): Zero-Shot Independent Verification Across 5 Theoretical Contrasts, Implicit Pragmatics, and Real Reddit", fontsize=11.1, fontweight="bold", y=1.03)
    plt.tight_layout()
    save_both(fig, "fig34_independent_diagnostics.png")


if __name__ == "__main__":
    targets = sys.argv[1:] if len(sys.argv) > 1 else ["31", "32", "33", "34"]
    if "31" in targets:
        make_fig31()
    if "32" in targets:
        make_fig32()
    if "33" in targets:
        make_fig33()
    if "34" in targets:
        make_fig34()
