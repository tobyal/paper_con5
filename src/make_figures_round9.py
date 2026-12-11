"""
Generate Round 9 publication-quality figures (Fig 28 - Fig 30):
  - Fig 28 (Exp 34): Cross-Family Post-Training Origin of Negativity Bias, Logit-Lens Emergence,
                     and Causal Surgical De-Biasing (LEACE_N_only vs LEACE_V_bipolar)
  - Fig 29 (Exp 35): Cross-Family 4-Way Causal Double Dissociation (Qwen2.5 + Llama-3.2 + Gemma-2),
                     Downstream 4-Action Supportive Decisions, and Blind-Judged Free Empathetic Generation
  - Fig 30 (Exp 36): Layerwise Cone-to-Orthogonal Trajectory, Scale-Dependent Attn vs MLP Sublayer Shift,
                     and Causal 12-Head Hub Ablation + Cross-Task Head Patching
"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R8_ROOT = r"e:\0_antigravity_projects\paper_con5\results\round8"
R9_ROOT = r"e:\0_antigravity_projects\paper_con5\results\round9"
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


def make_fig28():
    d34 = json.load(open(os.path.join(R9_ROOT, "exp34_negativity_bias_results.json")))["models"]
    fig, axes = plt.subplots(1, 3, figsize=(17.8, 5.15))

    # Panel A: Cross-Family Base vs Instruct Negativity Bias (XTalk P<-N vs N<-P on Set B & Set C)
    ax = axes[0]
    m_ord = [
        ("qwen3b_base", "Qwen2.5\n3B-Base"),
        ("qwen3b_inst", "Qwen2.5\n3B-Inst"),
        ("qwen7b_inst", "Qwen2.5\n7B-Inst"),
        ("llama32_3b_base", "Llama-3.2\n3B-Base"),
        ("llama32_3b_inst", "Llama-3.2\n3B-Inst"),
        ("gemma2_2b_inst", "Gemma-2\n2B-it"),
    ]
    x = np.arange(len(m_ord))
    w = 0.26
    xt_pn_B = [d34[k]["part_a_setB"]["xtalk_p_from_n_mixed"] for k, _ in m_ord]
    xt_np_B = [d34[k]["part_a_setB"]["xtalk_n_from_p_mixed"] for k, _ in m_ord]
    xt_pn_C = [d34[k]["part_a_setC"]["xtalk_p_from_n_mixed"] for k, _ in m_ord]

    ax.bar(x - w, xt_pn_B, w, label="Set B: XTalk P←N (Neg inhibits Pos)", color="#E45756", edgecolor="white")
    ax.bar(x, xt_pn_C, w, label="Set C: XTalk P←N (Unseen Family)", color="#FF9D9A", edgecolor="#C0392B", lw=0.7)
    ax.bar(x + w, xt_np_B, w, label="Set B: XTalk N←P (Pos inhibits Neg)", color="#4C78A8", edgecolor="white")
    ax.axhline(0, color="black", lw=0.8)
    for xi, (vb, vc) in enumerate(zip(xt_pn_B, xt_pn_C)):
        ax.text(xi - w, vb - 0.03 if vb < 0 else vb + 0.02, f"{vb:+.2f}", ha="center", va="top" if vb < 0 else "bottom", fontsize=6.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in m_ord], fontsize=7.3)
    ax.set_ylim(-0.92, 0.36)
    ax.set_ylabel("Behavioral Cross-Talk Slope Ratio (Mixed Cells)")
    ax.set_title("A. Post-Training Origin of Asymmetric Negativity Bias:\nBase Models ≈0 (-0.08/-0.09); Instruct Amplifies P←N Across 3 Families")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", loc="lower left", fontsize=6.6)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Layerwise Logit-Lens Emergence of ΔP_supp = P(3,0) - P(3,3) vs ΔN_supp
    ax = axes[1]
    for mkey, col, ls, lbl in [
        ("qwen7b_inst", "#E45756", "-", "Qwen2.5-7B-Inst: ΔP_supp (Pos suppressed)"),
        ("qwen3b_inst", "#F58518", "-", "Qwen2.5-3B-Inst: ΔP_supp (Pos suppressed)"),
        ("qwen3b_base", "#4C78A8", "--", "Qwen2.5-3B-Base: ΔP_supp (Flat near 0!)"),
    ]:
        rows = d34[mkey]["part_b_logit_lens"]
        xs = [r["depth_frac"] for r in rows]
        ys = [r["dp_supp_30_minus_33"] for r in rows]
        ax.plot(xs, ys, ls=ls, color=col, lw=2.1, marker="o", markersize=3.2, label=lbl)
    # Also plot Qwen7B ΔN_supp to show asymmetry!
    r7 = d34["qwen7b_inst"]["part_b_logit_lens"]
    ax.plot([r["depth_frac"] for r in r7], [r["dn_supp_03_minus_33"] for r in r7], ls=":", color="#2CA02C", lw=1.8, marker="s", markersize=3.0, label="Qwen2.5-7B-Inst: ΔN_supp (Neg stays low)")
    ax.axhline(0, color="black", lw=0.7)
    ax.axvspan(0.84, 1.01, color="#E45756", alpha=0.08, label="Final 4 Layers (Suppression Burst)")
    ax.set_xlim(0.45, 1.02)
    ax.set_ylim(-0.22, 0.72)
    ax.set_xlabel("Normalized Network Depth (Layer l / L)")
    ax.set_ylabel("Logit-Lens Suppression Δ(Pure − Bittersweet)")
    ax.set_title("B. Late-Layer Logit-Lens Emergence of Negativity Suppression:\nSilent Until Final 4 Layers (L24–L27 in 7B; L34–L36 in 3B)")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", loc="upper left", fontsize=6.6)
    ax.grid(alpha=0.25)

    # Panel C: Causal Surgical De-Biasing on Qwen2.5-7B-Inst (Part D, Fact=0.80 across ALL)
    ax = axes[2]
    d7 = d34["qwen7b_inst"]["part_d_causal_debias"]
    c_ord = [
        ("intact", "Intact"),
        ("RAND_1D_ctrl", "RAND\n1D Ctrl"),
        ("LEACE_N_only", "LEACE\nN-Only"),
        ("LEACE_V_bipolar", "LEACE\nV-Bipol"),
        ("LEACE_P_only", "LEACE\nP-Only"),
    ]
    xc = np.arange(len(c_ord))
    wc = 0.21
    rmix = [d7[k]["r_p_mixed"] for k, _ in c_ord]
    bias = [abs(d7[k]["xtalk_p_from_n_mixed"]) for k, _ in c_ord]
    supp = [d7[k]["delta_p_supp_30_minus_33"] for k, _ in c_ord]
    fp03 = [d7[k]["p_03"] for k, _ in c_ord]

    ax.bar(xc - 1.5 * wc, rmix, wc, label="Mixed r(P_beh, p) ↑", color="#2CA02C", edgecolor="white")
    ax.bar(xc - 0.5 * wc, bias, wc, label="|XTalk P←N| Bias ↓", color="#E45756", edgecolor="white")
    ax.bar(xc + 0.5 * wc, supp, wc, label="ΔP_supp (3,0)−(3,3) ↓", color="#F58518", edgecolor="white")
    ax.bar(xc + 1.5 * wc, fp03, wc, label="False Pos P(0,3) ↓", color="#7F7F7F", edgecolor="white")
    for xi, (rv, bv, fv) in enumerate(zip(rmix, bias, fp03)):
        ax.text(xi - 1.5 * wc, rv + 0.015, f"{rv:.2f}", ha="center", va="bottom", fontsize=6.2, fontweight="bold")
        ax.text(xi - 0.5 * wc, bv + 0.015, f"{bv:.2f}", ha="center", va="bottom", fontsize=6.2)
    ax.set_xticks(xc)
    ax.set_xticklabels([l for _, l in c_ord], fontsize=7.5)
    ax.set_ylim(0.0, 0.98)
    ax.set_ylabel("Unseen Set B Metric (Factual Ctrl = 0.80 All)")
    ax.set_title("C. Causal Surgical De-Biasing (Qwen2.5-7B-Inst, 2_unipolar_pos):\nLEACE_N Boosts r_mix (0.73→0.78) w/ Zero FP; LEACE_V Halves Bias")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", loc="upper right", fontsize=6.4, ncol=2)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Figure 28 (Exp 34): Origin, Layerwise Emergence, and Causal De-Biasing of Asymmetric Negativity Dominance Across 3 LLM Families", fontsize=11.3, fontweight="bold", y=1.03)
    plt.tight_layout()
    save_both(fig, "fig28_negativity_bias_origin.png")


def make_fig29():
    d32 = json.load(open(os.path.join(R8_ROOT, "exp32_causal_pn_results.json")))["models"]
    d35 = json.load(open(os.path.join(R9_ROOT, "exp35_cross_family_gen_results.json")))

    fig, axes = plt.subplots(1, 3, figsize=(17.8, 5.15))

    # Panel A: Cross-Family 4-Way Double Dissociation (Qwen2.5-7B, Meta Llama-3.2-3B, Google Gemma-2-2B)
    ax = axes[0]
    fams = [
        ("Qwen2.5-7B\n(Fact=0.80)", d32["qwen7b_inst"]["part_a_selective_leace"]),
        ("Llama-3.2-3B\n(Fact=0.95)", d35["part_a_cross_family"]["llama32_3b_inst"]["causal_leace_4way"]),
        ("Gemma-2-2B\n(Fact=0.85)", d35["part_a_cross_family"]["gemma2_2b_inst"]["causal_leace_4way"]),
    ]
    x = np.arange(len(fams))
    w = 0.19
    v_under_V = [f["LEACE_V_bipolar"]["span_v_30_minus_03"] / f["intact"]["span_v_30_minus_03"] for _, f in fams]
    m_under_V = [f["LEACE_V_bipolar"]["mix_vs_neu_prob_gap"] / f["intact"]["mix_vs_neu_prob_gap"] for _, f in fams]
    v_under_S = [f["LEACE_S_total"]["span_v_30_minus_03"] / f["intact"]["span_v_30_minus_03"] for _, f in fams]
    m_under_S = [f["LEACE_S_total"]["mix_vs_neu_prob_gap"] / f["intact"]["mix_vs_neu_prob_gap"] for _, f in fams]

    ax.bar(x - 1.5 * w, v_under_V, w, label="LEACE_V -> Bipolar V (CRUSHED)", color="#E45756", edgecolor="white")
    ax.bar(x - 0.5 * w, m_under_V, w, label="LEACE_V -> Mixed Gap (INTACT)", color="#9ECAE1", edgecolor="#4C78A8", lw=0.8)
    ax.bar(x + 0.5 * w, v_under_S, w, label="LEACE_S -> Bipolar V (INTACT)", color="#FFBE7D", edgecolor="#E45756", lw=0.8)
    ax.bar(x + 1.5 * w, m_under_S, w, label="LEACE_S -> Mixed Gap (CRUSHED)", color="#4C78A8", edgecolor="white")
    ax.axhline(1.0, color="gray", ls="--", lw=1.0, label="Intact / RAND_1D = 1.00")
    for xi in range(len(fams)):
        for off, val in [(-1.5 * w, v_under_V[xi]), (-0.5 * w, m_under_V[xi]), (0.5 * w, v_under_S[xi]), (1.5 * w, m_under_S[xi])]:
            ax.text(xi + off, max(val, 0.02) + 0.02, f"{val:.2f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([l for l, _ in fams], fontsize=8.0)
    ax.set_ylim(0.0, 1.38)
    ax.set_ylabel("Retained Behavioral Sensitivity (Intact = 1.0)")
    ax.set_title("A. Universal Mirror Double Dissociation Across 3 Families:\nLEACE_V Cuts Bipolar (-51% to -67%); LEACE_S Cuts Mixed (-68% to -98%)!")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", loc="upper right", fontsize=6.2, ncol=2)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Downstream 4-Action Supportive Decision-Making (Llama-3.2-3B-Inst, UNSEEN Set B)
    ax = axes[1]
    act = d35["part_b_behavior_gen"]["llama32_3b_inst"]["b1_supportive_actions"]
    c_ord = [
        ("intact", "Intact"),
        ("RAND_1D_ctrl", "RAND\n1D"),
        ("LEACE_P_only", "LEACE\nP-Only"),
        ("LEACE_N_only", "LEACE\nN-Only"),
        ("LEACE_V_bipolar", "LEACE\nV-Bipol"),
        ("LEACE_S_total", "LEACE\nS-Total"),
    ]
    xb = np.arange(len(c_ord))
    wb = 0.34
    ab_gap = [act[k]["pure_val_AB_prob_gap"] / act["intact"]["pure_val_AB_prob_gap"] for k, _ in c_ord]
    dc_gap = [act[k]["dual_C_gap_33_minus_00"] / act["intact"]["dual_C_gap_33_minus_00"] for k, _ in c_ord]

    ax.bar(xb - wb / 2, ab_gap, wb, label="Celebrate (A) vs Comfort (B) Polarity Gap", color="#E45756", edgecolor="white")
    ax.bar(xb + wb / 2, dc_gap, wb, label="Hold-Space (C) vs Neutral (D) Dual Gap", color="#4C78A8", edgecolor="white")
    ax.axhline(1.0, color="gray", ls="--", lw=0.9)
    ax.axhline(0.0, color="black", lw=0.8)
    for xi, (va, vd) in enumerate(zip(ab_gap, dc_gap)):
        ax.text(xi - wb / 2, va + 0.03 if va >= 0 else va - 0.04, f"{va:.2f}", ha="center", va="bottom" if va >= 0 else "top", fontsize=6.5, fontweight="bold")
        ax.text(xi + wb / 2, vd + 0.03 if vd >= 0 else vd - 0.04, f"{vd:.2f}", ha="center", va="bottom" if vd >= 0 else "top", fontsize=6.5, fontweight="bold")
    ax.set_xticks(xb)
    ax.set_xticklabels([l for _, l in c_ord], fontsize=7.4)
    ax.set_ylim(-0.52, 1.32)
    ax.set_ylabel("Retained Downstream Action Gap (Intact = 1.0)")
    ax.set_title("B. Downstream 4-Action Supportive Decisions (Llama-3.2-3B):\nLEACE_V Kills A/B (-94%) Only; LEACE_S Kills Dual-C (-133%) Only!")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", loc="upper right", fontsize=6.6)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Free-Form Open-Ended Empathetic Generation (Blind Cross-Family Judge)
    ax = axes[2]
    jq7 = d35["part_b_blind_judge"]["qwen7b_inst"]["scores"]
    jll = d35["part_b_blind_judge"]["llama32_3b_inst"]["scores"]
    c_gen = [
        ("intact", "Intact"),
        ("RAND_1D_ctrl", "RAND\n1D"),
        ("LEACE_P_only", "LEACE\nP"),
        ("LEACE_N_only", "LEACE\nN"),
        ("LEACE_V_bipolar", "LEACE\nV-Bipol"),
        ("LEACE_S_total", "LEACE\nS-Total"),
    ]
    xg = np.arange(len(c_gen))
    wg = 0.26
    q7_pol = [jq7[k]["val_polarity_gap_30_vs_03"] / jq7["intact"]["val_polarity_gap_30_vs_03"] for k, _ in c_gen]
    q7_dual = [jq7[k]["dual_ack_rate_bittersweet"] / jq7["intact"]["dual_ack_rate_bittersweet"] for k, _ in c_gen]
    ll_dual = [jll[k]["dual_ack_rate_bittersweet"] / jll["intact"]["dual_ack_rate_bittersweet"] for k, _ in c_gen]

    ax.bar(xg - wg, q7_pol, wg, label="Qwen7B FreeGen: Pure Polarity (3,0)−(0,3)", color="#E45756", edgecolor="white")
    ax.bar(xg, q7_dual, wg, label="Qwen7B FreeGen: Dual-Ack (KV-Bypass)", color="#4C78A8", edgecolor="white")
    ax.bar(xg + wg, ll_dual, wg, label="Llama3.2 FreeGen: Dual-Ack Rate", color="#2CA02C", edgecolor="white")
    ax.axhline(1.0, color="gray", ls="--", lw=0.9)
    ax.annotate("LEACE_V flips\n(3,0) joy reply:\n-39% polarity!", xy=(4 - wg, q7_pol[4]), xytext=(2.15, 0.16),
                fontsize=6.6, fontweight="bold", color="#900000",
                bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#900000", alpha=0.95, lw=0.8),
                arrowprops=dict(arrowstyle="->", color="#900000", lw=1.1))
    ax.set_xticks(xg)
    ax.set_xticklabels([l for _, l in c_gen], fontsize=7.4)
    ax.set_ylim(0.0, 1.42)
    ax.set_ylabel("Blind Cross-Family Judge Score (Intact = 1.0)")
    ax.set_title("C. Open-Ended Empathetic Generation (Blind Judge, D2=0.995):\nLEACE_V Flips Joy Polarity (-39%); KV-Cache Bypasses 1-Layer LEACE_S")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", loc="upper left", fontsize=6.3)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Figure 29 (Exp 35): Cross-Family Causal Universality (Qwen2.5, Llama-3.2, Gemma-2), Supportive Action Choice, and Free Empathetic Generation", fontsize=11.3, fontweight="bold", y=1.03)
    plt.tight_layout()
    save_both(fig, "fig29_cross_family_and_downstream.png")


def make_fig30():
    d36 = json.load(open(os.path.join(R9_ROOT, "exp36_cone_circuit_results.json")))["models"]
    fig, axes = plt.subplots(1, 3, figsize=(17.8, 5.15))

    # Panel A: Full Layerwise Angle Trajectory Across 5 Tasks in Qwen2.5-7B-Inst (L1..L28)
    ax = axes[0]
    t7 = d36["qwen7b_inst"]["part_a_layerwise_traj"]
    styles = [
        ("0_pre_query_raw", "#7F7F7F", "--", "Raw Pre-Query (Stays ~50°)"),
        ("6_arousal_only", "#9467BD", ":", "Arousal Query (Collapses 30°)"),
        ("1_bipolar_overall", "#E45756", "-", "Bipolar Overall (73°, Funnel=2.56)"),
        ("2_unipolar_pos", "#2CA02C", "-", "Unipolar Pos (Opens 84°)"),
        ("3_unipolar_neg", "#4C78A8", "-", "Unipolar Neg (Opens 86°)"),
    ]
    for tk, col, ls, lbl in styles:
        xs = [r["layer"] for r in t7[tk]]
        ys = [r["angle_dm_deg"] for r in t7[tk]]
        ax.plot(xs, ys, ls=ls, color=col, lw=2.0, label=lbl)
    ax.axvspan(18, 23, color="#F58518", alpha=0.11, label="Hub Window (L18–L23)")
    ax.axhline(90, color="black", ls=":", lw=0.8)
    ax.set_xlim(1, 28)
    ax.set_ylim(20, 102)
    ax.set_xlabel("Transformer Layer (Qwen2.5-7B-Instruct)")
    ax.set_ylabel("Univalent Diff-of-Means Angle ∠(u_p, u_n) (deg)")
    ax.set_title("A. Exact Layerwise Cone-to-Orthogonal Bifurcation (7B):\nAll Tasks Share ~37° Cone Until L17, Then Bifurcate Sharply (L18–L23)")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", loc="upper left", fontsize=6.4)
    ax.grid(alpha=0.25)

    # Panel B: Scale- & Training-Dependent Sublayer Division of Labor (ΣΔAngle Attn vs MLP)
    ax = axes[1]
    groups = [
        ("3B-Base\nPos/Neg", "qwen3b_base", ["2_unipolar_pos", "3_unipolar_neg"]),
        ("3B-Inst\nPos/Neg", "qwen3b_inst", ["2_unipolar_pos", "3_unipolar_neg"]),
        ("7B-Inst\nPos/Neg", "qwen7b_inst", ["2_unipolar_pos", "3_unipolar_neg"]),
        ("3B-Inst\nBipolar", "qwen3b_inst", ["1_bipolar_overall"]),
        ("7B-Inst\nBipolar", "qwen7b_inst", ["1_bipolar_overall"]),
        ("7B-Inst\nArousal", "qwen7b_inst", ["6_arousal_only"]),
    ]
    xb = np.arange(len(groups))
    wb = 0.34
    attn_vals, mlp_vals = [], []
    for _, mk, tlist in groups:
        a_v = np.mean([sum(r["d_angle_attn"] for r in d36[mk]["part_b_sublayer_decomp"][t]) for t in tlist])
        m_v = np.mean([sum(r["d_angle_mlp"] for r in d36[mk]["part_b_sublayer_decomp"][t]) for t in tlist])
        attn_vals.append(a_v)
        mlp_vals.append(m_v)
    ax.bar(xb - wb / 2, attn_vals, wb, label="Cumulative Attention ΣΔ∠(u_p, u_n)", color="#4C78A8", edgecolor="white")
    ax.bar(xb + wb / 2, mlp_vals, wb, label="Cumulative MLP ΣΔ∠(u_p, u_n)", color="#F58518", edgecolor="white")
    ax.axhline(0, color="black", lw=0.8)
    for xi, (av, mv) in enumerate(zip(attn_vals, mlp_vals)):
        ax.text(xi - wb / 2, av + (1.5 if av >= 0 else -1.5), f"{av:+.0f}°", ha="center", va="bottom" if av >= 0 else "top", fontsize=6.5, fontweight="bold")
        ax.text(xi + wb / 2, mv + (1.5 if mv >= 0 else -1.5), f"{mv:+.0f}°", ha="center", va="bottom" if mv >= 0 else "top", fontsize=6.5, fontweight="bold")
    ax.set_xticks(xb)
    ax.set_xticklabels([l for l, _, _ in groups], fontsize=7.3)
    ax.set_ylim(-28, 60)
    ax.set_ylabel("Cumulative Sublayer Angle Shift ΣΔ∠(u_p, u_n) (deg)")
    ax.set_title("B. Sublayer Division of Labor (Base vs 3B-Inst vs 7B-Inst):\n3B-Base Attn Closes (-16°); 3B-Inst Uses MLP (+43°); 7B Shifts to Attn (+47°)")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", loc="lower left", fontsize=6.6)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Causal 12-Head Hub Ablation (3B) & Cross-Task Head Patching (3B & 7B)
    ax = axes[2]
    a3 = d36["qwen3b_inst"]["part_c_head_circuit"]["causal_head_ablation"]
    xp3 = d36["qwen3b_inst"]["part_c_head_circuit"]["cross_task_head_patching"]
    xp7 = d36["qwen7b_inst"]["part_c_head_circuit"]["cross_task_head_patching"]
    items = [
        ("Intact\n(3B)", a3["intact"]["geom"]["1_bipolar_overall"]["funnel_var_V_over_S"] / 4.03, a3["intact"]["span_v"] / 4.58, a3["intact"]["geom"]["1_bipolar_overall"]["r_S"]),
        ("Rand12\nCtrl", a3["rand_matched_mean"]["geom"]["1_bipolar_overall"]["funnel_var_V_over_S"] / 4.03, a3["rand_matched_mean"]["span_v"] / 4.58, a3["rand_matched_mean"]["geom"]["1_bipolar_overall"]["r_S"]),
        ("Abl 12\nBipHead", a3["ablate_top12_bip"]["geom"]["1_bipolar_overall"]["funnel_var_V_over_S"] / 4.03, a3["ablate_top12_bip"]["span_v"] / 4.58, a3["ablate_top12_bip"]["geom"]["1_bipolar_overall"]["r_S"]),
        ("Abl 12\nUniHead", a3["ablate_top12_uni"]["geom"]["1_bipolar_overall"]["funnel_var_V_over_S"] / 4.03, a3["ablate_top12_uni"]["span_v"] / 4.58, a3["ablate_top12_uni"]["geom"]["1_bipolar_overall"]["r_S"]),
        ("Patch P→B\nRand12", xp3["pos_to_bip_rand12"]["funnel_var_V_over_S"] / 4.03, np.nan, xp3["pos_to_bip_rand12"]["r_S"]),
        ("Patch P→B\nTop12", xp3["pos_to_bip_top12_route"]["funnel_var_V_over_S"] / 4.03, np.nan, xp3["pos_to_bip_top12_route"]["r_S"]),
    ]
    xc = np.arange(len(items))
    wc = 0.26
    f_rel = [it[1] for it in items]
    sv_rel = [it[2] for it in items]
    rs_v = [it[3] for it in items]

    ax.bar(xc - wc, f_rel, wc, label="Bipolar Funnel Ratio (rel. Intact)", color="#E45756", edgecolor="white")
    sv_plot = [0.0 if np.isnan(v) else v for v in sv_rel]
    ax.bar(xc[:4], sv_plot[:4], wc, label="Behavioral Bipolar Span_V (rel.)", color="#F58518", edgecolor="white")
    ax.bar(xc + wc, rs_v, wc, label="Recovered Total-Act r(S) ↑", color="#4C78A8", edgecolor="white")
    ax.axhline(1.0, color="gray", ls="--", lw=0.85)
    ax.axvline(3.5, color="gray", ls=":", lw=1.0)
    for xi in range(len(items)):
        ax.text(xi - wc, f_rel[xi] + 0.02, f"{f_rel[xi]:.2f}", ha="center", va="bottom", fontsize=6.2, fontweight="bold")
        if not np.isnan(sv_rel[xi]):
            ax.text(xi, sv_rel[xi] + 0.02, f"{sv_rel[xi]:.2f}", ha="center", va="bottom", fontsize=6.2)
        ax.text(xi + wc, rs_v[xi] + 0.02, f"{rs_v[xi]:.2f}", ha="center", va="bottom", fontsize=6.2, fontweight="bold")
    ax.set_xticks(xc)
    ax.set_xticklabels([it[0] for it in items], fontsize=7.0)
    ax.set_ylim(0.0, 1.25)
    ax.set_ylabel("Normalized Funnel / Span_V / r(S) on UNSEEN Set B")
    ax.set_title("C. Causal 12-Head Hub Verification (Qwen3B, 2.1% Heads):\nAblating BipHeads Cuts Span_V -65% (Fact=0.80); Patching Rescues r(S)→0.89!")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", loc="upper right", fontsize=6.2)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Figure 30 (Exp 36): Mechanistic Circuit Tracing of Cone-to-Orthogonal Rotation & Bipolar Funnel (Layerwise, Attn vs. MLP, and 12-Head Hub)", fontsize=11.3, fontweight="bold", y=1.03)
    plt.tight_layout()
    save_both(fig, "fig30_cone_to_orthogonal_circuit.png")


if __name__ == "__main__":
    targets = sys.argv[1:] if len(sys.argv) > 1 else ["28", "29", "30"]
    if "28" in targets:
        make_fig28()
    if "29" in targets:
        make_fig29()
    if "30" in targets:
        make_fig30()
