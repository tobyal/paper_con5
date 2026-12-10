"""
Generate Round-3 publication-grade figures (Fig 5, Fig 6, Fig 7, Fig 8):
  - Fig 5: Exp 09 (Circuit Localization: Qwen2.5-3B Attn vs MLP layerwise & causal ablation +
           Cross-Architecture Spectral Routing: Mamba-1.4B SSM vs SmolLM2-1.7B vs Qwen2.5-3B)
  - Fig 6: Exp 10 & 10b (Causal Asymmetry Decomposition + SVF vs Static Steering +
           Primal-Dual Trade-off: Flip Rate vs Circumplex Transfer CD-r)
  - Fig 7: Exp 11 (Multi-Vector, Non-Negative Sparse Basis & Factorized Dual-Channel
           representations on single-label Emolit-12 + 420 real GoEmotions dual-emotion pairs)
  - Fig 8: Exp 12 (Cross-Domain Generalization: Schwartz 20-Values Dual-Geometry Pareto +
           Base vs Instruct Emotion vs Value Geometry + PDTB Discourse Simplex Spectral Routing)
"""
import json
import os
import shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = r"e:\0_antigravity_projects\paper_con5\results\round3"
OUT_LOCAL = r"e:\0_antigravity_projects\paper_con5\results\figures"
OUT_ART = r"C:\Users\tobyal\.gemini\antigravity\brain\bc98c0a7-5076-4271-94aa-3662478258a8"
os.makedirs(OUT_LOCAL, exist_ok=True)

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "figure.dpi": 200,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def save_both(fig, fname):
    p1 = os.path.join(OUT_LOCAL, fname)
    p2 = os.path.join(OUT_ART, fname)
    fig.savefig(p1, dpi=220, bbox_inches="tight", facecolor="white")
    shutil.copyfile(p1, p2)
    plt.close(fig)
    print(f"Saved {fname} -> local & artifact dir")


def make_fig6():
    b34 = json.load(open(os.path.join(ROOT, "exp10", "base_L34.json")))
    i34 = json.load(open(os.path.join(ROOT, "exp10", "inst_L34.json")))
    i30 = json.load(open(os.path.join(ROOT, "exp10", "inst_L30.json")))
    pd10b = json.load(open(os.path.join(ROOT, "exp10", "exp10b_primal_dual_control.json")))

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))

    # Panel A: Asymmetry Decomposition across 7 stages
    ax = axes[0]
    stages = [
        ("T_logp (post-softmax)", "Post-Softmax\n(log P)"),
        ("T_logit_raw (pre-smax)", "Pre-Softmax\n(Raw Logit)"),
        ("T_logit_rel12", "12-Emo\nCentered"),
        ("T_logit_normeq", "Norm-Eq\n||W_U||=1"),
        ("T_double_centered", "Double-\nCentered"),
        ("T_direct_W_U_raw", "Direct Linear\nV·W_U^T"),
    ]
    x = np.arange(len(stages))
    w = 0.26
    vb = [b34["asymmetry_decomposition"][k]["asym"] for k, _ in stages]
    vi = [i34["asymmetry_decomposition"][k]["asym"] for k, _ in stages]
    v30 = [i30["asymmetry_decomposition"][k]["asym"] for k, _ in stages]
    ax.bar(x - w, vb, w, label="Base L34", color="#4C78A8", edgecolor="white")
    ax.bar(x, vi, w, label="Instruct L34", color="#E45756", edgecolor="white")
    ax.bar(x + w, v30, w, label="Instruct L30", color="#F58518", edgecolor="white")
    for xi, yv in zip(x, vi):
        ax.text(xi, yv + 0.015, f"{yv:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#B22222")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in stages], fontsize=7.8)
    ax.set_ylabel("Asymmetry Index  ||T_asym|| / ||T_sym||")
    ax.set_ylim(0, 1.0)
    ax.set_title("A. Causal Asymmetry Persists Pre-Softmax &\nPeaks in Direct Readout V·W_U^T (r = 0.925)")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Context-Dependent SVF Flip Rate by Starting-Target Angular Distance (Instruct L34 & L30)
    ax = axes[1]
    groups = ["adj_30_60", "orth_90_120", "opp_150_180"]
    glbls = ["Adjacent\n(30°–60°)", "Orthogonal\n(90°–120°)", "Opposite\n(150°–180°)"]
    xg = np.arange(len(groups))
    w2 = 0.25
    # Extract from svf_comparison
    svf_i34 = i34["svf_comparison"]
    y_stat = [svf_i34["static_global"][g]["flip_rate"] for g in groups]
    y_loc = [svf_i34["local_diff"][g]["flip_rate"] for g in groups]
    y_grad = [svf_i34["svf_grad"][g]["flip_rate"] for g in groups]
    y_grad30 = [i30["svf_comparison"]["svf_grad"][g]["flip_rate"] for g in groups]

    ax.bar(xg - w2, y_stat, w2, label="Static Global (v_t, L34)", color="#72B7B2", edgecolor="white")
    ax.bar(xg, y_loc, w2, label="Local Diff (μ_t − μ_c, L34)", color="#4C78A8", edgecolor="white")
    ax.bar(xg + w2, y_grad, w2, label="SVF Gradient (∇logP, L34)", color="#E45756", edgecolor="white")
    ax.plot(xg + w2, y_grad30, "o--", color="#F58518", linewidth=1.8, markersize=6, label="SVF Gradient (L30)")
    for i_g in range(len(groups)):
        ax.text(xg[i_g] - w2, y_stat[i_g] + 0.02, f"{y_stat[i_g]:.2f}", ha="center", fontsize=8)
        ax.text(xg[i_g], y_loc[i_g] + 0.02, f"{y_loc[i_g]:.2f}", ha="center", fontsize=8)
        ax.text(xg[i_g] + w2, y_grad[i_g] + 0.02, f"{y_grad[i_g]:.2f}", ha="center", fontsize=8, fontweight="bold", color="#B22222")
    ax.set_xticks(xg)
    ax.set_xticklabels(glbls)
    ax.set_ylabel("Top-1 Emotion Flip Rate (132 Context→Target Pairs)")
    ax.set_ylim(0, 1.15)
    ax.set_title("B. Steering Across 12 Emotional Contexts:\nSVF Hits 100% Even on Opposite Contexts")
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(0.0, 0.58), fontsize=7.8)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Exp 10b Primal-Dual Geometric Trade-off (Surgical Flip Rate vs Circumplex Transfer CD-r)
    ax = axes[2]
    method_meta = [
        ("static_diff_mean", "Primal Diff-Mean\n(v_t)", "#4C78A8", "o"),
        ("whitened_lda", "Whitened LDA\n(Σ⁻¹v_t)", "#999999", "x"),
        ("probe_weight", "Probe Weight\n(w_LR)", "#B279A2", "s"),
        ("unembed_row", "Static Dual\n(W_U[t])", "#54A24B", "D"),
        ("mean_svf_grad", "Mean SVF Grad\n(E_c[∇logP])", "#F58518", "^"),
        ("exact_local_svf", "Exact Local SVF\n(∇logP(t|h_c))", "#E45756", "*"),
    ]
    for cfg_key, alpha_v, lbl_suf, sz_mul in [("qwen25_3b_inst_L34", 1.0, "Inst L34", 1.0), ("qwen25_3b_base_L34", 0.45, "Base L34", 0.7)]:
        d = pd10b[cfg_key]
        for mk, mlbl, col, mrk in method_meta:
            r = d[mk]
            s = (160 if mrk == "*" else 95) * sz_mul
            ax.scatter(r["flip_all"], r["transfer_cd_r_sym"], c=col, marker=mrk, s=s, alpha=alpha_v,
                       edgecolors="black" if alpha_v > 0.8 else "none", linewidths=0.7, zorder=4)
            if alpha_v > 0.8:
                dx, dy = 0.0, 0.045
                if mk == "unembed_row":
                    dx, dy = -0.32, 0.14
                elif mk == "mean_svf_grad":
                    dx, dy = -0.42, 0.01
                elif mk == "exact_local_svf":
                    dx, dy = -0.34, -0.17
                elif mk == "static_diff_mean":
                    dx, dy = 0.05, -0.04
                elif mk == "whitened_lda":
                    dx, dy = 0.05, 0.01
                elif mk == "probe_weight":
                    dx, dy = 0.05, 0.02
                ax.annotate(f"{mlbl}\n(cos={r['cos_with_grad_ctx']:.2f})",
                            xy=(r["flip_all"], r["transfer_cd_r_sym"]),
                            xytext=(r["flip_all"] + dx, r["transfer_cd_r_sym"] + dy),
                            fontsize=7.3, fontweight="bold" if mk in ("static_diff_mean", "unembed_row", "exact_local_svf") else "normal",
                            arrowprops=dict(arrowstyle="-", color="gray", lw=0.6, alpha=0.6) if abs(dx) > 0.08 else None)

    ax.axhline(0, color="black", lw=0.6, ls="--", alpha=0.4)
    ax.set_xlabel("Surgical Context Flip Rate (All 12 Contexts)")
    ax.set_ylabel("Collateral Circumplex Transfer (sym CD-r)")
    ax.set_xlim(-0.05, 1.12)
    ax.set_ylim(-0.15, 0.88)
    ax.set_title("C. Primal–Dual Trade-off (Solid=Inst, Faded=Base):\nW_U Alone Hits 100% Flip but Erases Circumplex")
    ax.grid(alpha=0.25)

    fig.suptitle("Figure 6 (Exp 10 & 10b): Causal Asymmetry Origin, Steering Vector Fields, and the Primal–Dual Steering Trade-off", fontsize=12.5, fontweight="bold", y=1.03)
    plt.tight_layout()
    save_both(fig, "fig6_asymmetry_and_svf.png")


def make_fig7():
    me5 = json.load(open(os.path.join(ROOT, "exp11", "mE5.json")))
    mxb = json.load(open(os.path.join(ROOT, "exp11", "mxbai.json")))

    order = [
        ("1_Single_SINCERE", "Single\nSINCERE"),
        ("2_Single_CircularCSE", "Single\nCircular"),
        ("3_Single_DualGram025", "Single\nDualGram"),
        ("4_Single_BivarCirc050", "Single\nBivarCone"),
        ("5_NonNeg_SparseBasis", "NonNeg\nSparseBasis"),
        ("6_Factorized_DualChannel", "Factorized\nDualChan"),
        ("7a_MultiSlot2_Circular", "MultiSlot2\nCircular"),
        ("7b_MultiSlot2_Dual035", "MultiSlot2\nDual035"),
    ]
    colors = ["#4C78A8", "#E45756", "#F58518", "#72B7B2", "#2CA02C", "#17BECF", "#D62728", "#9467BD"]

    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.0))

    # Panel A: Single-label Quality (VM vs CD-r scatter, both mE5 & mxbai)
    ax = axes[0]
    for (k, lbl), col in zip(order, colors):
        r1, r2 = me5[k], mxb[k]
        ax.scatter(r1["cd_r"], r1["vm"], c=col, s=110, marker="o", edgecolors="black", lw=0.7, label=lbl.replace("\n", " "))
        ax.scatter(r2["cd_r"], r2["vm"], c=col, s=110, marker="^", edgecolors="black", lw=0.7, alpha=0.85)
        ax.plot([r1["cd_r"], r2["cd_r"]], [r1["vm"], r2["vm"]], color=col, lw=1.0, alpha=0.5)
    ax.set_xlabel("Circumplex Alignment (CD-r)")
    ax.set_ylabel("Single-Label Clustering (V-Measure)")
    ax.set_xlim(-0.42, 0.96)
    ax.set_ylim(0.58, 0.83)
    ax.set_title("A. Single-Label Emolit-12 Performance\n(Circle = mE5-large, Triangle = mxbai-large)")
    ax.legend(frameon=False, fontsize=7.5, loc="lower left", ncol=2)
    ax.grid(alpha=0.25)

    # Panel B: Mixed-Opposite (150-180 deg) Both-in-Top2 & Both-in-Top3 (mE5 vs mxbai)
    ax = axes[1]
    x = np.arange(len(order))
    w = 0.36
    opp_t2_e5 = [me5[k]["mixed"]["opposite_150_180"]["both_in_top2"] for k, _ in order]
    opp_t2_mx = [mxb[k]["mixed"]["opposite_150_180"]["both_in_top2"] for k, _ in order]
    opp_t3_mx = [mxb[k]["mixed"]["opposite_150_180"]["both_in_top3"] for k, _ in order]
    ax.bar(x - w / 2, opp_t2_e5, w, label="mE5 Top-2 (Opp)", color="#4C78A8", edgecolor="white")
    ax.bar(x + w / 2, opp_t2_mx, w, label="mxbai Top-2 (Opp)", color="#2CA02C", edgecolor="white")
    ax.plot(x + w / 2, opp_t3_mx, "D--", color="#1B5E20", markersize=5, lw=1.3, label="mxbai Top-3 (Opp)")
    for i_m, (v1, v2) in enumerate(zip(opp_t2_e5, opp_t2_mx)):
        if v1 < 0.005 and v2 < 0.005:
            ax.text(i_m, 0.012, "0.00", ha="center", fontsize=7.5, color="#B22222", fontweight="bold")
        else:
            ax.text(i_m - w / 2, v1 + 0.01, f"{v1:.2f}", ha="center", fontsize=7.0, rotation=90)
            ax.text(i_m + w / 2, v2 + 0.01, f"{v2:.2f}", ha="center", fontsize=7.0, fontweight="bold" if i_m == 4 else "normal", rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in order], fontsize=7.5)
    ax.set_ylabel("Dual-Emotion Recall Rate (Opposite Pairs, n=42)")
    ax.set_ylim(0, 0.56)
    ax.set_title("B. Real Human Opposite Mixed Emotions:\nNonNeg SparseBasis Doubles SINCERE (0.357 vs 0.238)")
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Spurious Top-1 Error Rate vs Adjacent/Orthogonal Recall (mean across mE5 & mxbai)
    ax = axes[2]
    spur_avg = [0.5 * (me5[k]["mixed"]["opposite_150_180"]["spurious_top1_rate"] + mxb[k]["mixed"]["opposite_150_180"]["spurious_top1_rate"]) for k, _ in order]
    orth_avg = [0.5 * (me5[k]["mixed"]["orthogonal_90_120"]["both_in_top2"] + mxb[k]["mixed"]["orthogonal_90_120"]["both_in_top2"]) for k, _ in order]
    adj_avg = [0.5 * (me5[k]["mixed"]["adjacent_30_60"]["both_in_top2"] + mxb[k]["mixed"]["adjacent_30_60"]["both_in_top2"]) for k, _ in order]

    w3 = 0.26
    ax.bar(x - w3, adj_avg, w3, label="Adj Top-2 (30°–60°)", color="#72B7B2", edgecolor="white")
    ax.bar(x, orth_avg, w3, label="Orth Top-2 (90°–120°)", color="#F58518", edgecolor="white")
    ax.bar(x + w3, spur_avg, w3, label="Opp Spurious Top-1 ↓", color="#E45756", alpha=0.82, edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in order], fontsize=7.5)
    ax.set_ylabel("Rate (Mean Across mE5 & mxbai)")
    ax.set_ylim(0, 0.68)
    ax.set_title("C. Full Mixed-Emotion Breakdown:\nMultiSlot2_Circular Still Cancels; SparseBasis Wins Orth/Opp")
    ax.legend(frameon=False, loc="upper right", fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Figure 7 (Exp 11): Resolving Mixed-Emotion Antipodal Cancellation & Neighbor Competition (Single-Label Training Only)", fontsize=12.5, fontweight="bold", y=1.03)
    plt.tight_layout()
    save_both(fig, "fig7_multivector_mixed.png")


def make_fig8():
    d = json.load(open(os.path.join(ROOT, "exp12", "exp12_crossdomain_results.json")))
    pa = d["part_a_mE5_values"]
    pb = d["part_bc_qwen25_base"]
    pi = d["part_bc_qwen25_inst"]

    fig, axes = plt.subplots(1, 3, figsize=(17.0, 4.9))

    # Panel A: Schwartz 20-Value Pareto Frontier on mE5-large
    ax = axes[0]
    pts = [
        ("mE5_pretrained_raw", "Pretrained Raw", "#999999", "o"),
        ("mE5_pretrained_abtt_10", "Pretrained ABTT-10", "#666666", "s"),
        ("mE5_SINCERE", "SINCERE", "#4C78A8", "o"),
        ("mE5_SoftCSE", "SoftCSE", "#72B7B2", "D"),
        ("mE5_CircularCSE", "CircularCSE", "#E45756", "s"),
        ("mE5_DualGram_0.25", "DualGram (α=0.25)", "#2CA02C", "*"),
        ("mE5_DualGram_0.40", "DualGram (α=0.40)", "#F58518", "^"),
        ("mE5_Circular_RandPerm", "Circular (RandPerm)", "#B279A2", "X"),
    ]
    for k, lbl, col, mk in pts:
        r = pa[k]
        ax.scatter(r["schwartz_rho"], r["vm"], c=col, marker=mk, s=210 if mk == "*" else 100,
                   edgecolors="black", lw=0.7, zorder=4)
        dx, dy = 0.015, 0.003
        if k == "mE5_DualGram_0.25":
            dx, dy = -0.22, -0.002
        elif k == "mE5_CircularCSE":
            dx, dy = -0.18, 0.006
        elif k == "mE5_pretrained_raw":
            dx, dy = 0.02, -0.006
        elif k == "mE5_Circular_RandPerm":
            dx, dy = 0.02, -0.006
        ax.annotate(lbl, (r["schwartz_rho"], r["vm"]), xytext=(r["schwartz_rho"] + dx, r["vm"] + dy),
                    fontsize=8.0, fontweight="bold" if k == "mE5_DualGram_0.25" else "normal")
    ax.set_xlabel("Schwartz 20-Value Circumplex Alignment (Spearman ρ)")
    ax.set_ylabel("20-Value Clustering (V-Measure)")
    ax.set_xlim(-0.06, 0.65)
    ax.set_ylim(0.09, 0.205)
    ax.set_title("A. 20-Class Schwartz Values (mE5-large):\nDualGram_0.25 Strictly Pareto-Dominates")
    ax.grid(alpha=0.25)

    # Panel B: Qwen2.5-3B Base vs Instruct on Schwartz Values (Dynamic Spectral Routing & CAA)
    ax = axes[1]
    layers = [18, 24, 30, 34, 36]
    b_raw = [pb["values"]["raw"][str(l)]["raw"]["sch_rho"] for l in layers]
    b_a10 = [pb["values"]["raw"][str(l)]["abtt_10"]["sch_rho"] for l in layers]
    i_a10 = [pi["values"]["raw"][str(l)]["abtt_10"]["sch_rho"] for l in layers]
    b_caa = [pb["values"]["caa_diff"][str(l)]["cen_sch_rho"] for l in layers]
    i_caa = [pi["values"]["caa_diff"][str(l)]["cen_sch_rho"] for l in layers]

    ax.plot(layers, b_raw, "o:", color="#999999", lw=1.4, label="Base Raw (unprompted)")
    ax.plot(layers, b_a10, "s--", color="#4C78A8", lw=1.7, label="Base Raw + ABTT-10")
    ax.plot(layers, i_a10, "s--", color="#E45756", lw=1.7, label="Instruct Raw + ABTT-10")
    ax.plot(layers, b_caa, "o-", color="#1F5AA6", lw=2.3, markersize=6, label="Base CAA Steering (pos−neg)")
    ax.plot(layers, i_caa, "D-", color="#C62828", lw=2.5, markersize=6, label="Instruct CAA Steering (pos−neg)")
    ax.annotate("+0.139\n(Inst > Base!)", xy=(36, i_caa[-1]), xytext=(30.2, 0.44),
                fontsize=8.2, fontweight="bold", color="#C62828",
                arrowprops=dict(arrowstyle="->", color="#C62828", lw=1.1))
    ax.set_xticks(layers)
    ax.set_xlabel("Qwen2.5-3B Layer")
    ax.set_ylabel("Schwartz 20-Value Circumplex (Spearman ρ)")
    ax.set_ylim(-0.05, 0.52)
    ax.set_title("B. Values in Qwen2.5-3B (Base vs. Instruct):\nRouting Generalizes & Instruct STRENGTHENS Values")
    ax.legend(frameon=False, loc="upper left", fontsize=7.6)
    ax.grid(alpha=0.25)

    # Panel C: Non-Circular Contrast — PDTB 4-Class Discourse Relations (Simplex Spectral Routing!)
    ax = axes[2]
    b_dr_cen = [pi["discourse"]["raw"][str(l)]["centered"]["vm"] for l in layers]
    b_dr_a3 = [pi["discourse"]["raw"][str(l)]["abtt_3"]["vm"] for l in layers]
    b_dp_cen = [pi["discourse"]["prompted"][str(l)]["centered"]["vm"] for l in layers]
    b_dp_a3 = [pi["discourse"]["prompted"][str(l)]["abtt_3"]["vm"] for l in layers]
    b_dp_lp_a3 = [pi["discourse"]["prompted"][str(l)]["abtt_3"]["lp_acc"] for l in layers]

    ax.plot(layers, b_dr_cen, "o--", color="#72B7B2", lw=1.8, label="Raw Centered VM")
    ax.plot(layers, b_dr_a3, "s:", color="#4C78A8", lw=1.6, label="Raw ABTT-3 VM")
    ax.plot(layers, b_dp_cen, "D-", color="#E45756", lw=2.6, markersize=6.5, label="Prompted Centered VM (PR_c=2.6/3)")
    ax.plot(layers, b_dp_a3, "^-", color="#F58518", lw=2.0, label="Prompted ABTT-3 VM")
    ax.plot(layers, b_dp_lp_a3, "x--", color="#B279A2", lw=1.6, label="Prompted ABTT-3 LP Acc")
    ax.axhline(0.25, color="gray", ls=":", lw=1.0, alpha=0.6)
    ax.text(18.3, 0.27, "Chance (25%)", fontsize=7.5, color="gray")
    ax.annotate("L24→L30 Routing:\nVM→1.00, ABTT-3 LP→0.10!", xy=(30, 1.0), xytext=(24.2, 0.75),
                fontsize=7.8, fontweight="bold", color="#B22222",
                arrowprops=dict(arrowstyle="->", color="#B22222", lw=1.1))
    ax.set_xticks(layers)
    ax.set_xlabel("Qwen2.5-3B-Instruct Layer")
    ax.set_ylabel("Clustering (V-Measure) / Probe Acc")
    ax.set_ylim(-0.02, 1.18)
    ax.set_title("C. Non-Circular Contrast (PDTB Discourse Simplex):\nSame L24→L30 Routing Promotes a 3D Simplex!")
    ax.legend(frameon=True, facecolor="white", framealpha=0.90, edgecolor="none", loc="upper left", fontsize=7.0)
    ax.grid(alpha=0.25)

    fig.suptitle("Figure 8 (Exp 12): Cross-Domain Generalization to Schwartz's 20 Human Values and PDTB Discourse Relations", fontsize=12.5, fontweight="bold", y=1.03)
    plt.tight_layout()
    save_both(fig, "fig8_crossdomain_values_discourse.png")


def make_fig5():
    base_c = json.load(open(os.path.join(ROOT, "exp09_base", "exp09a_circuit_results.json")))
    inst_c = json.load(open(os.path.join(ROOT, "exp09_inst", "exp09a_circuit_results.json")))
    # Load cross-architecture probes
    cross_arch = json.load(open(os.path.join(ROOT, "exp09_crossarch_summary.json")))

    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.0))

    # Panel A: Layer-by-Layer Attn vs MLP delta CD-r & VM jump in Qwen2.5-3B-Instruct (L18..L35)
    ax = axes[0]
    ld = [r for r in inst_c["layer_decomposition"] if 18 <= r["layer"] <= 35]
    ls = [r["layer"] for r in ld]
    da = [r["delta_cd_attn"] for r in ld]
    dm = [r["delta_cd_mlp"] for r in ld]
    pm_cd = [r["pm_cd"] for r in ld]
    pm_vm = [r["pm_vm"] for r in ld]
    w = 0.38
    ax.bar(np.array(ls) - w / 2, da, w, label="ΔCD-r (Attention)", color="#E45756", alpha=0.88)
    ax.bar(np.array(ls) + w / 2, dm, w, label="ΔCD-r (MLP)", color="#4C78A8", alpha=0.88)
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(ls, pm_cd, "o-", color="#222222", lw=2.0, markersize=4.5, label="Cumulative CD-r")
    ax2.plot(ls, pm_vm, "s--", color="#2CA02C", lw=1.8, markersize=4.5, label="Cumulative VM")
    ax2.set_ylabel("Cumulative CD-r / V-Measure", color="#222222")
    ax2.set_ylim(0.0, 0.90)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xlabel("Qwen2.5-3B-Instruct Layer")
    ax.set_ylabel("Per-Sublayer ΔCD-r Contribution")
    ax.set_ylim(-0.12, 0.22)
    ax.set_title("A. L26 & L28 Bottleneck Decomposition:\nL28 Attn Alone Jumps VM +0.237, CD-r +0.157")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=False, loc="upper left", fontsize=7.6)
    ax.grid(axis="y", alpha=0.2)

    # Panel B: Causal Mean-Ablation of Attention vs MLP (Base & Instruct)
    ax = axes[1]
    conds = [
        ("baseline_intact", "Intact\nBaseline"),
        ("ablate_ATTN_L16_L23_ctrl", "Abl Attn\nL16-23 (Ctrl)"),
        ("ablate_MLP_L24_L31", "Abl MLP\nL24-31"),
        ("ablate_ATTN_L28_L31", "Abl Attn\nL28-31"),
        ("ablate_ATTN_L24_L31", "Abl Attn\nL24-31"),
    ]
    xc = np.arange(len(conds))
    wb = 0.25
    # Show Instruct Proc R2, Tau, and ZS-Acc (plus Base Proc R2 line!)
    i_proc = [inst_c["causal_ablations"][k]["final_proc_r2"] for k, _ in conds]
    i_tau = [inst_c["causal_ablations"][k]["final_tau"] for k, _ in conds]
    i_zs = [inst_c["causal_ablations"][k]["zs_emo_acc"] for k, _ in conds]
    b_proc = [base_c["causal_ablations"][k]["final_proc_r2"] for k, _ in conds]
    b_tau = [base_c["causal_ablations"][k]["final_tau"] for k, _ in conds]

    ax.bar(xc - wb, i_proc, wb, label="Inst Procrustes R²", color="#E45756", edgecolor="white")
    ax.bar(xc, i_tau, wb, label="Inst Cyclic Kendall τ", color="#F58518", edgecolor="white")
    ax.bar(xc + wb, i_zs, wb, label="Inst Zero-Shot Acc", color="#4C78A8", edgecolor="white")
    ax.plot(xc - wb, b_proc, "ko--", markersize=5, lw=1.3, label="Base Procrustes R²")
    ax.plot(xc, b_tau, "s:", color="#8B0000", markersize=5, lw=1.3, label="Base Cyclic τ")
    ax.set_xticks(xc)
    ax.set_xticklabels([lbl for _, lbl in conds], fontsize=7.8)
    ax.set_ylabel("Score at Final Layer (L35)")
    ax.set_ylim(0.0, 1.25)
    ax.set_title("B. Causal Mean-Ablation Double Dissociation:\nL24–L31 Attention (Not MLP) Builds the Circle")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", loc="upper right", fontsize=7.0, ncol=2)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Cross-Architecture Dynamic Spectral Routing & SSM vs Transformer Spectral Inversion (@Final Layer)
    ax = axes[2]
    arch_list = cross_arch["architectures"]
    xa = np.arange(len(arch_list))
    wa = 0.165
    raw_cd = [a["raw_raw_cd"] for a in arch_list]
    raw_a10 = [a["raw_abtt10_cd"] for a in arch_list]
    prm_cen = [a["prompt_cen_last_cd"] for a in arch_list]
    prm_a3 = [a["prompt_abtt3_last_cd"] for a in arch_list]
    prm_a10 = [a["prompt_abtt10_last_cd"] for a in arch_list]

    ax.bar(xa - 2.0 * wa, raw_cd, wa, label="Raw @Last", color="#AAAAAA", edgecolor="white")
    ax.bar(xa - 1.0 * wa, raw_a10, wa, label="Raw + ABTT-10", color="#4C78A8", edgecolor="white")
    ax.bar(xa + 0.0 * wa, prm_cen, wa, label="Prompt Cen @Last", color="#E45756", edgecolor="white")
    ax.bar(xa + 1.0 * wa, prm_a3, wa, label="Prompt ABTT-3 @Last", color="#F58518", edgecolor="white")
    ax.bar(xa + 2.0 * wa, prm_a10, wa, label="Prompt ABTT-10 @Last", color="#2CA02C", edgecolor="white")
    ax.axhline(0, color="black", lw=0.8)
    ax.annotate("SSM: No Inversion!\n(ABTT-3=+0.70, A10=+0.26)", xy=(0 + 1.0 * wa, 0.70), xytext=(-0.42, 0.85),
                fontsize=7.1, fontweight="bold", color="#1B5E20",
                arrowprops=dict(arrowstyle="->", color="#1B5E20", lw=1.0))
    ax.annotate("All Transformers:\nInvert Negative!", xy=(3 + 1.5 * wa, -0.29), xytext=(1.55, -0.47),
                fontsize=7.3, fontweight="bold", color="#B22222",
                arrowprops=dict(arrowstyle="->", color="#B22222", lw=1.0))
    ax.set_xticks(xa)
    ax.set_xticklabels([a["label"] for a in arch_list], fontsize=7.6)
    ax.set_ylabel("Circumplex Alignment (CD-r)")
    ax.set_ylim(-0.55, 1.08)
    ax.set_title("C. Cross-Architecture Spectral Routing:\nSSM Converges Locally, Diverges Globally (No Inversion)")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", loc="upper right", fontsize=6.6, ncol=2)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Figure 5 (Exp 09): Attention-Driven Circumplex Bottleneck & Cross-Architecture Spectral Routing (SSM vs. Transformer)", fontsize=12.5, fontweight="bold", y=1.03)
    plt.tight_layout()
    save_both(fig, "fig5_circuit_and_crossarch.png")


if __name__ == "__main__":
    import sys
    targets = sys.argv[1:] if len(sys.argv) > 1 else ["5", "6", "7", "8"]
    if "5" in targets:
        make_fig5()
    if "6" in targets:
        make_fig6()
    if "7" in targets:
        make_fig7()
    if "8" in targets:
        make_fig8()
