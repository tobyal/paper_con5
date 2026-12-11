import json
import os
import shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "figure.dpi": 220,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

ROOT = r"e:\0_antigravity_projects\paper_con5"
RES_DIR = os.path.join(ROOT, "results", "round11")
FIG_DIR = os.path.join(ROOT, "results", "figures")
ART_DIR = r"C:\Users\tobyal\.gemini\antigravity\brain\bc98c0a7-5076-4271-94aa-3662478258a8"
os.makedirs(FIG_DIR, exist_ok=True)


def save_both(fig, fname):
    p1 = os.path.join(FIG_DIR, fname)
    p2 = os.path.join(ART_DIR, fname)
    fig.savefig(p1, dpi=220, bbox_inches="tight", facecolor="white")
    shutil.copy2(p1, p2)
    plt.close(fig)
    print(f"Saved {fname} -> {p1} & {p2}")


def make_fig35():
    with open(os.path.join(RES_DIR, "exp41_iso_activation_bivariate_results.json"), "r", encoding="utf-8") as f:
        d = json.load(f)["models"]

    models = ["qwen7b_inst", "qwen3b_inst", "qwen3b_base", "llama32_3b_inst"]
    mlabels = ["Qwen-7B\nInst", "Qwen-3B\nInst", "Qwen-3B\nBase", "Llama-3.2\n3B-Inst"]

    fig, axes = plt.subplots(1, 3, figsize=(16.8, 4.9), gridspec_kw={"width_ratios": [1.25, 1.05, 1.05]})

    # Panel A: 1D Poly2 NL vs Naive vs CtrlUV vs Full2D on IsoV(±1) and IsoS3 (Set B)
    ax = axes[0]
    x = np.arange(len(models))
    w = 0.19
    decs = [
        ("2_1D_Bipolar_Poly2_NL", "1D Bipolar Poly2 (NL)", "#9E9E9E"),
        ("3_Naive_2x_Univalent", "Naive 2x Univalent", "#E69F00"),
        ("5_UnivalAll_Controlled_Ridge", "Controlled Unival (0 mix)", "#0072B2"),
        ("6_Joint_FullGrid_2D_Upper", "Joint Full-2D Upper", "#009E73"),
    ]
    # Plot IsoV(±1) solid bars and IsoS3 hatched overlay? Better: side-by-side IsoV(±1) vs IsoS3 markers or 2 stacked sub-bars
    # Even cleaner: grouped bars for IsoV(±1), with diamond scatter markers for IsoS3 on the exact same bars!
    for i, (dk, lbl, col) in enumerate(decs):
        isoV = [d[m]["decoders_affect_setB"][dk]["auc_isoV_pm1_mean"] for m in models]
        isoS = [d[m]["decoders_affect_setB"][dk]["auc_isoS3_pure_vs_mix"] for m in models]
        pos = x + (i - 1.5) * w
        bars = ax.bar(pos, isoV, width=w * 0.9, color=col, alpha=0.88, label=lbl, edgecolor="black", linewidth=0.5)
        ax.scatter(pos, isoS, color="white", edgecolor="black", marker="D", s=34, zorder=5, linewidth=1.1)
        for p, v, s in zip(pos, isoV, isoS):
            if dk == "2_1D_Bipolar_Poly2_NL":
                ax.text(p, s + 0.025, f"{s:.2f}", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color="#333333")
                ax.text(p, v - 0.04, f"{v:.2f}", ha="center", va="top", fontsize=6.6, color="#222222")
            elif dk == "5_UnivalAll_Controlled_Ridge":
                ax.text(p, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color="#004C77")

    ax.axhline(0.5, ls="--", color="#CC3333", lw=1.0, alpha=0.7)
    ax.scatter([], [], color="white", edgecolor="black", marker="D", s=34, linewidth=1.1, label="◆ Iso-Activation s=3 AUC")
    ax.set_xticks(x)
    ax.set_xticklabels(mlabels)
    ax.set_ylim(0.15, 1.30)
    ax.set_ylabel("Pure vs. Mixed AUC (Bars = Iso-Valence ±1)")
    ax.set_title("A. Pre-Query Bivariate vs. 1D Nonlinear Bipolar (Exp 41)")
    ax.legend(loc="upper center", frameon=True, framealpha=0.95, ncol=2, fontsize=7.2)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Affect vs Non-Affective 2-Attribute Controls (Controlled Unival)
    ax = axes[1]
    doms = [
        ("decoders_affect_setB", "Affect\nSet B"),
        ("decoders_affect_setC", "Affect\nSet C (Aro)"),
        ("decoders_phys_antonyms", "Physical\nAntonyms"),
        ("decoders_ortho_vivid", "Ortho\nVividness"),
    ]
    xd = np.arange(len(doms))
    w2 = 0.25
    q7_all = [d["qwen7b_inst"][dk]["5_UnivalAll_Controlled_Ridge"]["auc_all_nz_pure_vs_mix"] for dk, _ in doms]
    ll_all = [d["llama32_3b_inst"][dk]["5_UnivalAll_Controlled_Ridge"]["auc_all_nz_pure_vs_mix"] for dk, _ in doms]
    q7_xt = [0.5 * (abs(d["qwen7b_inst"][dk]["5_UnivalAll_Controlled_Ridge"]["xtalk_a_from_b"]) +
                    abs(d["qwen7b_inst"][dk]["5_UnivalAll_Controlled_Ridge"]["xtalk_b_from_a"])) for dk, _ in doms]
    ll_xt = [0.5 * (abs(d["llama32_3b_inst"][dk]["5_UnivalAll_Controlled_Ridge"]["xtalk_a_from_b"]) +
                    abs(d["llama32_3b_inst"][dk]["5_UnivalAll_Controlled_Ridge"]["xtalk_b_from_a"])) for dk, _ in doms]

    b1 = ax.bar(xd - w2 / 2, q7_all, width=w2, color="#1F77B4", alpha=0.88, edgecolor="black", lw=0.5, label="Qwen-7B AllNZ AUC")
    b2 = ax.bar(xd + w2 / 2, ll_all, width=w2, color="#D55E00", alpha=0.85, edgecolor="black", lw=0.5, label="Llama-3.2 AllNZ AUC")
    for p, v, xt in zip(xd - w2 / 2, q7_all, q7_xt):
        ax.text(p, v + 0.015, f"{v:.2f}\n(XT {xt:.2f})", ha="center", va="bottom", fontsize=6.6, color="#0B4F78")
    for p, v, xt in zip(xd + w2 / 2, ll_all, ll_xt):
        ax.text(p, v + 0.015, f"{v:.2f}\n(XT {xt:.2f})", ha="center", va="bottom", fontsize=6.6, color="#8F3B00")
    ax.axhline(0.5, ls="--", color="#CC3333", lw=0.9, alpha=0.6)
    ax.set_xticks(xd)
    ax.set_xticklabels([lbl for _, lbl in doms])
    ax.set_ylim(0.4, 1.15)
    ax.set_ylabel("All Non-Zero Pure vs. Mixed AUC (CtrlUV)")
    ax.set_title("B. Affect vs. Non-Affective Controls (|Crosstalk|)")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.6)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Behavioral Catch — min(T_pos, T_neg) vs single T_mix 0-3 on IsoS3 & IsoV1
    ax = axes[2]
    xc = np.arange(len(models))
    w3 = 0.25
    b_min_s3 = [d[m]["behavioral_slices_setB"]["Beh_minPN"]["auc_isoS3"] for m in models]
    b_mix_s3 = [d[m]["behavioral_slices_setB"]["Beh_Tmix"]["auc_isoS3"] for m in models]
    b_mix_v1 = [d[m]["behavioral_slices_setB"]["Beh_Tmix"]["auc_isoV_pm1"] for m in models]

    ax.bar(xc - w3, b_min_s3, width=w3 * 0.92, color="#009E73", edgecolor="black", lw=0.5, label="Beh min(P,N) on IsoS3")
    ax.bar(xc, b_mix_s3, width=w3 * 0.92, color="#CC79A7", edgecolor="black", lw=0.5, label="Beh T_mix(0-3) on IsoS3")
    ax.bar(xc + w3, b_mix_v1, width=w3 * 0.92, color="#56B4E9", alpha=0.7, edgecolor="black", lw=0.5, hatch="//", label="Beh T_mix(0-3) on IsoV(±1)")
    for p, v in zip(xc - w3, b_min_s3):
        ax.text(p, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#00664B")
    for p, v in zip(xc, b_mix_s3):
        ax.text(p, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#8A2E66")
    ax.axhline(0.5, ls="--", color="#CC3333", lw=1.0, alpha=0.7)
    ax.set_xticks(xc)
    ax.set_xticklabels(mlabels)
    ax.set_ylim(0.0, 1.28)
    ax.set_ylabel("Behavioral Pure vs. Mixed AUC")
    ax.set_title("C. Why Single T_mix Fails IsoS3 While min(P,N) Succeeds")
    ax.legend(loc="upper center", frameon=True, framealpha=0.95, ncol=1, fontsize=7.2)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Exp 41: Strict Iso-Activation & Iso-Valence Test of Bivariate Affective Encoding", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_both(fig, "fig35_iso_activation_bivariate.png")


def make_fig36():
    with open(os.path.join(RES_DIR, "exp42_prefix_matched_results.json"), "r", encoding="utf-8") as f:
        d = json.load(f)["models"]

    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.0), gridspec_kw={"width_ratios": [1.05, 1.35, 1.0]})

    # Panel A: Pre-Query vs Post-Query Detangling & Conditional SNR Boost
    ax = axes[0]
    models = ["qwen7b_inst", "qwen3b_inst", "qwen3b_base", "llama32_3b_inst"]
    mlabels = ["Qwen-7B\nInst", "Qwen-3B\nInst", "Qwen-3B\nBase", "Llama-3.2\n3B-Inst"]
    x = np.arange(len(models))
    w = 0.25
    pre_naive_xt = [0.5 * (abs(d[m]["part1_focus_detangling"]["0_PREQUERY_PREFIX"]["naive_xtalk"][0]) +
                           abs(d[m]["part1_focus_detangling"]["0_PREQUERY_PREFIX"]["naive_xtalk"][1])) for m in models]
    pre_ctrl_xt = [0.5 * (abs(d[m]["part1_focus_detangling"]["0_PREQUERY_PREFIX"]["ctrl_unival_xtalk"][0]) +
                          abs(d[m]["part1_focus_detangling"]["0_PREQUERY_PREFIX"]["ctrl_unival_xtalk"][1])) for m in models]
    pre_isoS3 = [d[m]["part1_focus_detangling"]["0_PREQUERY_PREFIX"]["ctrl_unival_isoS3_auc"] for m in models]
    post_isoS3 = [max(d[m]["part1_focus_detangling"]["T_pos_A"]["ctrl_unival_isoS3_auc"],
                      d[m]["part1_focus_detangling"]["T_neg_A"]["ctrl_unival_isoS3_auc"],
                      d[m]["part1_focus_detangling"]["T_pos_B"]["ctrl_unival_isoS3_auc"]) for m in models]

    ax.bar(x - w, pre_naive_xt, width=w * 0.9, color="#E69F00", edgecolor="black", lw=0.5, label="Pre-Query |Naive XT|")
    ax.bar(x, pre_ctrl_xt, width=w * 0.9, color="#0072B2", edgecolor="black", lw=0.5, label="Pre-Query |Ctrl XT| (≈0)")
    ax.plot(x + w * 0.7, pre_isoS3, "o--", color="#666666", lw=1.4, ms=6, label="Pre-Query IsoS3 AUC")
    ax.plot(x + w * 0.7, post_isoS3, "s-", color="#009E73", lw=1.8, ms=7, label="Post-Query Best IsoS3 AUC")
    for i in range(len(models)):
        ax.text(x[i] - w, pre_naive_xt[i] + 0.02, f"{pre_naive_xt[i]:.2f}", ha="center", va="bottom", fontsize=7.0, color="#8C5800")
        ax.text(x[i], pre_ctrl_xt[i] + 0.02, f"{pre_ctrl_xt[i]:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#004C77")
        ax.annotate("", xy=(x[i] + w * 0.7, post_isoS3[i] - 0.02), xytext=(x[i] + w * 0.7, pre_isoS3[i] + 0.02),
                    arrowprops=dict(arrowstyle="->", color="#009E73", lw=1.2))
        ax.text(x[i] + w * 0.7 + 0.06, post_isoS3[i] + 0.02, f"{post_isoS3[i]:.2f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#00664B")
    ax.set_xticks(x)
    ax.set_xticklabels(mlabels)
    ax.set_ylim(0.0, 1.30)
    ax.set_ylabel("Crosstalk Magnitude / IsoS3 AUC")
    ax.set_title("A. Pre-Query De-Coupling & Post-Query SNR Gain")
    ax.legend(loc="upper center", frameon=True, framealpha=0.95, ncol=2, fontsize=7.0)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Fixed Unembedding Axis w_score = W_U["3"] - W_U["0"] Dynamic Remapping Heatmap (Average of Qwen-7B & Llama-3.2, with both printed!)
    ax = axes[1]
    conds = ["0_PREQUERY_PREFIX", "T_pos_A", "T_neg_A", "T_bip_A", "T_tot_A", "T_mix_A"]
    clabels = ["Pre-Query\nPrefix", "T_pos (0-3)", "T_neg (0-3)", "T_bip (0-3)", "T_tot (0-3)", "T_mix (0-3)"]
    cols = ["r_wscore_p_mix", "r_wscore_n_mix", "r_wscore_v_all", "r_wscore_s_all", "r_wscore_minPN_all", "auc_wscore_isoS3"]
    col_labels = ["r(P|mix)", "r(N|mix)", "r(V=P-N)", "r(S=P+N)", "r(min)", "IsoS3\nAUC"]

    mat_q = np.zeros((len(conds), len(cols)))
    mat_l = np.zeros((len(conds), len(cols)))
    for i, c in enumerate(conds):
        for j, k in enumerate(cols):
            mat_q[i, j] = d["qwen7b_inst"]["part1_focus_detangling"][c]["wscore_projection"][k]
            mat_l[i, j] = d["llama32_3b_inst"]["part1_focus_detangling"][c]["wscore_projection"][k]
    mat_avg = 0.5 * (mat_q + mat_l)
    # Use a color scale centered at 0 for r columns, and shift AUC visually by keeping raw values in [-1, 1]
    im = ax.imshow(mat_avg, cmap="RdBu_r", vmin=-0.9, vmax=0.9, aspect="auto")
    for i in range(len(conds)):
        for j in range(len(cols)):
            vq, vl = mat_q[i, j], mat_l[i, j]
            txt = f"{vq:+.2f}\n({vl:+.2f})" if j < 5 else f"{vq:.2f}\n({vl:.2f})"
            fg = "white" if abs(mat_avg[i, j]) > 0.55 else "black"
            ax.text(j, i, txt, ha="center", va="center", fontsize=7.0, fontweight="bold" if abs(mat_avg[i, j]) > 0.55 else "normal", color=fg)
    ax.set_xticks(np.arange(len(cols)))
    ax.set_xticklabels(col_labels)
    ax.set_yticks(np.arange(len(conds)))
    ax.set_yticklabels(clabels)
    ax.set_title("B. Dynamic Routing onto Fixed w_score = W_U['3']-W_U['0']\nTop: Qwen-7B | (Bottom: Llama-3.2)")
    cbar = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.02)
    cbar.set_label("Corr r / AUC", fontsize=8.0)

    # Panel C: Wording A->B Paraphrase Invariance & Pre->Post Transfer
    ax = axes[2]
    tasks = ["T_pos", "T_neg", "T_bip", "T_tot", "T_mix"]
    xt = np.arange(len(tasks))
    w3 = 0.25
    q7_ab = [d["qwen7b_inst"]["part2_wording_invariance"][t]["r_zeroshot_wordingA_to_B"] for t in tasks]
    ll_ab = [d["llama32_3b_inst"]["part2_wording_invariance"][t]["r_zeroshot_wordingA_to_B"] for t in tasks]
    q7_pp = [d["qwen7b_inst"]["part2_wording_invariance"][t]["r_zeroshot_prefix_to_wordingA"] for t in tasks]

    ax.bar(xt - w3, q7_ab, width=w3 * 0.9, color="#0072B2", edgecolor="black", lw=0.5, label="Qwen-7B: Wording A→B")
    ax.bar(xt, ll_ab, width=w3 * 0.9, color="#D55E00", edgecolor="black", lw=0.5, label="Llama-3.2: Wording A→B")
    ax.bar(xt + w3, q7_pp, width=w3 * 0.9, color="#009E73", alpha=0.8, hatch="//", edgecolor="black", lw=0.5, label="Qwen-7B: Prefix→Post A")
    for i in range(len(tasks)):
        ax.text(xt[i] - w3, q7_ab[i] + 0.015, f"{q7_ab[i]:.2f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color="#004C77")
        ax.text(xt[i], ll_ab[i] + 0.015, f"{ll_ab[i]:.2f}", ha="center", va="bottom", fontsize=6.6, color="#8F3B00")
    ax.set_xticks(xt)
    ax.set_xticklabels(tasks)
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("Zero-Shot Cross-Condition Transfer (Pearson r)")
    ax.set_title("C. Paraphrase Invariance & Pre→Post Subspace Transfer")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.3)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Exp 42: Prefix-Matched Unified 0-3 Format — Dynamic Linear Routing Explains Both Aggregation & T_mix Failure", fontsize=12.0, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_both(fig, "fig36_prefix_matched_computation.png")


def make_fig37():
    with open(os.path.join(RES_DIR, "exp43_shared_prequery_causal_results.json"), "r", encoding="utf-8") as f:
        d = json.load(f)["models"]

    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.0), gridspec_kw={"width_ratios": [1.0, 1.35, 1.0]})

    # Panel A: Double Dissociation of P vs N from a SINGLE Fixed Pre-Query LEACE at narrative_end
    ax = axes[0]
    intervs = ["multi_lam1.0_LEACE_P", "multi_lam1.0_LEACE_N", "multi_lam1.0_LEACE_S", "multi_lam1.0_RAND_3seed_mean"]
    ilabels = ["LEACE_P", "LEACE_N", "LEACE_S", "RAND (3s)"]
    x = np.arange(len(intervs))
    w = 0.19
    q_int = d["qwen7b_inst"]["results"]["intact"]
    l_int = d["llama32_3b_inst"]["results"]["intact"]
    q_dP = [d["qwen7b_inst"]["results"][k]["span_P"] - q_int["span_P"] for k in intervs]
    q_dN = [d["qwen7b_inst"]["results"][k]["span_N"] - q_int["span_N"] for k in intervs]
    l_dP = [d["llama32_3b_inst"]["results"][k]["span_P"] - l_int["span_P"] for k in intervs]
    l_dN = [d["llama32_3b_inst"]["results"][k]["span_N"] - l_int["span_N"] for k in intervs]

    ax.bar(x - 1.5 * w, q_dP, width=w * 0.9, color="#009E73", edgecolor="black", lw=0.5, label="Qwen-7B ΔP")
    ax.bar(x - 0.5 * w, q_dN, width=w * 0.9, color="#D55E00", edgecolor="black", lw=0.5, label="Qwen-7B ΔN")
    ax.bar(x + 0.5 * w, l_dP, width=w * 0.9, color="#56B4E9", hatch="//", edgecolor="black", lw=0.5, label="Llama-3.2 ΔP")
    ax.bar(x + 1.5 * w, l_dN, width=w * 0.9, color="#CC79A7", hatch="//", edgecolor="black", lw=0.5, label="Llama-3.2 ΔN")
    ax.axhline(0, color="black", lw=0.9)
    for i in range(2):
        ax.text(x[i] - 1.5 * w, q_dP[i] - 0.008 if q_dP[i] < 0 else q_dP[i] + 0.006, f"{q_dP[i]:+.2f}", ha="center", va="top" if q_dP[i] < 0 else "bottom", fontsize=6.5, fontweight="bold")
        ax.text(x[i] - 0.5 * w, q_dN[i] - 0.008 if q_dN[i] < 0 else q_dN[i] + 0.006, f"{q_dN[i]:+.2f}", ha="center", va="top" if q_dN[i] < 0 else "bottom", fontsize=6.5, fontweight="bold")
        ax.text(x[i] + 0.5 * w, l_dP[i] - 0.008 if l_dP[i] < 0 else l_dP[i] + 0.006, f"{l_dP[i]:+.2f}", ha="center", va="top" if l_dP[i] < 0 else "bottom", fontsize=6.5)
        ax.text(x[i] + 1.5 * w, l_dN[i] - 0.008 if l_dN[i] < 0 else l_dN[i] + 0.006, f"{l_dN[i]:+.2f}", ha="center", va="top" if l_dN[i] < 0 else "bottom", fontsize=6.5)
    ax.set_xticks(x)
    ax.set_xticklabels(ilabels)
    ax.set_ylim(-0.23, 0.07)
    ax.set_ylabel("Change in Unified 0-3 Span (Δ from Intact)")
    ax.set_title("A. Shared Pre-Query P vs. N Double Dissociation")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.2, ncol=2)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Presence (M-Neu, Tot, IsoV1) vs Coexistence (IsoS3) vs V & Phys (% change from intact under LEACE_S, LEACE_PN2D, LEACE_V, RAND_S)
    ax = axes[1]
    metrics = [
        ("cat4_mix_vs_neu", "Presence\nM-Neu"),
        ("tot_33_minus_00", "Presence\nTot (33-00)"),
        ("cat4_mix_vs_pure_IsoV1", "IsoV(±1)\ncat4 Mix-Pure"),
        ("minPN_mix_vs_pure_IsoS3", "IsoS3\nminPN M-P"),
        ("cat4_mix_vs_pure_IsoS3", "IsoS3\ncat4 M-P"),
        ("span_V_bip", "Bipolar\nV Span"),
        ("nonaff_phys_r", "Non-Aff\nPhys r"),
    ]
    xm = np.arange(len(metrics))
    w2 = 0.20
    # Average across Qwen-7B & Llama-3.2 for clean visual clarity, with dots showing individual model values!
    cond_plot = [
        ("multi_lam1.0_LEACE_S", "Multi1.0 LEACE_S", "#D55E00"),
        ("multi_lam1.0_LEACE_PN2D", "Multi1.0 LEACE_PN2D", "#882255"),
        ("multi_lam1.0_LEACE_V", "Multi1.0 LEACE_V", "#0072B2"),
        ("multi_lam1.0_RAND_S_3seed_mean", "RAND_S (3-seed)", "#999999"),
    ]
    for ci, (ck, clbl, col) in enumerate(cond_plot):
        pct_q = [100.0 * (d["qwen7b_inst"]["results"][ck][mk] - q_int[mk]) / abs(q_int[mk])
                 if d["qwen7b_inst"]["results"][ck][mk] is not None else 0.0 for mk, _ in metrics]
        pct_l = [100.0 * (d["llama32_3b_inst"]["results"][ck][mk] - l_int[mk]) / abs(l_int[mk])
                 if d["llama32_3b_inst"]["results"][ck][mk] is not None else 0.0 for mk, _ in metrics]
        pct_avg = [0.5 * (a + b) for a, b in zip(pct_q, pct_l)]
        pos = xm + (ci - 1.5) * w2
        ax.bar(pos, pct_avg, width=w2 * 0.9, color=col, alpha=0.86, edgecolor="black", lw=0.45, label=clbl)
        ax.scatter(pos, pct_q, color="white", edgecolor="black", s=16, zorder=5, marker="o")
        ax.scatter(pos, pct_l, color="black", s=16, zorder=5, marker="^")
        if ci == 0:
            for j in [0, 1, 2, 3]:
                yval = min(pct_q[j], pct_l[j], pct_avg[j])
                if pct_avg[j] < -8:
                    ax.text(pos[j], yval - 2.5, f"{pct_avg[j]:+.0f}%", ha="center", va="top", fontsize=6.6, fontweight="bold", color="#8F3B00")
    ax.axhline(0, color="black", lw=0.9)
    ax.axvline(2.5, ls="--", color="#444444", lw=1.0, alpha=0.6)
    ax.text(1.0, 11.5, "Activation-Dependent\n(Collapsed by LEACE_S)", ha="center", va="top", fontsize=7.6, fontweight="bold", color="#8F3B00")
    ax.text(4.7, 11.5, "Iso-Activation Coexistence, V & Phys\n(Spared by narrative_end LEACE)", ha="center", va="top", fontsize=7.6, fontweight="bold", color="#004C77")
    ax.scatter([], [], color="white", edgecolor="black", s=20, marker="o", label="○ Qwen-7B  ▲ Llama-3.2")
    ax.set_xticks(xm)
    ax.set_xticklabels([lbl for _, lbl in metrics], fontsize=7.6)
    ax.set_ylim(-68, 16)
    ax.set_ylabel("% Change from Intact Baseline")
    ax.set_title("B. Surgical Separation: Presence vs. IsoS3 Coexistence")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.8, ncol=2)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Dose-Response (λ=0, 0.5, 1.0, 1.5) & Single-Layer vs Multi-Layer
    ax = axes[2]
    lams = [0.0, 0.5, 1.0, 1.5]
    ckeys = ["intact", "multi_lam0.5_LEACE_S", "multi_lam1.0_LEACE_S", "multi_lam1.5_LEACE_S"]
    q_mneu = [100.0 * d["qwen7b_inst"]["results"][c]["cat4_mix_vs_neu"] / q_int["cat4_mix_vs_neu"] for c in ckeys]
    l_mneu = [100.0 * d["llama32_3b_inst"]["results"][c]["cat4_mix_vs_neu"] / l_int["cat4_mix_vs_neu"] for c in ckeys]
    q_s3 = [100.0 * d["qwen7b_inst"]["results"][c]["minPN_mix_vs_pure_IsoS3"] / q_int["minPN_mix_vs_pure_IsoS3"] for c in ckeys]
    l_s3 = [100.0 * d["llama32_3b_inst"]["results"][c]["minPN_mix_vs_pure_IsoS3"] / l_int["minPN_mix_vs_pure_IsoS3"] for c in ckeys]

    ax.plot(lams, q_mneu, "o-", color="#D55E00", lw=2.0, ms=6.5, label="Qwen-7B: Presence (M-Neu)")
    ax.plot(lams, l_mneu, "s-", color="#CC79A7", lw=2.0, ms=6.5, label="Llama-3.2: Presence (M-Neu)")
    ax.plot(lams, q_s3, "o--", color="#0072B2", lw=1.6, ms=5.5, label="Qwen-7B: Coexist (IsoS3)")
    ax.plot(lams, l_s3, "s--", color="#009E73", lw=1.6, ms=5.5, label="Llama-3.2: Coexist (IsoS3)")
    # Plot Single-Layer λ=1.0 markers
    q_sing = 100.0 * d["qwen7b_inst"]["results"]["single_lam1.0_LEACE_S"]["cat4_mix_vs_neu"] / q_int["cat4_mix_vs_neu"]
    l_sing = 100.0 * d["llama32_3b_inst"]["results"]["single_lam1.0_LEACE_S"]["cat4_mix_vs_neu"] / l_int["cat4_mix_vs_neu"]
    ax.scatter([1.0, 1.0], [q_sing, l_sing], marker="*", s=110, color="#333333", zorder=6, label="★ Single-Layer λ=1.0 (≈100%)")
    ax.axhline(100, ls=":", color="gray", lw=0.9)
    ax.set_xticks(lams)
    ax.set_xticklabels(["0.0\n(Intact)", "0.5", "1.0", "1.5"])
    ax.set_ylim(32, 114)
    ax.set_xlabel("LEACE_S Erasure Strength (λ)")
    ax.set_ylabel("% of Intact Performance Retained")
    ax.set_title("C. Dose-Response & Multi vs. Single Layer")
    ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.72), frameon=True, framealpha=0.95, fontsize=6.9)
    ax.grid(alpha=0.25)

    fig.suptitle("Exp 43: Shared Pre-Query LEACE (narrative_end Only) Dissociates Presence & P/N From Distributed IsoS3 Coexistence", fontsize=11.8, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_both(fig, "fig37_shared_prequery_causal.png")


def make_fig38():
    with open(os.path.join(RES_DIR, "exp44_locked_confirmatory_results.json"), "r", encoding="utf-8") as f:
        root = json.load(f)
    d = root["models"]
    cal = root["cross_family_calibration"]

    models = ["qwen7b_inst", "llama32_3b_inst", "gemma2_2b_inst"]
    mlabels = ["Qwen2.5-7B\nInstruct", "Llama-3.2-3B\nInstruct", "Gemma-2-2B\nInstruct"]

    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.0), gridspec_kw={"width_ratios": [1.25, 1.15, 0.95]})

    # Panel A: Locked S1 IsoV(±1) & S2 IsoS3 across 3 families
    ax = axes[0]
    x = np.arange(len(models))
    w = 0.19
    # Show S1 IsoV mean (avg of +1 & -1) vs S2 IsoS3
    s1_1d = [0.5 * (d[m]["locked_tests"]["S1_IsoVal_v_eq_plus1"]["1D_Bipolar_Poly2"]["auc"] +
                    d[m]["locked_tests"]["S1_IsoVal_v_eq_minus1"]["1D_Bipolar_Poly2"]["auc"]) for m in models]
    s1_ctrl = [0.5 * (d[m]["locked_tests"]["S1_IsoVal_v_eq_plus1"]["Geom_Ctrl_Unival"]["auc"] +
                      d[m]["locked_tests"]["S1_IsoVal_v_eq_minus1"]["Geom_Ctrl_Unival"]["auc"]) for m in models]
    s2_ctrl = [d[m]["locked_tests"]["S2_IsoAct_s_eq_3"]["Geom_Ctrl_Unival"]["auc"] for m in models]
    s2_ctrl_lo = [s2_ctrl[i] - d[m]["locked_tests"]["S2_IsoAct_s_eq_3"]["Geom_Ctrl_Unival"]["ci95"][0] for i, m in enumerate(models)]
    s2_ctrl_hi = [d[m]["locked_tests"]["S2_IsoAct_s_eq_3"]["Geom_Ctrl_Unival"]["ci95"][1] - s2_ctrl[i] for i, m in enumerate(models)]
    s2_bmin = [d[m]["locked_tests"]["S2_IsoAct_s_eq_3"]["Beh_minPN"]["auc"] for m in models]
    s2_tmix = [d[m]["locked_tests"]["S2_IsoAct_s_eq_3"]["Beh_Tmix"]["auc"] for m in models]

    ax.bar(x - 1.8 * w, s1_1d, width=w * 0.85, color="#9E9E9E", edgecolor="black", lw=0.5, label="S1 IsoV(±1): 1D Poly2 NL")
    ax.bar(x - 0.9 * w, s1_ctrl, width=w * 0.85, color="#0072B2", edgecolor="black", lw=0.5, label="S1 IsoV(±1): Pre-Query CtrlUV")
    ax.bar(x + 0.1 * w, s2_ctrl, width=w * 0.85, color="#56B4E9", hatch="//", edgecolor="black", lw=0.5, label="S2 IsoS3: Pre-Query CtrlUV (±CI)")
    ax.errorbar(x + 0.1 * w, s2_ctrl, yerr=[s2_ctrl_lo, s2_ctrl_hi], fmt="none", ecolor="black", elinewidth=1.0, capsize=2.5, zorder=5)
    ax.bar(x + 1.0 * w, s2_bmin, width=w * 0.85, color="#009E73", edgecolor="black", lw=0.5, label="S2 IsoS3: Beh min(T_pos, T_neg)")
    ax.bar(x + 1.9 * w, s2_tmix, width=w * 0.85, color="#CC79A7", edgecolor="black", lw=0.5, label="S2 IsoS3: Beh T_mix (0-3)")

    for i in range(len(models)):
        ax.text(x[i] - 0.9 * w, s1_ctrl[i] + 0.015, f"{s1_ctrl[i]:.2f}", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color="#004C77")
        ax.text(x[i] + 1.0 * w, s2_bmin[i] + 0.015, f"{s2_bmin[i]:.2f}", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color="#00664B")
        ax.text(x[i] + 1.9 * w, s2_tmix[i] + 0.015, f"{s2_tmix[i]:.2f}", ha="center", va="bottom", fontsize=6.8, color="#8A2E66")
    ax.axhline(0.5, ls="--", color="#CC3333", lw=1.0, alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(mlabels)
    ax.set_ylim(0.15, 1.35)
    ax.set_ylabel("Locked Confirmatory AUC (N = 120 Unseen Items)")
    ax.set_title("A. Locked S1 IsoV(±1) & S2 IsoS3 Across 3 Families")
    ax.legend(loc="upper center", frameon=True, framealpha=0.95, fontsize=6.8, ncol=2)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Locked S3 Zero-Emotion-Word Hard Audit (ImpSim > Vivid, TwoEnt, Vacill)
    ax = axes[1]
    s3_tests = [
        ("S3_ImpSimul_vs_Vivid", "ImpSim >\nVivid Non-Aff"),
        ("S3_ImpSimul_vs_TwoEnt", "ImpSim >\nTwo-Entity"),
        ("S3_ImpSimul_vs_Vacill", "ImpSim >\nTemporal Switch"),
    ]
    xs = np.arange(len(s3_tests))
    w2 = 0.24
    mcols = ["#0072B2", "#D55E00", "#009E73"]
    for mi, (m, ml, col) in enumerate(zip(models, ["Qwen-7B", "Llama-3.2", "Gemma-2-2B"], mcols)):
        aucs = [d[m]["locked_tests"][tk]["Geom_Ctrl_Unival"]["auc"] for tk, _ in s3_tests]
        lo = [aucs[j] - d[m]["locked_tests"][tk]["Geom_Ctrl_Unival"]["ci95"][0] for j, (tk, _) in enumerate(s3_tests)]
        hi = [d[m]["locked_tests"][tk]["Geom_Ctrl_Unival"]["ci95"][1] - aucs[j] for j, (tk, _) in enumerate(s3_tests)]
        bmins = [d[m]["locked_tests"][tk]["Beh_minPN"]["auc"] for tk, _ in s3_tests]
        pos = xs + (mi - 1.0) * w2
        ax.bar(pos, aucs, width=w2 * 0.88, color=col, alpha=0.85, edgecolor="black", lw=0.5, label=f"{ml} CtrlUV (±95% CI)")
        ax.errorbar(pos, aucs, yerr=[lo, hi], fmt="none", ecolor="black", elinewidth=0.9, capsize=2.2, zorder=5)
        ax.scatter(pos, bmins, marker="D", s=30, color="white", edgecolor="black", linewidth=1.0, zorder=6)
        for j, (p, v, bm) in enumerate(zip(pos, aucs, bmins)):
            if j == 0 or (mi == 0):
                ax.text(p, max(v + hi[j], bm) + 0.032, f"{v:.2f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=col)
    ax.scatter([], [], marker="D", s=30, color="white", edgecolor="black", linewidth=1.0, label="◆ Beh min(T_pos, T_neg)")
    ax.axhline(0.5, ls="--", color="#CC3333", lw=1.0, alpha=0.7)
    ax.set_xticks(xs)
    ax.set_xticklabels([lbl for _, lbl in s3_tests])
    ax.set_ylim(0.05, 1.32)
    ax.set_ylabel("AUC (0 Emotion Words Audit)")
    ax.set_title("B. Zero-Emotion-Word Hard Audit (Sufficiency Boundary)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=6.8)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Cross-Family Semantic Calibration ρ across 120 Locked Items
    ax = axes[2]
    pairs = [
        ("qwen7b_inst_vs_llama32_3b_inst", "Qwen-7B vs\nLlama-3.2"),
        ("qwen7b_inst_vs_gemma2_2b_inst", "Qwen-7B vs\nGemma-2B"),
        ("llama32_3b_inst_vs_gemma2_2b_inst", "Llama-3.2 vs\nGemma-2B"),
    ]
    tasks_c = [("bp", "T_pos"), ("bn", "T_neg"), ("bv", "T_bip"), ("bm", "T_mix")]
    mat = np.zeros((len(tasks_c), len(pairs)))
    for i, (tk, _) in enumerate(tasks_c):
        for j, (pk, _) in enumerate(pairs):
            mat[i, j] = cal[tk][pk]
    im = ax.imshow(mat, cmap="YlGnBu", vmin=0.15, vmax=1.0, aspect="auto")
    for i in range(len(tasks_c)):
        for j in range(len(pairs)):
            v = mat[i, j]
            ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=9.0, fontweight="bold",
                    color="white" if v > 0.65 else "black")
    ax.set_xticks(np.arange(len(pairs)))
    ax.set_xticklabels([lbl for _, lbl in pairs], fontsize=8.0)
    ax.set_yticks(np.arange(len(tasks_c)))
    ax.set_yticklabels([lbl for _, lbl in tasks_c], fontsize=8.5)
    ax.set_title("C. Cross-Family Semantic Calibration\n(Spearman ρ across 120 Locked Items)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

    fig.suptitle("Exp 44: Locked 120-Item Confirmatory Benchmark — 3-Family Validation & Honest Sufficiency Boundaries", fontsize=12.0, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_both(fig, "fig38_locked_confirmatory.png")


if __name__ == "__main__":
    make_fig35()
    make_fig36()
    make_fig37()
    make_fig38()
    print("ALL ROUND 11 FIGURES (Fig 35-38) GENERATED!")
