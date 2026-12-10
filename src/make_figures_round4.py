"""
Generate Round-4 publication-grade figures (Fig 9, Fig 10, Fig 11):
  - Fig 9 (Exp 13): Primal-Dual Interpolation u(gamma) — Next-Token Flip vs Circumplex Transfer vs
                    Open-Ended Free-Text Semantic Accuracy (Raw & Keyword-Masked) vs Fluency (PPL & Rep3)
  - Fig 10 (Exp 14): 128-Head Cross-Domain Routing Attribution (Emotions vs PDTB Discourse vs Schwartz Values)
                     + Cross-Domain Group Causal Transfer Matrix (Shared vs Domain-Exclusive vs Random Controls)
  - Fig 11 (Exp 15): Native Mixed-Emotion Geometry Inside Pretrained LLMs —
                     2D Circumplex Norm Cancellation vs Orthogonal Residual Expansion +
                     7 Decoders (2D vs Orth vs NNLS vs W_U) across Qwen2.5 Base/Inst & SmolLM2 +
                     Two-Clause Token Position Trajectory
"""
import json
import os
import shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = r"e:\0_antigravity_projects\paper_con5\results\round4"
OUT_LOCAL = r"e:\0_antigravity_projects\paper_con5\results\figures"
OUT_ART = r"C:\Users\tobyal\.gemini\antigravity\brain\bc98c0a7-5076-4271-94aa-3662478258a8"
os.makedirs(OUT_LOCAL, exist_ok=True)

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "legend.fontsize": 8.2,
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


def make_fig9():
    d = json.load(open(os.path.join(ROOT, "exp13_primal_dual_gen_results.json")))
    gammas = [0.0, 0.15, 0.30, 0.50, 0.70, 0.85, 1.0]
    gks = [f"{g:.2f}" for g in gammas]

    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.0))

    # Panel A: Single-step Next-Token Flip vs Collateral Circumplex Transfer (L34 b=0.15, L34 b=0.10, L30 b=0.15)
    ax = axes[0]
    c34 = d["configs"]["L34_b015"]
    c30 = d["configs"]["L30_b015"]
    ax.plot(gammas, [c34[k]["flip_all"] for k in gks], "o-", color="#E45756", lw=2.3, label="L34 Next-Token Flip")
    ax.plot(gammas, [c34[k]["transfer_sym_cd_r"] for k in gks], "s-", color="#4C78A8", lw=2.3, label="L34 Circumplex Transfer (sym CD-r)")
    ax.plot(gammas, [c30[k]["flip_all"] for k in gks], "o--", color="#F58518", lw=1.7, label="L30 Next-Token Flip")
    ax.plot(gammas, [c30[k]["transfer_sym_cd_r"] for k in gks], "s--", color="#72B7B2", lw=1.7, label="L30 Circumplex Transfer")
    ax.axvspan(0.15, 0.35, color="#2CA02C", alpha=0.12, label="Pareto Sweet Spot")
    ax.set_xlabel("Interpolation Weight γ  (0 = Primal v_t, 1 = Dual W_U[t])")
    ax.set_ylabel("Score")
    ax.set_ylim(-0.02, 1.08)
    ax.set_title("A. Next-Token Trade-off Curve:\nγ ≈ 0.30 Hits ~88% Flip & Preserves Circumplex")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", loc="lower left", fontsize=7.3)
    ax.grid(alpha=0.25)

    # Panel B: Open-Ended Free-Text External Semantic Emotion Accuracy (Raw vs Keyword-Masked!)
    ax = axes[1]
    ax.plot(gammas, [c34[k]["ext_top1"] for k in gks], "o-", color="#E45756", lw=2.2, label="L34 External Top-1 (mE5)")
    ax.plot(gammas, [c34[k]["ext_masked_top1"] for k in gks], "D-", color="#2CA02C", lw=2.4, label="L34 Keyword-Masked Top-1 (Pure Tone)")
    ax.plot(gammas, [c34[k]["ext_masked_val_acc"] for k in gks], "^--", color="#4C78A8", lw=1.8, label="L34 Masked Valence Acc")
    ax.plot(gammas, [c30[k]["ext_masked_top1"] for k in gks], "D:", color="#1B5E20", lw=1.8, label="L30 Keyword-Masked Top-1")
    ax.plot(gammas, [c34[k]["literal_leak_rate"] for k in gks], "x--", color="#B279A2", lw=1.7, label="L34 Literal Keyword Leak Rate")
    ax.axvspan(0.15, 0.35, color="#2CA02C", alpha=0.12)
    ax.set_xlabel("Interpolation Weight γ  (0 = Primal v_t, 1 = Dual W_U[t])")
    ax.set_ylabel("External Semantic Rate / Leak Rate")
    ax.set_ylim(0.0, 1.08)
    ax.set_title("B. Open-Ended Generation (Independent mE5 Judge):\nRaw vs. Keyword-Masked Semantic Emotion Tone")
    ax.legend(frameon=True, facecolor="white", framealpha=0.90, edgecolor="none", loc="upper left", fontsize=7.4)
    ax.grid(alpha=0.25)

    # Panel C: Fluency Collapse — Unsteered Base PPL (log scale) & 3-Gram Repetition Rate
    ax = axes[2]
    ppl34 = [c34[k]["ppl_median"] for k in gks]
    ppl30 = [c30[k]["ppl_median"] for k in gks]
    rep34 = [c34[k]["rep_3gram_rate"] for k in gks]
    rep30 = [c30[k]["rep_3gram_rate"] for k in gks]
    ax.plot(gammas, ppl34, "o-", color="#E45756", lw=2.4, label="L34 Median Base PPL (log)")
    ax.plot(gammas, ppl30, "o--", color="#F58518", lw=1.8, label="L30 Median Base PPL (log)")
    ax.axhline(d["unsteered_ppl"]["ppl_median"], color="gray", ls=":", lw=1.3, label=f"Unsteered PPL ({d['unsteered_ppl']['ppl_median']:.1f})")
    ax.set_yscale("log")
    ax.set_xlabel("Interpolation Weight γ  (0 = Primal v_t, 1 = Dual W_U[t])")
    ax.set_ylabel("Unsteered Qwen2.5-3B Base Perplexity (log ↓)", color="#B22222")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(gammas, rep34, "s-", color="#4C78A8", lw=2.1, label="L34 3-Gram Repetition ↓")
    ax2.plot(gammas, rep30, "s--", color="#72B7B2", lw=1.6, label="L30 3-Gram Repetition ↓")
    ax2.set_ylabel("3-Gram Repetition Rate (Collapse ↓)", color="#4C78A8")
    ax2.set_ylim(-0.02, 1.05)
    ax.axvspan(0.15, 0.35, color="#2CA02C", alpha=0.12)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=True, facecolor="white", framealpha=0.90, edgecolor="none", loc="upper left", fontsize=7.2)
    ax.set_title("C. The Perplexity Trap: Dual W_U Explodes Repetition (0.59)\nWhile Base PPL Paradoxically Stays Low (3.8)!")
    ax.grid(alpha=0.25)

    fig.suptitle("Figure 9 (Exp 13): Primal–Dual Interpolation in Open-Ended Generation — Semantic Steering vs. Lexical Forcing", fontsize=12.5, fontweight="bold", y=1.03)
    plt.tight_layout()
    save_both(fig, "fig9_primal_dual_generation.png")


def make_fig10():
    d = json.load(open(os.path.join(ROOT, "exp14_head_crossdomain_results.json")))
    hr = d["head_records_128"]
    cc = d["cross_domain_head_correlations"]
    gr = d["group_causal_transfer"]

    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.1))

    # Panel A: 128-Head Cross-Domain Importance Scatter (Emotion vs Discourse, colored by Value Score!)
    ax = axes[0]
    xe = np.array([r["emo_score"] for r in hr])
    xd = np.array([r["disc_score"] for r in hr])
    xv = np.array([r["val_score"] for r in hr])
    sc = ax.scatter(xe, xd, c=xv, cmap="viridis", s=55, alpha=0.85, edgecolors="black", linewidths=0.4)
    cb = plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("Schwartz Value Score", fontsize=8.5)
    # Annotate top hero heads cleanly without clipping/overlap
    ann_offsets = {
        "L28H10": (-44, -3),
        "L28H11": (-16, 8),
        "L30H7": (5, 4),
        "L28H14": (5, 4),
        "L28H4": (6, 6),
        "L26H5": (-36, -11),
    }
    for r in hr:
        if r["id"] in ann_offsets:
            dx, dy = ann_offsets[r["id"]]
            ax.annotate(r["id"], (r["emo_score"], r["disc_score"]), xytext=(dx, dy), textcoords="offset points",
                        fontsize=7.6, fontweight="bold" if r["id"] in ("L28H10", "L28H11", "L28H4", "L26H5") else "normal")
    ax.set_xlim(-0.08, 1.98)
    ax.set_ylim(-0.15, 4.10)
    ax.text(0.03, 0.95,
            f"128-Head Spearman ρ:\nEmo–Disc = {cc['spearman_score_emo_disc']:+.3f}\nEmo–Val  = {cc['spearman_score_emo_val']:+.3f}\nDisc–Val = {cc['spearman_score_disc_val']:+.3f}",
            transform=ax.transAxes, va="top", fontsize=8.0,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cccccc", alpha=0.92))
    ax.set_xlabel("Head Emotion Circumplex Score (L24–L31)")
    ax.set_ylabel("Head PDTB Discourse Simplex Score (L24–L31)")
    ax.set_title("A. 128-Head Direct Attribution Across 3 Domains:\nShared Universal Routing Heads (L28H10, L28H4...)")
    ax.grid(alpha=0.25)

    # Panel B: Layer x Head Heatmap of Shared Cross-Domain Rank (8 layers x 16 heads)
    ax = axes[1]
    mat = np.zeros((8, 16))
    s_e = np.array([r["emo_score"] for r in hr])
    s_d = np.array([r["disc_score"] for r in hr])
    s_v = np.array([r["val_score"] for r in hr])
    # Mean percentile across all 3 domains
    pe = (np.argsort(np.argsort(s_e)) + 1) / len(hr)
    pd_ = (np.argsort(np.argsort(s_d)) + 1) / len(hr)
    pv = (np.argsort(np.argsort(s_v)) + 1) / len(hr)
    comb = (pe + pd_ + pv) / 3.0
    for idx, r in enumerate(hr):
        mat[r["layer"] - 24, r["head"]] = comb[idx]
    im = ax.imshow(mat, aspect="auto", cmap="magma", vmin=0.1, vmax=1.0)
    ax.axvline(7.5, color="cyan", ls="--", lw=1.4, alpha=0.85)
    ax.text(3.5, -0.68, "GQA KV-0 (H0–H7)", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#006688")
    ax.text(11.5, -0.68, "GQA KV-1 (H8–H15)", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#006688")
    cb2 = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb2.set_label("Mean 3-Domain Percentile", fontsize=8.5)
    ax.set_yticks(range(8))
    ax.set_yticklabels([f"L{l}" for l in range(24, 32)])
    ax.set_xticks(range(0, 16, 2))
    ax.set_xticklabels([f"H{h}" for h in range(0, 16, 2)])
    ax.set_xlabel("Attention Head Index (Qwen2.5-3B-Instruct)")
    ax.set_ylabel("Transformer Layer")
    ax.set_title("B. Spatial Map of Cross-Domain Routing Heads\n(Alternating GQA KV-Groups: L26 KV-0 → L28 KV-1 → L30 KV-0)", pad=18)

    # Panel C: Cross-Domain Group Causal Ablation Transfer Matrix (Intact vs Top-16 / Top-8 Groups vs Random Controls)
    ax = axes[2]
    g_order = [
        ("intact", "Intact"),
        ("rand16_ctrl", "Rand-16\n(Ctrl)"),
        ("top16_emo", "Top-16\nEmotion"),
        ("top16_disc", "Top-16\nDiscourse"),
        ("top16_val", "Top-16\nValues"),
        ("top16_shared", "Top-16\nShared"),
        ("ablate_ALL_L24_L31_128h", "All 128h\nL24-31"),
    ]
    xg = np.arange(len(g_order))
    w = 0.21
    b_int = gr["intact"]
    # Plot relative retention (or raw scores side by side)
    y_ezs = [gr[k]["emo_zs_acc"] for k, _ in g_order]
    y_epr = [gr[k]["emo_proc"] for k, _ in g_order]
    y_dvm = [gr[k]["disc_vm"] for k, _ in g_order]
    y_val = [gr[k]["val_caa_rho"] for k, _ in g_order]

    ax.bar(xg - 1.5 * w, y_ezs, w, label="Emo ZS-Acc", color="#E45756", edgecolor="white")
    ax.bar(xg - 0.5 * w, y_epr, w, label="Emo Proc R²", color="#F58518", edgecolor="white")
    ax.bar(xg + 0.5 * w, y_dvm, w, label="Discourse VM", color="#4C78A8", edgecolor="white")
    ax.bar(xg + 1.5 * w, y_val, w, label="Values CAA ρ", color="#2CA02C", edgecolor="white")
    ax.set_xticks(xg)
    ax.set_xticklabels([lbl for _, lbl in g_order], fontsize=7.5)
    ax.set_ylabel("Post-Ablation Score (L36)")
    ax.set_ylim(0.0, 1.15)
    ax.set_title("C. Cross-Domain Group Causal Mean-Ablation:\nShared vs. Specialized Causal Impact vs. Random-16")
    ax.legend(frameon=True, facecolor="white", framealpha=0.90, edgecolor="none", loc="upper right", fontsize=7.4, ncol=2)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Figure 10 (Exp 14): Single-Head Localization & Cross-Domain Shared Routing Circuits in Qwen2.5-3B-Instruct (L24–L31)", fontsize=12.5, fontweight="bold", y=1.03)
    plt.tight_layout()
    save_both(fig, "fig10_head_crossdomain_circuits.png")


def make_fig11():
    d = json.load(open(os.path.join(ROOT, "exp15_llm_native_mixed_results.json")))
    qi = d["models"]["qwen25_3b_inst"]
    qb = d["models"]["qwen25_3b_base"]
    sm = d["models"]["smollm2_1.7b_inst"]

    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.0))

    # Panel A: Layer Trajectory of 2D Norm Cancellation vs Orthogonal Residual Expansion + Opposite Top-2
    ax = axes[0]
    layers = [12, 18, 24, 28, 30, 34, 36]
    n2_adj = [qi["layers"][str(l)]["norm_ratios_go"]["adjacent_30_60"]["ratio_2d"] for l in layers]
    n2_opp = [qi["layers"][str(l)]["norm_ratios_go"]["opposite_150_180"]["ratio_2d"] for l in layers]
    no_opp = [qi["layers"][str(l)]["norm_ratios_go"]["opposite_150_180"]["ratio_orth"] for l in layers]
    ax.plot(layers, n2_adj, "s--", color="#4C78A8", lw=2.0, label="2D Circumplex Norm (Adj / Single)")
    ax.plot(layers, n2_opp, "o-", color="#E45756", lw=2.5, markersize=6, label="2D Circumplex Norm (Opp / Single) ↓")
    ax.plot(layers, no_opp, "D-", color="#2CA02C", lw=2.5, markersize=6, label="Orthogonal Residual Norm (Opp / Single) ↑")
    ax.axhline(1.0, color="gray", ls=":", lw=1.2)
    ax.annotate("Antipodal Cancellation\nin 2D Circle (0.61× @L30)!", xy=(30, n2_opp[4]), xytext=(17.0, 0.78),
                fontsize=7.6, fontweight="bold", color="#B22222",
                arrowprops=dict(arrowstyle="->", color="#B22222", lw=1.1))
    ax.annotate("High-D Orthogonal\nSuperposition (1.29× @L30)!", xy=(30, no_opp[4]), xytext=(22.5, 1.56),
                fontsize=7.6, fontweight="bold", color="#1B5E20",
                arrowprops=dict(arrowstyle="->", color="#1B5E20", lw=1.1))
    ax.set_xticks(layers)
    ax.set_xlabel("Qwen2.5-3B-Instruct Layer")
    ax.set_ylabel("Norm Ratio Relative to Single-Label Texts")
    ax.set_ylim(0.50, 2.02)
    ax.set_title("A. Native Antipodal Cancellation in 2D vs.\nHigh-D Orthogonal Expansion (GoEmotions Opp)")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", loc="lower left", fontsize=7.2)
    ax.grid(alpha=0.25)

    # Panel B: 7 Native Decoders on Real GoEmotions Opposite Pairs across 3 Models (Qwen Inst L34, Qwen Base L34, SmolLM2 Inst L24)
    ax = axes[1]
    decs = [
        ("1_2D_Circumplex_Cos", "2D Circle\nCos"),
        ("2_FullD_Centroid_Cos", "Full-D\nCos"),
        ("3_Orth_Residual_Cos", "Orth Resid\n(No 2D!)"),
        ("4_Linear_Probe_LR", "Linear\nProbe"),
        ("5_NonNeg_Sparse_NNLS", "Zero-Param\nNNLS"),
        ("6_NonNeg_Sparse_SAE", "NonNeg\nSAE"),
        ("7_Native_W_U_Logits", "Native W_U\nLogits"),
    ]
    xd = np.arange(len(decs))
    w = 0.25
    y_qi = [qi["layers"]["34"]["decoders_go"][k]["opposite_150_180"]["both_in_top2"] for k, _ in decs]
    y_qb = [qb["layers"]["34"]["decoders_go"][k]["opposite_150_180"]["both_in_top2"] for k, _ in decs]
    y_sm = [sm["layers"]["24"]["decoders_go"][k]["opposite_150_180"]["both_in_top2"] for k, _ in decs]

    ax.bar(xd - w, y_qi, w, label="Qwen2.5-3B-Inst (L34)", color="#E45756", edgecolor="white")
    ax.bar(xd, y_qb, w, label="Qwen2.5-3B-Base (L34)", color="#4C78A8", edgecolor="white")
    ax.bar(xd + w, y_sm, w, label="SmolLM2-1.7B-Inst (L24)", color="#2CA02C", edgecolor="white")
    ax.text(0, 0.012, "0.00\n(All 3)", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#B22222")
    ax.set_xticks(xd)
    ax.set_xticklabels([lbl for _, lbl in decs], fontsize=7.5)
    ax.set_ylabel("Real GoEmotions Opposite Top-2 Recall (n=42)")
    ax.set_ylim(0.0, 0.42)
    ax.set_title("B. Opposite Mixed-Emotion Recall Across 7 Decoders:\n2D Circle = 0.00; Orth Resid, NNLS & W_U Recover Both!")
    ax.legend(frameon=True, facecolor="white", framealpha=0.90, edgecolor="none", loc="upper left", fontsize=7.6)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Controlled Two-Clause Opposite Sentences — Token Trajectory (Clause 1 -> Clause 2 -> Prompt Final)
    ax = axes[2]
    positions = [("clause1_end", "End of\nClause 1 (e1)"), ("clause2_end", "End of\nClause 2 (e2)"), ("prompt_final", "Final Prompt\nToken")]
    xp = np.arange(len(positions))
    w3 = 0.24
    # Show NNLS Both-in-Top2, Both-in-Top3, e1_in_T2, e2_in_T2 on Qwen2.5-3B-Instruct
    tt = qi["token_trajectory"]
    t2_nnls = [tt[p]["nnls_mixed"]["opposite_150_180"]["both_in_top2"] for p, _ in positions]
    t3_nnls = [tt[p]["nnls_mixed"]["opposite_150_180"]["both_in_top3"] for p, _ in positions]
    e1_rec = [tt[p]["opp_e1_top2_nnls"] for p, _ in positions]
    e2_rec = [tt[p]["opp_e2_top2_nnls"] for p, _ in positions]

    ax.bar(xp - w3, t2_nnls, w3, label="Both Opp in Top-2 (NNLS)", color="#2CA02C", edgecolor="white")
    ax.bar(xp, t3_nnls, w3, label="Both Opp in Top-3 (NNLS)", color="#72B7B2", edgecolor="white")
    ax.plot(xp, e1_rec, "o-", color="#4C78A8", lw=2.2, markersize=6, label="Clause-1 Emo (e1) in Top-2")
    ax.plot(xp, e2_rec, "D--", color="#E45756", lw=2.2, markersize=6, label="Clause-2 Emo (e2) in Top-2")
    for i_p in range(len(positions)):
        ax.text(xp[i_p] - w3, t2_nnls[i_p] + 0.02, f"{t2_nnls[i_p]:.2f}", ha="center", fontsize=8, fontweight="bold")
        ax.text(xp[i_p], t3_nnls[i_p] + 0.02, f"{t3_nnls[i_p]:.2f}", ha="center", fontsize=8)
    ax.set_xticks(xp)
    ax.set_xticklabels([lbl for _, lbl in positions], fontsize=8.3)
    ax.set_ylabel("Recall Rate on Controlled Opposite Pairs (n=12)")
    ax.set_ylim(0.0, 1.15)
    ax.set_title("C. Two-Clause Token Trajectory (Qwen2.5-Inst L30):\nPrompt Token Synthesizes Both Clauses via Superposition")
    ax.legend(frameon=True, facecolor="white", framealpha=0.90, edgecolor="none", loc="upper left", fontsize=7.4)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Figure 11 (Exp 15): Native Mixed-Emotion Representation Inside Pretrained LLMs — 2D Cancellation vs. High-D Non-Negative Superposition", fontsize=12.5, fontweight="bold", y=1.03)
    plt.tight_layout()
    save_both(fig, "fig11_llm_native_mixed_sparse.png")


if __name__ == "__main__":
    import sys
    targets = sys.argv[1:] if len(sys.argv) > 1 else ["9", "10", "11"]
    if "9" in targets:
        make_fig9()
    if "10" in targets:
        make_fig10()
    if "11" in targets:
        make_fig11()
