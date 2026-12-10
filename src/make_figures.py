"""
Generate publication-grade multi-panel figures summarizing all empirical discoveries
in Emotion Representation Geometry AutoResearch.
"""
import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = "/mnt/sda/ubuntu/lkx/papers/paper_con5/results/figures"
os.makedirs(OUT_DIR, exist_ok=True)
EXP = "/mnt/sda/ubuntu/lkx/papers/paper_con5/experiments"

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "figure.dpi": 180,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def load_json(path):
    with open(path) as f:
        return json.load(f)


def fig1_pareto_and_pca():
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.2))

    # --- Panel A: mE5-large V-Measure vs CD-r ---
    ax = axes[0, 0]
    mE5_items = [
        ("Pretrained", f"{EXP}/exp01_repro/mE5_pretrained_none/results.json", "#7f7f7f", "s"),
        ("CE-GPT", f"{EXP}/exp01_repro/mE5_ce_gpt/results.json", "#8c564b", "D"),
        ("SINCERE-GPT", f"{EXP}/exp01_repro/mE5_sincere_gpt/results.json", "#d62728", "o"),
        ("SINCERE-nGPT", f"{EXP}/exp01_repro/mE5_sincere_ngpt/results.json", "#ff7f0e", "o"),
        ("SoftCSE-GPT", f"{EXP}/exp01_repro/mE5_softcse_gpt/results.json", "#2ca02c", "^"),
        ("SoftCSE-nGPT", f"{EXP}/exp01_repro/mE5_softcse_ngpt/results.json", "#98df8a", "^"),
        ("Circular-GPT", f"{EXP}/exp01_repro/mE5_circular_gpt/results.json", "#1f77b4", "v"),
        ("Circular-nGPT", f"{EXP}/exp01_repro/mE5_circular_ngpt/results.json", "#17becf", "v"),
        ("DualGram-0.25", f"{EXP}/exp05_dual_geometry/mE5_dualgram_a0.25_ngpt/results.json", "#9467bd", "*"),
        ("DualGram-0.40", f"{EXP}/exp05_dual_geometry/mE5_dualgram_a0.40_ngpt/results.json", "#6b3fa0", "*"),
        ("DualGram-0.60", f"{EXP}/exp05_dual_geometry/mE5_dualgram_a0.60_ngpt/results.json", "#c5b0d5", "*"),
        ("BivarCirc-0.50", f"{EXP}/exp05_dual_geometry/mE5_bivarcirc_a0.50_ngpt/results.json", "#e377c2", "P"),
        ("RandomPerm", f"{EXP}/exp04_perm_control/mE5_circular_random_perm_1_ngpt/results.json", "#444444", "X"),
    ]
    offsets_a = {
        "Pretrained": (0.02, 0.01),
        "CE-GPT": (0.03, 0.02),
        "SINCERE-GPT": (-0.01, -0.045),
        "SINCERE-nGPT": (0.04, -0.028),
        "SoftCSE-GPT": (-0.18, 0.018),
        "SoftCSE-nGPT": (-0.08, -0.048),
        "Circular-GPT": (-0.26, -0.055),
        "Circular-nGPT": (-0.26, -0.095),
        "DualGram-0.25": (-0.28, 0.036),
        "DualGram-0.40": (-0.29, -0.025),
        "DualGram-0.60": (-0.11, 0.046),
        "BivarCirc-0.50": (-0.30, 0.010),
        "RandomPerm": (0.03, -0.012),
    }
    for label, path, color, marker in mE5_items:
        if not os.path.exists(path):
            continue
        d = load_json(path)
        x = d["metrics"]["cd_r_off"]
        y = d["metrics"]["v_measure"]
        sz = 180 if marker == "*" else (110 if marker in ("P", "X") else 75)
        ax.scatter(x, y, c=color, marker=marker, s=sz, edgecolors="black", linewidths=0.6, zorder=4)
        dx, dy = offsets_a.get(label, (0.02, 0.01))
        ax.annotate(label, (x, y), xytext=(x + dx, y + dy), fontsize=7.6,
                    arrowprops=dict(arrowstyle="-", color="gray", lw=0.6, alpha=0.7) if abs(dx) > 0.1 or abs(dy) > 0.03 else None)
    ax.set_ylim(0.34, 0.91)
    ax.set_xlim(-0.30, 0.98)
    ax.set_title("A. mE5-large (Emolit-12): Breaking the V-Measure vs. CD-r Dilemma")
    ax.set_xlabel("Circumplex Alignment (CD-r, off-diagonal)")
    ax.set_ylabel("Clustering Discriminability (V-Measure)")
    ax.grid(alpha=0.25, linestyle="--")

    # --- Panel B: Qwen3-Embedding-4B V-Measure vs CD-r ---
    ax = axes[0, 1]
    q_items = [
        ("Pretrained", f"{EXP}/exp01_repro/qwen3emb_pretrained/results.json", "#7f7f7f", "s"),
        ("CE-GPT", f"{EXP}/exp01_repro/qwen3emb_ce_gpt/results.json", "#8c564b", "D"),
        ("SINCERE-GPT", f"{EXP}/exp01_repro/qwen3emb_sincere_gpt/results.json", "#d62728", "o"),
        ("SINCERE-nGPT (5e-5)", f"{EXP}/exp01_repro/qwen3emb_sincere_ngpt/results.json", "#ffbb78", "o"),
        ("SINCERE-nGPT (5e-4)", f"{EXP}/exp05_ngpt_lr_ablation/qwen3emb_sincere_ngpt_lr5e4/results.json", "#ff7f0e", "o"),
        ("SoftCSE-GPT", f"{EXP}/exp01_repro/qwen3emb_softcse_gpt/results.json", "#2ca02c", "^"),
        ("Circular-GPT", f"{EXP}/exp01_repro/qwen3emb_circular_gpt/results.json", "#1f77b4", "v"),
        ("Circular-nGPT (5e-4)", f"{EXP}/exp05_ngpt_lr_ablation/qwen3emb_circular_ngpt_lr5e4/results.json", "#17becf", "v"),
        ("DualGram-0.25 (GPT)", f"{EXP}/exp05_dual_geometry/qwen3emb_dualgram_a0.25_gpt/results.json", "#9467bd", "*"),
        ("DualGram-0.40 (GPT)", f"{EXP}/exp05_dual_geometry/qwen3emb_dualgram_a0.40_gpt/results.json", "#6b3fa0", "*"),
        ("DualGram-0.60 (GPT)", f"{EXP}/exp05_dual_geometry/qwen3emb_dualgram_a0.60_gpt/results.json", "#c5b0d5", "*"),
        ("DualGram-0.25 (nGPT 5e-4)", f"{EXP}/exp05_ngpt_lr_ablation/qwen3emb_dual_gram_ngpt_lr5e4/results.json", "#e377c2", "*"),
    ]
    offsets_b = {
        "Pretrained": (0.02, 0.005),
        "CE-GPT": (-0.06, -0.038),
        "SINCERE-GPT": (-0.08, 0.015),
        "SINCERE-nGPT (5e-5)": (-0.13, -0.055),
        "SINCERE-nGPT (5e-4)": (0.01, 0.015),
        "SoftCSE-GPT": (-0.09, 0.020),
        "Circular-GPT": (-0.23, -0.008),
        "Circular-nGPT (5e-4)": (-0.31, -0.006),
        "DualGram-0.25 (GPT)": (-0.30, 0.022),
        "DualGram-0.40 (GPT)": (-0.33, -0.012),
        "DualGram-0.60 (GPT)": (-0.29, -0.038),
        "DualGram-0.25 (nGPT 5e-4)": (-0.36, -0.068),
    }
    pts = {}
    for label, path, color, marker in q_items:
        if not os.path.exists(path):
            continue
        d = load_json(path)
        x, y = d["metrics"]["cd_r_off"], d["metrics"]["v_measure"]
        pts[label] = (x, y)
        sz = 190 if marker == "*" else 80
        ax.scatter(x, y, c=color, marker=marker, s=sz, edgecolors="black", linewidths=0.6, zorder=4)
        dx, dy = offsets_b.get(label, (0.02, 0.01))
        ax.annotate(label, (x, y), xytext=(x + dx, y + dy), fontsize=7.5,
                    arrowprops=dict(arrowstyle="-", color="gray", lw=0.6, alpha=0.7) if abs(dx) > 0.12 or abs(dy) > 0.025 else None)
    ax.set_ylim(0.55, 0.89)
    ax.set_xlim(0.0, 0.96)
    # Draw arrow showing nGPT LR=5e-5 -> 5e-4 collapse!
    if "SINCERE-nGPT (5e-5)" in pts and "SINCERE-nGPT (5e-4)" in pts:
        x1, y1 = pts["SINCERE-nGPT (5e-5)"]
        x2, y2 = pts["SINCERE-nGPT (5e-4)"]
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="->", color="#ff7f0e", lw=1.6, ls="--"))
        ax.text(0.5*(x1+x2)-0.12, 0.5*(y1+y2)-0.028, "nGPT convergence\n(5e-5 -> 5e-4)", fontsize=7.5, color="#b85a00")
    ax.set_title("B. Qwen3-Embedding-4B (2560-D): Strict Pareto Dominance of DualGram")
    ax.set_xlabel("Circumplex Alignment (CD-r, off-diagonal)")
    ax.set_ylabel("Clustering Discriminability (V-Measure)")
    ax.grid(alpha=0.25, linestyle="--")

    # --- Panel C: PCA Dimensionality Reduction Curve on Qwen3-Embedding-4B ---
    ax = axes[1, 0]
    dims = ["2", "4", "8", "16", "32", "64", "full"]
    x_idx = np.arange(len(dims))
    curves = [
        ("SINCERE-GPT", f"{EXP}/exp01_repro/qwen3emb_sincere_gpt/results.json", "#d62728", "o-"),
        ("SoftCSE-GPT", f"{EXP}/exp01_repro/qwen3emb_softcse_gpt/results.json", "#2ca02c", "^-"),
        ("CircularCSE-GPT", f"{EXP}/exp01_repro/qwen3emb_circular_gpt/results.json", "#1f77b4", "v-"),
        ("DualGram-0.25 (GPT)", f"{EXP}/exp05_dual_geometry/qwen3emb_dualgram_a0.25_gpt/results.json", "#9467bd", "*-"),
        ("DualGram-0.40 (GPT)", f"{EXP}/exp05_dual_geometry/qwen3emb_dualgram_a0.40_gpt/results.json", "#6b3fa0", "s--"),
    ]
    for label, path, color, style in curves:
        if not os.path.exists(path):
            continue
        d = load_json(path)
        ys = [d["pca_curve"][k] for k in dims]
        ax.plot(x_idx, ys, style, color=color, lw=2.0, markersize=7 if "*" in style else 5.5, label=label)
    ax.set_xticks(x_idx)
    ax.set_xticklabels(dims)
    ax.set_title("C. PCA Dimensionality Reduction Robustness (Qwen3-Embedding-4B)")
    ax.set_xlabel("PCA Dimension")
    ax.set_ylabel("Spherical k-Means V-Measure")
    ax.legend(loc="lower right", frameon=True)
    ax.grid(alpha=0.25, linestyle="--")

    # --- Panel D: Independent Confirmatory Replication on GoEmotions-9 + mxbai ---
    ax = axes[1, 1]
    conf_models = [
        ("Pretrain", "mxbai_go9_pretrained"),
        ("SINCERE", "mxbai_go9_sincere_gpt"),
        ("SoftCSE", "mxbai_go9_softcse_gpt"),
        ("Circular", "mxbai_go9_circular_gpt"),
        ("Dual-0.25", "mxbai_go9_dualgram025_gpt"),
        ("RandPerm", "mxbai_go9_circular_perm_gpt"),
    ]
    labels_x, vms, cds, pca2s, xfer_lps = [], [], [], [], []
    for lbl, folder in conf_models:
        p = f"{EXP}/exp08_goemotions_confirmatory/{folder}/results.json"
        if not os.path.exists(p):
            continue
        d = load_json(p)
        labels_x.append(lbl)
        vms.append(d["go9_metrics"]["v_measure"])
        cds.append(max(d["go9_metrics"]["cd_r_off"], -0.2))
        pca2s.append(d["go9_pca_curve"]["2"])
        xfer_lps.append(d["emolit12_transfer"]["seen9_lp_acc"])
    xi = np.arange(len(labels_x))
    w = 0.2
    ax.bar(xi - 1.5*w, vms, w, label="Go9 V-Measure", color="#4e79a7")
    ax.bar(xi - 0.5*w, cds, w, label="Go9 CD-r", color="#f28e2b")
    ax.bar(xi + 0.5*w, pca2s, w, label="Go9 PCA2-VM", color="#59a14f")
    ax.bar(xi + 1.5*w, xfer_lps, w, label="Emolit12 Xfer LP", color="#b07aa1")
    ax.axhline(0, color="black", lw=0.7)
    ax.set_xticks(xi)
    ax.set_xticklabels(labels_x, rotation=15)
    ax.set_title("D. Confirmatory Replication: GoEmotions-9 (Reddit) + mxbai-large")
    ax.set_ylabel("Score")
    ax.legend(loc="upper right", ncol=2, fontsize=7.8)
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/fig1_pareto_and_pca.png", bbox_inches="tight")
    plt.close()


def fig2_layer_phase_and_spectral_routing():
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

    # --- Panel A: Contrastive Encoders Layer Phase Transition ---
    ax = axes[0]
    for name, path, c_cd, c_lp in [
        ("mE5-large", f"{EXP}/exp02_pretrained_probe/mE5_raw/layer_probe_results.json", "#1f77b4", "#aec7e8"),
        ("mxbai-large", f"{EXP}/exp02_pretrained_probe/mxbai_raw/layer_probe_results.json", "#d62728", "#ff9896"),
    ]:
        df = pd.DataFrame(load_json(path))
        sub = df[(df["pool"] == "mean") & (df["transform"] == "centered")].sort_values("layer")
        ax.plot(sub["layer_frac"], sub["cd_r_off"], "-", color=c_cd, lw=2.2, label=f"{name} CD-r")
        sub_lp = sub[sub["lp_acc"].notna()]
        ax.plot(sub_lp["layer_frac"], sub_lp["lp_acc"], "--o", color=c_lp, lw=1.7, markersize=4, label=f"{name} LP Acc")
    ax.axvspan(0.62, 0.88, color="#ffd700", alpha=0.14, label="Geometric phase transition")
    ax.set_title("A. Encoders: Recognition Precedes Circumplex")
    ax.set_xlabel("Relative Layer Depth (l / L)")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.02)
    ax.legend(loc="lower right", fontsize=7.6)
    ax.grid(alpha=0.25, linestyle="--")

    # --- Panel B: Qwen2.5-3B Base Raw vs Prompted Layer Trajectory ---
    ax = axes[1]
    d_raw = pd.DataFrame(load_json(f"{EXP}/exp02_pretrained_probe/qwen25_3b_base_raw/layer_probe_results.json"))
    d_prm = pd.DataFrame(load_json(f"{EXP}/exp02_pretrained_probe/qwen25_3b_base_prompt/layer_probe_results.json"))
    sr = d_raw[(d_raw["pool"] == "last") & (d_raw["transform"] == "centered")].sort_values("layer")
    sp = d_prm[(d_prm["pool"] == "last") & (d_prm["transform"] == "centered")].sort_values("layer")
    ax.plot(sr["layer"], sr["cd_r_off"], "--", color="#7f7f7f", lw=1.8, label="Raw text: CD-r")
    ax.plot(sp["layer"], sp["cd_r_off"], "-", color="#1f77b4", lw=2.4, label="Emotion prompt: CD-r")
    ax.plot(sp["layer"], sp["v_measure"], "-", color="#2ca02c", lw=2.0, label="Emotion prompt: V-Measure")
    ax.plot(sp["layer"], sp["cyclic_kendall_tau"], ":", color="#9467bd", lw=2.2, label="Emotion prompt: Cyclic τ (→1.00)")
    ax.axvspan(24, 32, color="#ffd700", alpha=0.14, label="L24→L32 routing transition")
    ax.set_title("B. Qwen2.5-3B (Base): Prompt-Activated Circumplex")
    ax.set_xlabel("Transformer Layer (0–36)")
    ax.set_ylabel("Score")
    ax.set_ylim(-0.1, 1.05)
    ax.legend(loc="upper left", fontsize=7.5)
    ax.grid(alpha=0.25, linestyle="--")

    # --- Panel C: Architectural Spectral Inversion (ABTT-3 / ABTT-10) ---
    ax = axes[2]
    transforms = ["raw", "centered", "abtt_3", "abtt_10"]
    xi = np.arange(len(transforms))
    specs = [
        ("mE5-large (mean, L24)", f"{EXP}/exp02_pretrained_probe/mE5_raw/layer_probe_results.json", "mean", 24, "#1f77b4", "o-"),
        ("mxbai-large (mean, L24)", f"{EXP}/exp02_pretrained_probe/mxbai_raw/layer_probe_results.json", "mean", 24, "#17becf", "s-"),
        ("Qwen2.5-3B Raw (last, L36)", f"{EXP}/exp02_pretrained_probe/qwen25_3b_base_raw/layer_probe_results.json", "last", 36, "#d62728", "^-"),
        ("Qwen2.5-3B Prompt (last, L36)", f"{EXP}/exp02_pretrained_probe/qwen25_3b_base_prompt/layer_probe_results.json", "last", 36, "#9467bd", "D--"),
    ]
    for lbl, path, pt, lyr, col, sty in specs:
        df = pd.DataFrame(load_json(path))
        vals = [df[(df["pool"] == pt) & (df["layer"] == lyr) & (df["transform"] == t)]["cd_r_off"].values[0] for t in transforms]
        ax.plot(xi, vals, sty, color=col, lw=2.2, markersize=6.5, label=lbl)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(xi)
    ax.set_xticklabels(["Raw", "Centered", "ABTT-3\n(-Top 3 PCs)", "ABTT-10\n(-Top 10 PCs)"])
    ax.set_title("C. Spectral Inversion & Dynamic Routing")
    ax.set_ylabel("Circumplex Alignment (CD-r)")
    ax.set_ylim(-0.55, 0.92)
    ax.legend(loc="lower left", fontsize=7.5)
    ax.grid(alpha=0.25, linestyle="--")

    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/fig2_layer_phase_and_spectral_routing.png", bbox_inches="tight")
    plt.close()


def fig3_static_vs_confusion_and_mixed():
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.9))

    # --- Panel A: Static CD-r vs Functional Confusion CD-r vs OOD GoEmotions CD-r (mE5) ---
    ax = axes[0]
    models = [
        ("Pretrain", f"{EXP}/exp01_repro/mE5_pretrained_none/results.json"),
        ("CE-GPT", f"{EXP}/exp01_repro/mE5_ce_gpt/results.json"),
        ("SINCERE\n(GPT)", f"{EXP}/exp01_repro/mE5_sincere_gpt/results.json"),
        ("SoftCSE\n(nGPT)", f"{EXP}/exp01_repro/mE5_softcse_ngpt/results.json"),
        ("DualGram\n(α=0.25)", f"{EXP}/exp05_dual_geometry/mE5_dualgram_a0.25_ngpt/results.json"),
        ("Circular\n(nGPT)", f"{EXP}/exp01_repro/mE5_circular_ngpt/results.json"),
        ("RandPerm\n(nGPT)", f"{EXP}/exp04_perm_control/mE5_circular_random_perm_1_ngpt/results.json"),
    ]
    lbls, st_cd, cf_cd, ood_cd = [], [], [], []
    for lbl, p in models:
        if not os.path.exists(p):
            continue
        d = load_json(p)
        lbls.append(lbl)
        st_cd.append(d["metrics"]["cd_r_off"])
        cf_cd.append(d["metrics"]["conf_cd_r"])
        ood_cd.append(d["goemotions"]["seen9_cd_r_off"])
    xi = np.arange(len(lbls))
    w = 0.25
    ax.bar(xi - w, st_cd, w, label="Static Centroid CD-r (Emolit-12)", color="#4e79a7")
    ax.bar(xi, cf_cd, w, label="Functional Confusion CD-r (Emolit-12)", color="#e15759")
    ax.bar(xi + w, ood_cd, w, label="OOD Transfer CD-r (GoEmotions-9)", color="#59a14f")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(xi)
    ax.set_xticklabels(lbls, fontsize=8.5)
    ax.set_title("A. Static vs. Functional/Confusion & OOD Geometry (mE5-large)")
    ax.set_ylabel("Circumplex Correlation (r)")
    ax.set_ylim(-0.35, 1.08)
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    # --- Panel B: Real GoEmotions Mixed-Emotion Antipodal Cancellation & Bivariate Recovery ---
    ax = axes[1]
    mix_models = [
        ("SINCERE\n(ρ≈-0.09)", f"{EXP}/exp01_repro/mE5_sincere_ngpt/results.json"),
        ("SoftCSE\n(ρ≈-0.15)", f"{EXP}/exp01_repro/mE5_softcse_ngpt/results.json"),
        ("BivarCirc\n(ρ=0.00)", f"{EXP}/exp05_dual_geometry/mE5_bivarcirc_a0.35_ngpt/results.json"),
        ("DualGram\n(ρ=-0.32)", f"{EXP}/exp05_dual_geometry/mE5_dualgram_a0.25_ngpt/results.json"),
        ("Circular\n(ρ=-1.00)", f"{EXP}/exp01_repro/mE5_circular_ngpt/results.json"),
    ]
    mlbls, adj_top2, opp_top2, opp_bpos, opp_spur = [], [], [], [], []
    for lbl, p in mix_models:
        if not os.path.exists(p):
            continue
        d = load_json(p)
        mix = d["goemotions"]["mixed_emotions"]
        mlbls.append(lbl)
        adj_top2.append(mix["adjacent_30_60"]["both_in_top2"])
        opp_top2.append(mix["opposite_150_180"]["both_in_top2"])
        opp_bpos.append(mix["opposite_150_180"]["both_positive_rate"])
        opp_spur.append(mix["opposite_150_180"]["spurious_top1_rate"])
    xi = np.arange(len(mlbls))
    w = 0.2
    ax.bar(xi - 1.5*w, adj_top2, w, label="Adjacent (30–60°) Top2-Both", color="#76b7b2")
    ax.bar(xi - 0.5*w, opp_top2, w, label="Opposite (150–180°) Top2-Both", color="#d62728")
    ax.bar(xi + 0.5*w, opp_bpos, w, label="Opposite Both-Positive Rate", color="#9467bd")
    ax.bar(xi + 1.5*w, opp_spur, w, label="Opposite Spurious Top-1 (↓ better)", color="#bab0ac")
    ax.set_xticks(xi)
    ax.set_xticklabels(mlbls, fontsize=8.5)
    ax.set_title("B. Mixed-Emotion Compositionality Split (420 Real GoEmotions Pairs)")
    ax.set_ylabel("Rate / Proportion")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="upper right", fontsize=7.8)
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/fig3_static_vs_confusion_and_mixed.png", bbox_inches="tight")
    plt.close()


def fig4_causal_steering_and_appraisal():
    base = load_json(f"{EXP}/exp06_causal_appraisal/qwen25_3b_base/causal_appraisal_results.json")
    inst = load_json(f"{EXP}/exp06_causal_appraisal/qwen25_3b_inst/causal_appraisal_results.json")
    labels = inst["label_order"]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7))

    # --- Panel A: Causal Steering Transfer Matrix Heatmap (Instruct L34 beta=1.0) ---
    ax = axes[0]
    T = np.array(inst["layers"]["34"]["causal_by_beta"]["1.0"]["T_mat"])
    vmax = np.percentile(np.abs(T), 96)
    im = ax.imshow(T, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_title("A. Causal Steering Transfer Δlog P (Qwen2.5-3B-Inst L34)")
    ax.set_xlabel("Target Emotion Token (Readout)")
    ax.set_ylabel("Steered Source Emotion Vector")
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Δ log P (nats)", fontsize=8.5)

    # --- Panel B: Synchronized Layer-wise Emergence (Base vs Instruct) ---
    ax = axes[1]
    lyrs = [18, 24, 30, 34]
    b_ccd = [base["layers"][str(l)]["causal_by_beta"]["1.0"]["causal_sym_cd_r"] for l in lyrs]
    i_ccd = [inst["layers"][str(l)]["causal_by_beta"]["1.0"]["causal_sym_cd_r"] for l in lyrs]
    b_bind = [0.5*(base["layers"][str(l)]["dual_appraisal"]["rep_bind_A"] + base["layers"][str(l)]["dual_appraisal"]["rep_bind_B"]) for l in lyrs]
    i_bind = [0.5*(inst["layers"][str(l)]["dual_appraisal"]["rep_bind_A"] + inst["layers"][str(l)]["dual_appraisal"]["rep_bind_B"]) for l in lyrs]
    i_wu = [inst["layers"][str(l)]["spectral_W_U"]["mean_pc_rank"] for l in lyrs]

    ax.plot(lyrs, i_ccd, "o-", color="#d62728", lw=2.2, label="Instruct Causal CD-r (sym)")
    ax.plot(lyrs, b_ccd, "o--", color="#ff9896", lw=1.8, label="Base Causal CD-r (sym)")
    ax.plot(lyrs, b_bind, "s-", color="#1f77b4", lw=2.2, label="Base Dual-Appraisal Bind Acc")
    ax.plot(lyrs, i_bind, "s--", color="#aec7e8", lw=1.8, label="Instruct Dual-Appraisal Bind Acc")
    ax.plot(lyrs, i_wu, "^:", color="#2ca02c", lw=2.0, label="W_U Spectral Rank (↓ = head)")
    ax.axhline(0.5, color="gray", lw=0.8, ls=":")
    ax.set_xticks(lyrs)
    ax.set_title("B. Synchronized Causal & Appraisal Phase Transition")
    ax.set_xlabel("Layer Index (out of 36)")
    ax.set_ylabel("Metric Value")
    ax.set_ylim(-0.2, 1.06)
    ax.legend(loc="lower right", fontsize=7.5)
    ax.grid(alpha=0.25, linestyle="--")

    # --- Panel C: Static Steering Cosine vs Causal Log-Odds Transfer (Instruct L34) ---
    ax = axes[2]
    S = np.array(inst["layers"]["34"]["static_sim"])
    off = ~np.eye(len(labels), dtype=bool)
    xs = S[off]
    ys = T[off]
    r_val = inst["layers"]["34"]["causal_by_beta"]["1.0"]["static_vs_causal_r"]
    ax.scatter(xs, ys, c="#1f77b4", alpha=0.72, s=36, edgecolors="white", linewidths=0.4)
    m_fit, b_fit = np.polyfit(xs, ys, 1)
    xline = np.linspace(xs.min(), xs.max(), 50)
    ax.plot(xline, m_fit * xline + b_fit, "r-", lw=1.8, label=f"Linear fit (r = {r_val:.3f})")
    ax.axhline(0, color="gray", lw=0.8, ls="--")
    ax.axvline(0, color="gray", lw=0.8, ls="--")
    ax.set_title("C. Static Steering Cosine Predicts Causal Transfer")
    ax.set_xlabel("Static Steering Vector Cosine cos(v_a, v_b)")
    ax.set_ylabel("Causal Transfer T(a → b) [Δ log P]")
    ax.legend(loc="upper left", fontsize=8.5)
    ax.grid(alpha=0.25, linestyle="--")

    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/fig4_causal_steering_and_appraisal.png", bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    fig1_pareto_and_pca()
    print("Saved fig1_pareto_and_pca.png")
    fig2_layer_phase_and_spectral_routing()
    print("Saved fig2_layer_phase_and_spectral_routing.png")
    fig3_static_vs_confusion_and_mixed()
    print("Saved fig3_static_vs_confusion_and_mixed.png")
    fig4_causal_steering_and_appraisal()
    print("Saved fig4_causal_steering_and_appraisal.png")
