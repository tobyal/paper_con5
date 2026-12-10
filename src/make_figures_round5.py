"""
Generate Round-5 publication-grade figures (Fig 12, Fig 13, Fig 14, Fig 15):
  - Fig 12 (Exp 16): Per-Annotator Mixed Emotions, Emotion Absence vs. Opposite Coexistence,
                     Continuous Intensity V-Shaped 2D Cancellation (single vs. multi prompt),
                     and Causal Inference-Time LEACE Erasure Double Dissociation!
  - Fig 13 (Exp 17): True Unsupervised Overcomplete Top-K SAE (8192 latents, K=32, zero labels):
                     Disjoint Modules + Circumplex Decoder (CD-r=+0.732), Zero-Shot Per-Rater
                     Opposite Coactivation (52.2% vs 10.5% Neutral), and 17.75x Selective Causal Ablation!
  - Fig 14 (Exp 18): Task-Controlled Concept Geometry & Shared Coordinate Frame across 10 Tasks
                     (1D Bipolar Collapse under Valence, 85-deg Rotation under Arousal, Multi-Emo
                     Expansion, Topic/Syntax Controls, and Experience/Expression/Perception)!
  - Fig 15 (Exp 19 & 20): Strict Held-Out & Energy-Matched Head Specificity Audit + GQA Bus vs.
                          Anti-Bus (Exp 19), Core-vs-Boundary Geometry & Fair Readout Audit (Exp 20A),
                          and Matched-ΔlogP Prefill-Only vs. Nucleus-Sampling Steering Audit (Exp 20B)!
"""
import json
import os
import shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = r"e:\0_antigravity_projects\paper_con5\results\round5"
OUT_LOCAL = r"e:\0_antigravity_projects\paper_con5\results\figures"
OUT_ART = r"C:\Users\tobyal\.gemini\antigravity\brain\bc98c0a7-5076-4271-94aa-3662478258a8"
os.makedirs(OUT_LOCAL, exist_ok=True)

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 10.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.8,
    "legend.fontsize": 8.0,
    "xtick.labelsize": 8.3,
    "ytick.labelsize": 8.3,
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


def make_fig12():
    d = json.load(open(os.path.join(ROOT, "exp16_per_rater_mixed_leace.json")))["models"]
    qi = d["qwen25_3b_inst_L30"]
    qb = d["qwen25_3b_base_L30"]
    sm = d["smollm2_1.7b_inst_L22"]

    fig, axes = plt.subplots(1, 3, figsize=(17.6, 5.1))

    # Panel A: AUC Separability (OppCoex vs Neutral & OppCoex vs Inter-Rater Disagreement) in 2D vs Orth Residual!
    ax = axes[0]
    m_list = [("Qwen2.5-3B\nInstruct", qi), ("Qwen2.5-3B\nBase", qb), ("SmolLM2-1.7B\nInstruct", sm)]
    x = np.arange(len(m_list))
    w = 0.20
    auc_n_2d = [m["by_prompt_mode"]["single"]["separability_auc"]["opp_coexist_vs_neutral_2d_auc"] for _, m in m_list]
    auc_n_or = [m["by_prompt_mode"]["single"]["separability_auc"]["opp_coexist_vs_neutral_orth_auc"] for _, m in m_list]
    auc_d_2d = [m["by_prompt_mode"]["single"]["separability_auc"]["opp_coexist_vs_opp_disagree_2d_auc"] for _, m in m_list]
    auc_d_or = [m["by_prompt_mode"]["single"]["separability_auc"]["opp_coexist_vs_opp_disagree_orth_auc"] for _, m in m_list]

    ax.bar(x - 1.5 * w, auc_n_2d, w, label="OppCoex vs Neutral (2D Circle)", color="#F28E8C", edgecolor="white")
    ax.bar(x - 0.5 * w, auc_n_or, w, label="OppCoex vs Neutral (Orth Resid)", color="#C62828", edgecolor="white")
    ax.bar(x + 0.5 * w, auc_d_2d, w, label="OppCoex vs Disagree (2D Circle)", color="#9ECAE1", edgecolor="white")
    ax.bar(x + 1.5 * w, auc_d_or, w, label="OppCoex vs Disagree (Orth Resid)", color="#1F5AA6", edgecolor="white")
    ax.axhline(0.5, color="gray", ls=":", lw=1.1)
    for i in range(len(m_list)):
        ax.text(x[i] - 0.5 * w, auc_n_or[i] + 0.015, f"{auc_n_or[i]:.2f}", ha="center", fontsize=7.8, fontweight="bold", color="#8B0000")
        ax.text(x[i] + 1.5 * w, auc_d_or[i] + 0.015, f"{auc_d_or[i]:.2f}", ha="center", fontsize=7.8, fontweight="bold", color="#1F5AA6")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for lbl, _ in m_list])
    ax.set_ylabel("5-Fold CV Linear Probe ROC-AUC")
    ax.set_ylim(0.25, 1.13)
    ax.set_title("A. 2D Circle Conflates Absence & Opposite Coexistence;\nOrthogonal Residual Separates Both (AUC ≈ 0.95)")
    ax.legend(frameon=True, facecolor="white", framealpha=0.90, edgecolor="none", loc="upper right", fontsize=7.1)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Continuous Intensity Mixing Trajectory (100/0 -> 50/50 -> 0/100) — Single vs Multi Prompt!
    ax = axes[1]
    steps = [0, 1, 2, 3, 4]
    slbls = ["100/0\n(Pure e1)", "75/25", "50/50\n(Equal Mix)", "25/75", "0/100\n(Pure e2)"]
    t_s = qi["by_prompt_mode"]["single"]["intensity_trajectory"]
    t_m = qi["by_prompt_mode"]["multi"]["intensity_trajectory"]
    t_b = qb["by_prompt_mode"]["single"]["intensity_trajectory"]

    ax.plot(steps, [t_s[f"step_{s}"]["norm2d"] for s in steps], "o-", color="#E45756", lw=2.5, markersize=6, label="Single-Prompt 2D Norm (Inst)")
    ax.plot(steps, [t_b[f"step_{s}"]["norm2d"] for s in steps], "o:", color="#F58518", lw=1.8, markersize=5, label="Single-Prompt 2D Norm (Base)")
    ax.plot(steps, [t_s[f"step_{s}"]["norm_orth"] for s in steps], "D-", color="#2CA02C", lw=2.4, markersize=6, label="Single-Prompt Orth Norm (Inst)")
    ax.plot(steps, [t_m[f"step_{s}"]["norm2d"] for s in steps], "s--", color="#4C78A8", lw=2.2, markersize=6, label="Multi-Prompt 2D Norm (Inst)")
    ax.axhline(1.0, color="gray", ls=":", lw=1.0)
    ax.annotate("V-Shaped 2D Cancellation\n(0.54× at 50/50!)", xy=(2, t_s["step_2"]["norm2d"]), xytext=(0.15, 0.56),
                fontsize=7.6, fontweight="bold", color="#B22222",
                arrowprops=dict(arrowstyle="->", color="#B22222", lw=1.0))
    ax.annotate("Multi-Prompt Eliminates\n2D Cancellation (1.07×)!", xy=(2, t_m["step_2"]["norm2d"]), xytext=(2.15, 1.18),
                fontsize=7.5, fontweight="bold", color="#1F5AA6",
                arrowprops=dict(arrowstyle="->", color="#1F5AA6", lw=1.0))
    ax.set_xticks(steps)
    ax.set_xticklabels(slbls, fontsize=8.0)
    ax.set_ylabel("Norm Ratio Relative to Pure Endpoints")
    ax.set_ylim(0.45, 1.32)
    ax.set_title("B. Continuous Intensity Trajectory (Opposite Pairs):\nTask-Dependent Switching of 2D Cancellation")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", loc="lower right", fontsize=7.2)
    ax.grid(alpha=0.25)

    # Panel C: Causal Inference-Time LEACE Erasure Double Dissociation (Qwen2.5 Inst & Base at L30!)
    ax = axes[2]
    conds = [("intact", "Intact"), ("causal_RAND_2D_ctrl", "Rand-2D\nCtrl"), ("causal_LEACE_1D_valence", "LEACE-1D\nValence"), ("causal_LEACE_2D_circumplex", "LEACE-2D\nCircle")]
    xc = np.arange(len(conds))
    wc = 0.20
    ci = qi["causal_leace"]; cb = qb["causal_leace"]
    ax.bar(xc - 1.5 * wc, [ci[k]["single_zs_acc"] for k, _ in conds], wc, label="Inst Single Acc ↓", color="#4C78A8", edgecolor="white")
    ax.bar(xc - 0.5 * wc, [ci[k]["single_err_opp_rate"] for k, _ in conds], wc, label="Inst Opp-Err Rate ↑", color="#F58518", edgecolor="white")
    ax.bar(xc + 0.5 * wc, [ci[k]["ctrl_simul_opp_t2"] for k, _ in conds], wc, label="Inst CtrlOpp Top-2 ↑", color="#2CA02C", edgecolor="white")
    ax.bar(xc + 1.5 * wc, [cb[k]["ctrl_simul_opp_t2"] for k, _ in conds], wc, label="Base CtrlOpp Top-2 ↑", color="#17BECF", edgecolor="white")
    for i_c in range(len(conds)):
        v_i = ci[conds[i_c][0]]["ctrl_simul_opp_t2"]
        v_b = cb[conds[i_c][0]]["ctrl_simul_opp_t2"]
        ax.text(xc[i_c] + 0.5 * wc, v_i + 0.02, f"{v_i:.2f}", ha="center", fontsize=7.4, fontweight="bold", color="#1B5E20")
        ax.text(xc[i_c] + 1.5 * wc, v_b + 0.02, f"{v_b:.2f}", ha="center", fontsize=7.4, fontweight="bold", color="#006677")
    ax.set_xticks(xc)
    ax.set_xticklabels([lbl for _, lbl in conds], fontsize=8.0)
    ax.set_ylabel("Accuracy / Rate (L30 Inference-Time Hook)")
    ax.set_ylim(0.0, 1.15)
    ax.set_title("C. Causal LEACE Erasure (Qwen2.5 L30):\nErasing 1D/2D Hurts Single Acc Yet Boosts Opposite Mixed!")
    ax.legend(frameon=True, facecolor="white", framealpha=0.90, edgecolor="none", loc="upper left", fontsize=7.2, ncol=2)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Figure 12 (Exp 16): Per-Annotator Mixed Emotions, Continuous Intensity Cancellation, and Causal LEACE Double Dissociation", fontsize=12.2, fontweight="bold", y=1.03)
    plt.tight_layout()
    save_both(fig, "fig12_per_rater_mixed_leace.png")


def make_fig13():
    d = json.load(open(os.path.join(ROOT, "exp17_unsupervised_sae_results.json")))
    ms = d["module_stats"]
    ab = d["causal_module_ablation"]
    cs = d["compositional_steering"]

    fig, axes = plt.subplots(1, 3, figsize=(17.6, 5.0))

    # Panel A: Unsupervised SAE Module Properties & Per-Rater Opposite Top-2 Comparison
    ax = axes[0]
    cats = ["Full-D\nCosine", "Native W_U\nLogits", "Unsup SAE\nModules\n(Disagree)", "Unsup SAE\nModules\n(Coexist)", "Unsup SAE\nModules\n(CtrlOpp)"]
    t2s = [
        d["mixed_eval_fullcos_coexist"]["opposite_150_180"]["both_in_top2"],
        d["mixed_eval_wu_coexist"]["opposite_150_180"]["both_in_top2"],
        d["mixed_eval_sae_modules_disagree"]["opposite_150_180"]["both_in_top2"],
        d["mixed_eval_sae_modules_coexist"]["opposite_150_180"]["both_in_top2"],
        d["mixed_eval_sae_modules_ctrl"]["opposite_150_180"]["both_in_top2"],
    ]
    t3s = [
        d["mixed_eval_fullcos_coexist"]["opposite_150_180"]["both_in_top3"],
        d["mixed_eval_wu_coexist"]["opposite_150_180"]["both_in_top3"],
        d["mixed_eval_sae_modules_disagree"]["opposite_150_180"]["both_in_top3"],
        d["mixed_eval_sae_modules_coexist"]["opposite_150_180"]["both_in_top3"],
        d["mixed_eval_sae_modules_ctrl"]["opposite_150_180"]["both_in_top3"],
    ]
    x = np.arange(len(cats))
    w = 0.35
    ax.bar(x - w / 2, t2s, w, label="Both Opp in Top-2", color="#2CA02C", edgecolor="white")
    ax.bar(x + w / 2, t3s, w, label="Both Opp in Top-3", color="#72B7B2", edgecolor="white")
    for i in range(len(cats)):
        ax.text(x[i] - w / 2, t2s[i] + 0.012, f"{t2s[i]:.3f}", ha="center", fontsize=7.6, fontweight="bold")
        ax.text(x[i] + w / 2, t3s[i] + 0.012, f"{t3s[i]:.3f}", ha="center", fontsize=7.4)
    ax.text(0.03, 0.96,
            f"100% Unsupervised TopK-SAE (8192, K=32):\nVal R²={d['sae_stats']['val_r2']:.3f} | Decoder CD-r={ms['decoder_circumplex_cd_r']:+.3f}\n"
            f"Jaccard: Adj={ms['jaccard_adj']:.3f}, Opp={ms['jaccard_opp']:.3f}\n"
            f"Opp Both-Fire: {ms['opp_coex_both_fire_rate']*100:.1f}% vs Neutral {ms['neutral_opp_pair_both_fire_rate']*100:.1f}%",
            transform=ax.transAxes, va="top", fontsize=7.6,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cccccc", alpha=0.92))
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=7.8)
    ax.set_ylabel("Opposite Dual-Emotion Recall")
    ax.set_ylim(0.0, 0.68)
    ax.set_title("A. Unsupervised SAE Modules Beat FullCos & W_U\non Real Per-Rater Opposite Coexistence (n=159)")
    ax.legend(frameon=False, loc="upper right", fontsize=7.8)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: 17.75x Selective Causal Module Ablation (Zero 16/8192 = 0.2% Latents at L30!)
    ax = axes[1]
    emos = ["joy", "sadness", "anger", "fear", "love", "calmness"]
    xe = np.arange(len(emos) + 1)
    t_dr = [ab[e]["target_logp_drop"] for e in emos] + [ab["random_16_active_ctrl"]["mean_true_logp_drop"]]
    o_dr = [ab[e]["other_mean_drop"] for e in emos] + [0.0]
    w2 = 0.36
    ax.bar(xe - w2 / 2, t_dr, w2, label="Target Emotion ΔlogP", color="#E45756", edgecolor="white")
    ax.bar(xe[:-1] + w2 / 2, o_dr[:-1], w2, label="Non-Target Emotions ΔlogP", color="#4C78A8", edgecolor="white")
    ax.axhline(0, color="black", lw=0.8)
    for i in range(len(emos)):
        ax.text(xe[i] - w2 / 2, t_dr[i] - 0.14, f"{t_dr[i]:.2f}", ha="center", fontsize=7.5, fontweight="bold", color="#8B0000")
    ax.text(xe[-1] - w2 / 2, 0.08, f"{t_dr[-1]:+.2f}", ha="center", fontsize=7.5)
    ax.set_xticks(xe)
    ax.set_xticklabels([e.capitalize() for e in emos] + ["Rand-16\nCtrl"], fontsize=8.0)
    ax.set_ylabel("Next-Token ΔlogP Under Zero-Ablation (16/8192 Latents)")
    ax.set_ylim(-2.85, 0.45)
    ax.set_title(f"B. Selective Causal Ablation (0.2% of SAE Latents):\nMean Target = {ab['summary']['mean_target_drop']:.2f} vs Other = {ab['summary']['mean_other_drop']:+.2f} ({ab['summary']['selectivity_ratio']:.1f}×)")
    ax.legend(frameon=False, loc="lower left", fontsize=8.0)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Compositional Opposite Steering — Next-Token Success vs Free-Text Generation Limit!
    ax = axes[2]
    m_ord = [("1_Primal_Sum", "Primal\nSum"), ("2_OrthResid_Sum", "OrthResid\nSum"), ("3_Dual_WU_Sum", "Dual W_U\nSum"), ("4_Unsup_SAE_Mod_Sum", "Unsup SAE\nMod Sum")]
    xm = np.arange(len(m_ord))
    w3 = 0.25
    ax.bar(xm - w3, [cs[k]["nt_both_in_top3"] for k, _ in m_ord], w3, label="Next-Token Both in Top-3", color="#4C78A8", edgecolor="white")
    ax.bar(xm, [cs[k]["gen_ext_t3"] for k, _ in m_ord], w3, label="Free-Text mE5 Top-3 (Raw)", color="#F58518", edgecolor="white")
    ax.bar(xm + w3, [cs[k]["gen_masked_t3"] for k, _ in m_ord], w3, label="Free-Text mE5 Top-3 (Masked)", color="#E45756", edgecolor="white")
    for i_m, (k, _) in enumerate(m_ord):
        ax.text(xm[i_m] - w3, cs[k]["nt_both_in_top3"] + 0.02, f"{cs[k]['nt_both_in_top3']:.2f}", ha="center", fontsize=7.8, fontweight="bold")
        ax.text(xm[i_m] + w3, cs[k]["gen_masked_t3"] + 0.02, f"{cs[k]['gen_masked_t3']:.2f}", ha="center", fontsize=7.6)
    ax.set_xticks(xm)
    ax.set_xticklabels([lbl for _, lbl in m_ord], fontsize=8.2)
    ax.set_ylabel("Bittersweet Opposite-Pair Top-3 Rate (6 Pairs)")
    ax.set_ylim(0.0, 0.88)
    ax.set_title("C. Negative / Boundary Finding — Static Vector Sums:\nBoost Next-Token Pairs Yet Fail Free-Text Generation")
    ax.legend(frameon=True, facecolor="white", framealpha=0.90, edgecolor="none", loc="upper left", fontsize=7.6)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Figure 13 (Exp 17): True Unsupervised Top-K SAE Emotion Modules — Disjoint Coactivation, 17.8× Causal Selectivity & Static Steering Limit", fontsize=12.1, fontweight="bold", y=1.03)
    plt.tight_layout()
    save_both(fig, "fig13_unsupervised_sae_modules.png")


def make_fig14():
    d = json.load(open(os.path.join(ROOT, "exp18_task_controlled_geom.json")))["models"]
    qi = d["qwen25_3b_inst"]["layers"]["30"]
    sm = d["smollm2_1.7b_inst"]["layers"]["24"]

    fig, axes = plt.subplots(1, 3, figsize=(17.8, 5.2))

    order = [
        ("raw_text_end", "Raw\nEnd"),
        ("ctrl_syntax", "Ctrl\nSyntax"),
        ("ctrl_topic", "Ctrl\nTopic"),
        ("task_valence", "Task\nValence"),
        ("task_arousal", "Task\nArousal"),
        ("task_multi_emo", "Task\nMultiEmo"),
        ("task_single_emo", "Task\nSingleEmo"),
        ("persp_experience", "Persp\nExper."),
        ("persp_expression", "Persp\nExpress."),
        ("persp_perception", "Persp\nPercept."),
    ]
    x = np.arange(len(order))

    # Panel A: 2D Circularity (Procrustes R² & WinPol-r) vs 1D Collapse (PC1%) across 10 Tasks (Qwen2.5 L30)
    ax = axes[0]
    w = 0.27
    ts = qi["tasks"]
    ax.bar(x - w, [ts[k]["proc_r2"] for k, _ in order], w, label="Procrustes R² (2D Circle)", color="#E45756", edgecolor="white")
    ax.bar(x, [ts[k]["winpol_r"] for k, _ in order], w, label="Within-Pol Angle-r", color="#4C78A8", edgecolor="white")
    ax.bar(x + w, [ts[k]["pc1_frac"] for k, _ in order], w, label="Centroid PC1 Var Share", color="#F58518", edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in order], fontsize=7.0)
    ax.set_ylabel("Score / Variance Fraction (Qwen2.5-Inst L30)")
    ax.set_ylim(0.0, 1.12)
    ax.set_title("A. Task-Driven Geometry Reorganization:\nValence/Arousal Collapse Circle; Single/Expr/Perc Build Circle")
    ax.legend(frameon=True, facecolor="white", framealpha=0.90, edgecolor="none", loc="upper left", fontsize=7.3)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Valence LOO-R² vs Arousal LOO-R² & Fixed Shared-2D Energy Fraction!
    ax = axes[1]
    ax.bar(x - w, [max(ts[k]["val_loo_r2"], -0.1) for k, _ in order], w, label="Valence LOO R²", color="#2CA02C", edgecolor="white")
    ax.bar(x, [max(ts[k]["aro_loo_r2"], -0.1) for k, _ in order], w, label="Arousal LOO R²", color="#9467BD", edgecolor="white")
    ax.plot(x, [ts[k]["shared_2d_energy_frac"] for k, _ in order], "ko-", lw=1.8, markersize=5, label="Shared-2D Energy Frac")
    ax.axhline(0, color="black", lw=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in order], fontsize=7.0)
    ax.set_ylabel("LOO R² / Shared Subspace Energy")
    ax.set_ylim(-0.12, 1.02)
    ax.set_title("B. Controlled Subspace Rotation (Fixed Shared Basis):\nValence (V=0.80) vs. Arousal (V=0.10, A=0.59, θ=85°)")
    ax.legend(frameon=True, facecolor="white", framealpha=0.90, edgecolor="none", loc="upper left", fontsize=7.3)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: 10x10 Centroid Linear CKA Heatmap (Qwen2.5 L30)
    ax = axes[2]
    t_ord = qi["task_order"]
    idx_map = [t_ord.index(k) for k, _ in order]
    cka = np.array(qi["cka_centroids"])[np.ix_(idx_map, idx_map)]
    im = ax.imshow(cka, cmap="viridis", vmin=0.2, vmax=1.0)
    cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("Centroid Linear CKA", fontsize=8.5)
    short_lbls = [lbl.replace("\n", " ") for _, lbl in order]
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(short_lbls, rotation=45, ha="right", fontsize=7.2)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(short_lbls, fontsize=7.2)
    ax.set_title("C. 10×10 Task Centroid Similarity (Linear CKA):\nSingle/Expr/Perc Cluster vs. Valence & Arousal Diverge")

    fig.suptitle("Figure 14 (Exp 18): Task-Controlled Concept Geometry & Shared Coordinate Frame (Same 600 Emolit-12 Sentences)", fontsize=12.2, fontweight="bold", y=1.03)
    plt.tight_layout()
    save_both(fig, "fig14_task_controlled_geometry.png")


def make_fig15():
    d19 = json.load(open(os.path.join(ROOT, "exp19_head_specificity_results.json")))["heldout_ablation_results"]
    d20 = json.load(open(os.path.join(ROOT, "exp20_results.json")))
    pa = d20["part_a_static_vs_func"]
    pb = d20["part_b_matched_steering"]["runs"]

    fig, axes = plt.subplots(1, 3, figsize=(17.8, 5.1))

    # Panel A: Exp 19 Strict Held-Out Split-B Specificity & GQA Bus vs Anti-Bus!
    ax = axes[0]
    c_ord = [
        ("1_intact", "Intact"),
        ("3_energy_matched_16h", "Energy-\nMatch 16h"),
        ("5_top16_normfree_shared", "NormFree\nShr 16h"),
        ("6_top16_shared_splitA", "Top-16\nShr (SpA)"),
        ("14_GQA_ANTIBUS_24h", "GQA Anti-\nBus 24h"),
        ("13_GQA_BUS_24h", "GQA Bus\n24h"),
        ("15_ALL_L24_L31_128h", "All 128h"),
    ]
    x = np.arange(len(c_ord))
    w = 0.21
    ax.bar(x - 1.5 * w, [d19[k]["emo_proc"] for k, _ in c_ord], w, label="Held-Out Emo Proc R²", color="#E45756", edgecolor="white")
    ax.bar(x - 0.5 * w, [d19[k]["emo_zs_acc"] for k, _ in c_ord], w, label="Held-Out Emo ZS-Acc", color="#F58518", edgecolor="white")
    ax.bar(x + 0.5 * w, [d19[k]["val_caa_rho"] for k, _ in c_ord], w, label="Held-Out Val CAA ρ", color="#2CA02C", edgecolor="white")
    ax.bar(x + 1.5 * w, [d19[k]["fact_acc"] for k, _ in c_ord], w, label="Control: Factual Acc", color="#4C78A8", edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in c_ord], fontsize=7.3)
    ax.set_ylabel("Held-Out Validation Score (Split B)")
    ax.set_ylim(0.0, 1.15)
    ax.set_title("A. Exp 19 Held-Out & Energy-Matched Audit:\nTop-16 Shared Spares Factual (0.75), Crushes Emo/Val!")
    ax.legend(frameon=True, facecolor="white", framealpha=0.90, edgecolor="none", loc="upper right", fontsize=7.0, ncol=2)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Exp 20A Core vs Boundary CD-r & Strictly Matched 3-Readout OppCoex Audit!
    ax = axes[1]
    m_ord = [
        ("0_Pretrained_mE5", "Pretrain\nmE5"),
        ("1_SINCERE", "SINCERE"),
        ("2_CircularCSE", "Circular\nCSE"),
        ("3_DualGram025", "DualGram\n0.25"),
        ("4_BivarCirc050", "BivarCirc\n0.50"),
        ("5_NonNeg_SparseBasis", "NonNeg\nSparse"),
    ]
    xm = np.arange(len(m_ord))
    w2 = 0.25
    ax.bar(xm - w2, [pa[k]["core_cd_r"] for k, _ in m_ord], w2, label="High-Margin Core CD-r", color="#4C78A8", edgecolor="white")
    ax.bar(xm, [pa[k]["boundary_cd_r"] for k, _ in m_ord], w2, label="Low-Margin Boundary CD-r", color="#F58518", edgecolor="white")
    ax.bar(xm + w2, [pa[k]["ood_go9_static_cd_r"] for k, _ in m_ord], w2, label="OOD GoEmo-9 Static CD-r", color="#2CA02C", edgecolor="white")
    ax.axhline(0, color="black", lw=0.7)
    ax.annotate("SINCERE Reversal:\nCore -0.64 → Bnd +0.35!", xy=(0.75, pa["1_SINCERE"]["core_cd_r"]), xytext=(1.35, -0.58),
                fontsize=7.3, fontweight="bold", color="#B22222",
                arrowprops=dict(arrowstyle="->", color="#B22222", lw=1.0))
    ax.set_xticks(xm)
    ax.set_xticklabels([lbl for _, lbl in m_ord], fontsize=7.5)
    ax.set_ylabel("Static Circumplex Alignment (CD-r)")
    ax.set_ylim(-0.78, 1.08)
    ax.set_title("B. Exp 20A Core-vs-Boundary Dissection:\nSINCERE Destroys Core Circle Yet Preserves Boundary & OOD")
    ax.legend(frameon=True, facecolor="white", framealpha=0.90, edgecolor="none", loc="lower right", fontsize=7.1)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Exp 20B Matched-ΔlogP (+4.5) Steering Audit — Greedy vs Nucleus & Raw vs Masked!
    ax = axes[2]
    s_ord = ["L26_Primal", "L30_Primal", "L34_Primal", "L30_Dual_WU", "L34_Dual_WU"]
    slbls = ["L26\nPrimal", "L30\nPrimal", "L34\nPrimal", "L30\nDual W_U", "L34\nDual W_U"]
    xs = np.arange(len(s_ord))
    w3 = 0.21
    ext_g = [pb[f"{k}__all_tokens__greedy"]["ext_top1"] for k in s_ord]
    msk_g = [pb[f"{k}__all_tokens__greedy"]["masked_top1"] for k in s_ord]
    val_g = [pb[f"{k}__all_tokens__greedy"]["masked_val_acc"] for k in s_ord]
    msk_n = [pb[f"{k}__all_tokens__nucleus"]["masked_top1"] for k in s_ord]

    ax.bar(xs - 1.5 * w3, ext_g, w3, label="Greedy AllTok Raw EXT T1", color="#F58518", edgecolor="white")
    ax.bar(xs - 0.5 * w3, msk_g, w3, label="Greedy AllTok MASKED T1", color="#2CA02C", edgecolor="white")
    ax.bar(xs + 0.5 * w3, val_g, w3, label="Greedy MASKED Val Acc", color="#4C78A8", edgecolor="white")
    ax.bar(xs + 1.5 * w3, msk_n, w3, label="Nucleus AllTok MASKED T1", color="#9467BD", edgecolor="white")
    ax.annotate("rep3=0.00 yet\nMASKED T1=0.00!\n(Fear=Joy text)", xy=(3.9, 0.02), xytext=(2.82, 0.54),
                fontsize=7.0, fontweight="bold", color="#B22222",
                arrowprops=dict(arrowstyle="->", color="#B22222", lw=1.0))
    ax.set_xticks(xs)
    ax.set_xticklabels(slbls, fontsize=7.8)
    ax.set_ylabel("Independent mE5 Score (Matched ΔlogP ≈ +4.5, rep3 ≤ 0.01)")
    ax.set_ylim(0.0, 0.96)
    ax.set_title("C. Exp 20B Matched-ΔlogP (+4.5) Steering Audit:\nL26 Primal Steers Story; L34 Dual W_U Fails Even w/ rep3=0")
    ax.legend(frameon=True, facecolor="white", framealpha=0.90, edgecolor="none", loc="upper right", fontsize=6.7)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Figure 15 (Exp 19 & 20): Held-Out Circuit Specificity Audit, Core-vs-Boundary Geometry, and Matched-Strength Steering", fontsize=12.1, fontweight="bold", y=1.03)
    plt.tight_layout()
    save_both(fig, "fig15_audit_circuits_steering.png")


if __name__ == "__main__":
    import sys
    targets = sys.argv[1:] if len(sys.argv) > 1 else ["12", "13", "14", "15"]
    if "12" in targets:
        make_fig12()
    if "13" in targets:
        make_fig13()
    if "14" in targets:
        make_fig14()
    if "15" in targets:
        make_fig15()
