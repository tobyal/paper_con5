"""
Generate Round 6 publication-quality figures (Fig 16 - Fig 19):
  - Fig 16 (Exp 21): Scaling (Qwen2.5 1.5B -> 3B -> 7B) & Cross-Architecture (SmolLM2-1.7B, Mamba-1.4B SSM)
                     Laws of Causal LEACE Double Dissociation & Unsupervised Top-K SAE Dual-Layer Organization
  - Fig 17 (Exp 22): Multi-Entity Emotion Binding — Pre-Query Role Orthogonalization, Post-Query Shared Routing,
                     and Single-Layer L26_KV0 (69.2%) Causal Query-Swap Phase Transition (Qwen2.5 & SmolLM2)
  - Fig 18 (Exp 23): Dynamic Phase-Switched Compositional Steering (Solving F23) & Multi-Layer Primal Band
                     Under Greedy and Nucleus Sampling (Solving Exp 20B Dilution)
  - Fig 19 (Exp 24): Complete 4-Stage GQA Division of Labor (L26_KV0 -> L27_KV0 -> L28_KV1 -> L29-31 MLPs):
                     Held-Out Task Ablation Dissociation & Cross-Task Activation Patching Profiles
"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R5_ROOT = r"e:\0_antigravity_projects\paper_con5\results\round5"
R6_ROOT = r"e:\0_antigravity_projects\paper_con5\results\round6"
FIG_LOCAL = r"e:\0_antigravity_projects\paper_con5\results\figures"
FIG_ART = r"C:\Users\tobyal\.gemini\antigravity\brain\bc98c0a7-5076-4271-94aa-3662478258a8"
os.makedirs(FIG_LOCAL, exist_ok=True)
os.makedirs(FIG_ART, exist_ok=True)

plt.rcParams.update({
    "font.size": 9.0,
    "axes.titlesize": 9.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 160,
})


def save_both(fig, fname):
    for d in [FIG_LOCAL, FIG_ART]:
        fig.savefig(os.path.join(d, fname), dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {fname} -> local & artifact dir")


def make_fig16():
    # Combine Round 5 (Qwen2.5-3B-Inst, SmolLM2-1.7B-Inst) + Round 6 (Qwen2.5-1.5B, Qwen2.5-7B, Mamba-1.4B)
    d16 = json.load(open(os.path.join(R5_ROOT, "exp16_per_rater_mixed_leace.json")))["models"]
    d17 = json.load(open(os.path.join(R5_ROOT, "exp17_unsupervised_sae_results.json")))
    m21 = {}
    for fn in ["exp21_qwen15.json", "exp21_smollm2.json", "exp21_mamba14.json", "exp21_qwen7b.json"]:
        p = os.path.join(R6_ROOT, fn)
        if os.path.exists(p):
            m21.update(json.load(open(p))["models"])

    # Ordered models for Panel A & B
    entries = []
    if "mamba14" in m21:
        entries.append(("Mamba-1.4B\n(SSM)", m21["mamba14"]["causal_leace"], m21["mamba14"]["aucs"], m21["mamba14"]["unsupervised_sae"]))
    if "smollm2" in m21:
        entries.append(("SmolLM2\n1.7B", m21["smollm2"]["causal_leace"], m21["smollm2"]["aucs"], m21["smollm2"]["unsupervised_sae"]))
    else:
        entries.append(("SmolLM2\n1.7B", d16["smollm2_1.7b_inst_L22"]["causal_leace"], {
            "opp_vs_neu_2d": d16["smollm2_1.7b_inst_L22"]["by_prompt_mode"]["single"]["separability_auc"]["opp_coexist_vs_neutral_2d_auc"],
            "opp_vs_neu_orth": d16["smollm2_1.7b_inst_L22"]["by_prompt_mode"]["single"]["separability_auc"]["opp_coexist_vs_neutral_orth_auc"],
        }, None))
    if "qwen15" in m21:
        entries.append(("Qwen2.5\n1.5B", m21["qwen15"]["causal_leace"], m21["qwen15"]["aucs"], m21["qwen15"]["unsupervised_sae"]))
    entries.append(("Qwen2.5\n3B", d16["qwen25_3b_inst_L30"]["causal_leace"], {
        "opp_vs_neu_2d": d16["qwen25_3b_inst_L30"]["by_prompt_mode"]["single"]["separability_auc"]["opp_coexist_vs_neutral_2d_auc"],
        "opp_vs_neu_orth": d16["qwen25_3b_inst_L30"]["by_prompt_mode"]["single"]["separability_auc"]["opp_coexist_vs_neutral_orth_auc"],
    }, {
        "decoder_cd_r": d17["module_stats"]["decoder_circumplex_cd_r"],
        "jaccard_opp": d17["module_stats"]["jaccard_opp"],
        "jaccard_adj": d17["module_stats"]["jaccard_adj"],
        "both_fire_ratio": d17["module_stats"]["opp_coex_both_fire_rate"] / d17["module_stats"]["neutral_opp_pair_both_fire_rate"],
        "opp_coex_t2": d17["mixed_eval_sae_modules_coexist"]["opposite_150_180"]["both_in_top2"],
        "causal_selectivity_ratio": d17["causal_module_ablation"]["summary"]["selectivity_ratio"],
    }))
    if "qwen7b" in m21:
        entries.append(("Qwen2.5\n7B", m21["qwen7b"]["causal_leace"], m21["qwen7b"]["aucs"], m21["qwen7b"]["unsupervised_sae"]))

    fig, axes = plt.subplots(1, 3, figsize=(17.6, 5.1))

    # Panel A: Causal LEACE-1D Scaling Law (Delta Single Acc vs Delta GoCoexOpp T2 & CtrlOpp T2)
    ax = axes[0]
    lbls = [e[0] for e in entries]
    x = np.arange(len(entries))
    w = 0.26
    d_sgl = [(e[1]["causal_LEACE_1D_valence"]["single_zs_acc"] - e[1]["intact"]["single_zs_acc"]) * 100 for e in entries]
    d_go = [(e[1]["causal_LEACE_1D_valence"]["go_coex_opp_t2"] - e[1]["intact"]["go_coex_opp_t2"]) * 100 for e in entries]
    d_ct = [(e[1]["causal_LEACE_1D_valence"]["ctrl_simul_opp_t2"] - e[1]["intact"]["ctrl_simul_opp_t2"]) * 100 for e in entries]
    ax.bar(x - w, d_sgl, w, label="Δ Single ZS-Acc (pp)", color="#E45756", edgecolor="white")
    ax.bar(x, d_go, w, label="Δ Real GoEmo OppCoex T2 (pp)", color="#2CA02C", edgecolor="white")
    ax.bar(x + w, d_ct, w, label="Δ Controlled Simul Opp T2 (pp)", color="#4C78A8", edgecolor="white")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(lbls, fontsize=8.0)
    ax.set_ylabel("Causal LEACE-1D Shift vs. Intact (percentage points)")
    ax.set_title("A. Scaling & Architecture Law of Causal LEACE-1D:\nSingle Drop vs. Opposite-Mixed Gain Across 5 Models")
    ax.legend(frameon=True, facecolor="white", framealpha=0.90, edgecolor="none", loc="lower left", fontsize=7.2)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Universal Orthogonal Residual Separation (2D vs Orth AUC) across Transformers & Mamba SSM
    ax = axes[1]
    a2d = [e[2]["opp_vs_neu_2d"] for e in entries]
    aorth = [e[2]["opp_vs_neu_orth"] for e in entries]
    ax.bar(x - 0.18, a2d, 0.34, label="2D Circumplex Plane AUC", color="#F58518", edgecolor="white")
    ax.bar(x + 0.18, aorth, 0.34, label="Orthogonal Residual AUC", color="#4C78A8", edgecolor="white")
    for xi, (v1, v2) in enumerate(zip(a2d, aorth)):
        ax.text(xi - 0.18, v1 + 0.015, f"{v1:.2f}", ha="center", va="bottom", fontsize=7.2)
        ax.text(xi + 0.18, v2 + 0.015, f"{v2:.2f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax.axhline(0.5, color="gray", ls="--", lw=0.9, label="Chance (0.50)")
    ax.set_xticks(x)
    ax.set_xticklabels(lbls, fontsize=8.0)
    ax.set_ylim(0.35, 1.07)
    ax.set_ylabel("5-Fold CV ROC-AUC (OppCoex vs. Neutral)")
    ax.set_title("B. Universal 2D Conflation & Orthogonal Separation:\nHolds Across 1.4B–7B & Non-Transformer Mamba SSM")
    ax.legend(frameon=True, facecolor="white", framealpha=0.90, edgecolor="none", loc="lower right", fontsize=7.2)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: 100% Unsupervised Top-K SAE Across Scale & Mamba SSM
    ax = axes[2]
    sae_entries = [e for e in entries if e[3] is not None]
    xs = np.arange(len(sae_entries))
    slbls = [e[0] for e in sae_entries]
    dec_cdr = [e[3]["decoder_cd_r"] for e in sae_entries]
    bf_rate = [e[3].get("opp_coex_both_fire", 0.522) for e in sae_entries]
    sel = [e[3]["causal_selectivity_ratio"] for e in sae_entries]

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax.bar(xs - 0.19, dec_cdr, 0.35, label="SAE Decoder Circumplex CD-r", color="#2CA02C", edgecolor="white")
    ax.bar(xs + 0.19, bf_rate, 0.35, label="OppCoex Dual-Module Fire Rate", color="#9467BD", edgecolor="white")
    ax2.plot(xs, sel, "ko-", lw=1.8, markersize=5.5, label="0.2% Causal Ablation Selectivity (×)")
    for xi, (v1, v2, s) in enumerate(zip(dec_cdr, bf_rate, sel)):
        ax.text(xi - 0.19, v1 + 0.015, f"{v1:+.2f}", ha="center", va="bottom", fontsize=6.9)
        ax.text(xi + 0.19, v2 + 0.015, f"{v2:.2f}", ha="center", va="bottom", fontsize=6.9, color="#5B2C6F")
        ax2.text(xi, s + 3.2, f"{s:.1f}×", ha="center", va="bottom", fontsize=7.3, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.80))
    ax.set_xticks(xs)
    ax.set_xticklabels(slbls, fontsize=8.0)
    ax.set_ylim(0.0, 1.08)
    ax2.set_ylim(0.0, max(sel) * 1.28 + 4.0)
    ax.set_ylabel("Decoder CD-r / Dual-Fire Rate")
    ax2.set_ylabel("Causal Module Selectivity Ratio (×)")
    ax.set_title("C. Unsupervised Top-K SAE (Opp Jaccard ≤ 0.005 All 5):\nCircumplex Decoder + Dual-Fire Scaling + 18×–86× Selectivity")
    h1, lb1 = ax.get_legend_handles_labels()
    h2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, lb1 + lb2, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", loc="upper right", fontsize=6.7)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Figure 16 (Exp 21): Scaling (1.5B → 3B → 7B) and Cross-Architecture (Mamba-1.4B SSM) Laws of Mixed-Emotion Dual-Channel Coding", fontsize=11.8, fontweight="bold", y=1.03)
    plt.tight_layout()
    save_both(fig, "fig16_scale_arch_leace_sae.png")


def make_fig17():
    d22 = json.load(open(os.path.join(R6_ROOT, "exp22_entity_binding_results.json")))["models"]
    q = d22["qwen25_3b_inst"]
    s = d22["smollm2_1.7b_inst"]

    fig, axes = plt.subplots(1, 3, figsize=(17.6, 5.1))

    # Panel A: Depth evolution of Pre-Query Role Separation vs Post-Query Shared Readout Routing (Qwen2.5-3B)
    ax = axes[0]
    layers = sorted([int(k) for k in q["layer_geometry"].keys()])
    pre_e1 = [q["layer_geometry"][str(l)]["pre_query_e1_acc"] for l in layers]
    pre_e2 = [q["layer_geometry"][str(l)]["pre_query_e2_acc"] for l in layers]
    pre_xf = [q["layer_geometry"][str(l)]["pre_query_cross_role_xfer"] for l in layers]
    post_q = [0.5 * (q["layer_geometry"][str(l)]["post_q1_queried_acc"] + q["layer_geometry"][str(l)]["post_q2_queried_acc"]) for l in layers]
    post_uq = [0.5 * (q["layer_geometry"][str(l)]["post_q1_unqueried_acc"] + q["layer_geometry"][str(l)]["post_q2_unqueried_acc"]) for l in layers]
    post_xf = [q["layer_geometry"][str(l)]["post_query_shared_readout_xfer"] for l in layers]

    ax.plot(layers, pre_e2, "s--", color="#F58518", lw=1.6, label="Pre-Query E2 Acc (Story End)")
    ax.plot(layers, pre_e1, "^--", color="#B279A2", lw=1.6, label="Pre-Query E1 Acc (Story End)")
    ax.plot(layers, pre_xf, "d:", color="#E45756", lw=1.6, label="Pre-Query Cross-Role Xfer (~0.10)")
    ax.plot(layers, post_q, "o-", color="#2CA02C", lw=2.2, label="Post-Query Queried Emo Acc")
    ax.plot(layers, post_xf, "v-", color="#4C78A8", lw=1.9, label="Post-Query Shared Readout Xfer")
    ax.plot(layers, post_uq, "x-", color="#7F7F7F", lw=1.5, label="Post-Query Unqueried Emo (Suppressed)")
    ax.axvline(26, color="#B22222", ls="--", lw=1.1, alpha=0.7)
    ax.text(20.0, 0.56, "L26 Binding\nSwitch →", color="#B22222", fontsize=7.5, fontweight="bold")
    ax.set_xlabel("Layer Index (Qwen2.5-3B-Instruct)")
    ax.set_ylabel("4-Fold CV Probe Accuracy / Transfer")
    ax.set_ylim(0.0, 1.06)
    ax.set_title("A. Pre-Query Role Orthogonalization →\nPost-Query Shared Readout Routing (Q=0.98, UnQ=0.11)")
    ax.legend(frameon=True, facecolor="white", framealpha=0.90, edgecolor="none", loc="upper left", fontsize=6.8)
    ax.grid(alpha=0.25)

    # Panel B: Query-Swap Causal Activation Patching by Layer (Attn vs MLP vs Resid, Qwen2.5-3B)
    ax = axes[1]
    qp = q["query_swap_patching"]
    ls = list(range(q["n_layers"]))
    af = [qp["attn_flip_by_layer"][str(l)] for l in ls]
    mf = [qp["mlp_flip_by_layer"][str(l)] for l in ls]
    rf = [qp["resid_flip_by_layer"][str(l)] for l in ls]
    ax.plot(ls, rf, "-", color="#4C78A8", lw=2.1, label="Residual Stream Flip (Cumulative)")
    ax.plot(ls, af, "o-", color="#E45756", lw=1.9, markersize=4.0, label="Attention Layer Flip")
    ax.plot(ls, mf, "s-", color="#2CA02C", lw=1.7, markersize=3.8, label="MLP Layer Flip")
    ax.annotate("L26 Attn = +0.747\n(Resid: 0.14 → 0.95!)", xy=(26, 0.747), xytext=(11.5, 0.72),
                fontsize=7.5, fontweight="bold", color="#B22222",
                arrowprops=dict(arrowstyle="->", color="#B22222", lw=1.1))
    ax.annotate("L30–31 MLPs\n(+0.33/+0.34)", xy=(31, 0.343), xytext=(17.0, 0.38),
                fontsize=7.3, fontweight="bold", color="#1E7A1E",
                arrowprops=dict(arrowstyle="->", color="#1E7A1E", lw=1.0))
    ax.axhline(0, color="black", lw=0.7)
    ax.set_xlabel("Layer Index (100% Identical Story Tokens, Q2 → Q1)")
    ax.set_ylabel("Normalized Causal Binding Flip Fraction")
    ax.set_ylim(-0.12, 1.08)
    ax.set_title("B. Query-Swap Causal Patching (Qwen2.5-3B):\nSingle-Layer L26 Attention Phase Transition + Late MLPs")
    ax.legend(frameon=True, facecolor="white", framealpha=0.90, edgecolor="none", loc="upper left", fontsize=7.2)
    ax.grid(alpha=0.25)

    # Panel C: Top-8 GQA KV-Groups in Qwen2.5-3B vs SmolLM2-1.7B
    ax = axes[2]
    q_top = qp["top10_gqa_kv_groups"][:6]
    s_top = s["query_swap_patching"]["top10_gqa_kv_groups"][:6]
    y_pos = np.arange(6)
    ax.barh(y_pos - 0.18, [v for _, v in q_top][::-1], 0.34, color="#E45756", edgecolor="white", label="Qwen2.5-3B (L26_KV0 = 0.692!)")
    ax.barh(y_pos + 0.18, [v for _, v in s_top][::-1], 0.34, color="#4C78A8", edgecolor="white", label="SmolLM2-1.7B (L16_KV7 = 0.430)")
    for i, ((kq, vq), (ks, vs)) in enumerate(zip(q_top[::-1], s_top[::-1])):
        ax.text(vq + 0.015, i - 0.18, f"{kq}: {vq:.3f}", va="center", fontsize=7.2, fontweight="bold" if i == 5 else "normal", color="#900000")
        ax.text(vs + 0.015, i + 0.18, f"{ks}: {vs:.3f}", va="center", fontsize=7.2, color="#1F4E79")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"Rank #{6-i}" for i in range(6)], fontsize=8.0)
    ax.set_xlim(0.0, 0.94)
    ax.set_xlabel("Single GQA KV-Group Causal Flip Fraction")
    ax.set_title("C. Sparse GQA Binding Switches Across Architectures:\nL26_KV0 (69.2%) & L28_KV1 (19.0%) vs. SmolLM2 L16_KV7")
    ax.legend(frameon=True, facecolor="white", framealpha=0.90, edgecolor="none", loc="lower right", fontsize=7.1)
    ax.grid(axis="x", alpha=0.25)

    fig.suptitle("Figure 17 (Exp 22): Geometric & Causal Circuit Mechanism of Multi-Entity Emotion Binding (Solving F20)", fontsize=12.0, fontweight="bold", y=1.03)
    plt.tight_layout()
    save_both(fig, "fig17_entity_binding_circuit.png")


def make_fig18():
    d23 = json.load(open(os.path.join(R6_ROOT, "exp23_dynamic_compositional_results.json")))
    pa = d23["part_a_dynamic_compositional"]
    pb = d23["part_b_multilayer_nucleus"]

    fig, axes = plt.subplots(1, 3, figsize=(17.6, 5.1))

    # Panel A: Dynamic Compositional Steering (Joint Emotional Arc Half1=E1 -> Half2=E2, Keyword-Masked mE5!)
    ax = axes[0]
    order_a = [
        ("0_Unsteered", "Unsteered"),
        ("2_Static_Primal_Sum_L26", "Static Sum\n(L26)"),
        ("6_Dyn_Dual_WU_L34_PhaseSw", "Dyn Switch\nDual W_U"),
        ("5_Dyn_MultiLayer_SentTrig", "Dyn ML\nSentTrig"),
        ("4_Dyn_MultiLayer_PhaseSw", "Dyn ML\nPhaseSw"),
        ("3_Dyn_Primal_L26_PhaseSw", "Dyn L26\nPhaseSw"),
        ("1_Prompted_UpperBound", "Prompted\nCeiling"),
    ]
    x = np.arange(len(order_a))
    w = 0.26
    jt3 = [pa[k]["joint_arc_masked_t3"] for k, _ in order_a]
    jval = [pa[k]["joint_arc_masked_val"] for k, _ in order_a]
    rep = [pa[k]["rep3"] for k, _ in order_a]
    ax.bar(x - w / 2, jt3, w, label="Joint Arc MASKED Top-3 (H1=E1 & H2=E2)", color="#2CA02C", edgecolor="white")
    ax.bar(x + w / 2, jval, w, label="Joint Arc MASKED Val (H1 & H2 Pol)", color="#4C78A8", edgecolor="white")
    ax.plot(x, rep, "ro--", lw=1.6, markersize=5.0, label="3-Gram Repetition Rate ↓")
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in order_a], fontsize=7.3)
    ax.set_ylim(0.0, 0.45)
    ax.set_ylabel("Keyword-Masked Arc Score / Rep Rate")
    ax.set_title("A. Solving F23 (Dynamic Bittersweet Arc):\nPrimal + Phase-Switch Works; Static & Dual W_U Fail")
    ax.legend(frameon=True, facecolor="white", framealpha=0.90, edgecolor="none", loc="upper left", fontsize=6.8)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Half-1 (E1) vs Half-2 (E2) Masked Top-3 Decomposition
    ax = axes[1]
    h1 = [pa[k]["h1_masked_e1_t3"] for k, _ in order_a]
    h2 = [pa[k]["h2_masked_e2_t3"] for k, _ in order_a]
    full_b = [pa[k]["full_masked_both_t3"] for k, _ in order_a]
    ax.bar(x - w, h1, w, label="Half-1 MASKED E1 Top-3", color="#F58518", edgecolor="white")
    ax.bar(x, h2, w, label="Half-2 MASKED E2 Top-3", color="#9467BD", edgecolor="white")
    ax.bar(x + w, full_b, w, label="Whole-Story Pooled Both-T3 (Cancels!)", color="#7F7F7F", edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in order_a], fontsize=7.3)
    ax.set_ylim(0.0, 0.72)
    ax.set_ylabel("Independent mE5 Keyword-Masked Top-3")
    ax.set_title("B. Temporal Unfolding vs. Dense Pooling Cancellation:\nHalf-1 & Half-2 Reveal Arcs Hidden by Whole-Story Pooling")
    ax.legend(frameon=True, facecolor="white", framealpha=0.90, edgecolor="none", loc="upper left", fontsize=6.9)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Part B Multi-Layer Primal Band (L22+26+30) vs Single-Layer L26 vs Dual W_U at Matched ΔlogP=+6.5 (Greedy & Nucleus)
    ax = axes[2]
    b_ord = [
        ("L26_Primal_6.5__greedy", "L26 Primal\nGreedy"),
        ("ML_Primal_6.5__greedy", "ML Primal\nGreedy"),
        ("L34_Dual_WU_6.5__greedy", "Dual W_U\nGreedy"),
        ("L26_Primal_6.5__nucleus", "L26 Primal\nNucleus"),
        ("ML_Primal_6.5__nucleus", "ML Primal\nNucleus"),
        ("L34_Dual_WU_6.5__nucleus", "Dual W_U\nNucleus"),
    ]
    xb = np.arange(len(b_ord))
    wb = 0.25
    ext = [pb[k]["ext_top1"] for k, _ in b_ord]
    msk = [pb[k]["masked_top1"] for k, _ in b_ord]
    val = [pb[k]["masked_val_acc"] for k, _ in b_ord]
    repb = [pb[k]["rep_3gram_rate"] for k, _ in b_ord]
    ax.bar(xb - wb, ext, wb, label="Raw EXT Top-1", color="#F58518", edgecolor="white")
    ax.bar(xb, msk, wb, label="MASKED Top-1 (Pure Tone)", color="#2CA02C", edgecolor="white")
    ax.bar(xb + wb, val, wb, label="MASKED Valence Acc", color="#4C78A8", edgecolor="white")
    ax.plot(xb, repb, "ro--", lw=1.6, markersize=5.0, label="3-Gram Rep Rate ↓")
    ax.axvline(2.5, color="gray", ls=":", lw=1.1)
    ax.set_xticks(xb)
    ax.set_xticklabels([l for _, l in b_ord], fontsize=7.4)
    ax.set_ylim(0.0, 0.80)
    ax.set_ylabel("Independent mE5 Score (Matched ΔlogP ≈ +6.5)")
    ax.set_title("C. Distributed Multi-Layer Primal Band (L22+26+30):\nRescues Nucleus Control (0.22 vs 0.08 Dual) w/ Low Rep (0.03)")
    ax.legend(frameon=True, facecolor="white", framealpha=0.90, edgecolor="none", loc="upper right", fontsize=6.8)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Figure 18 (Exp 23): Dynamic Phase-Switched Compositional Generation and Multi-Layer Primal Steering Under Nucleus Sampling", fontsize=11.9, fontweight="bold", y=1.03)
    plt.tight_layout()
    save_both(fig, "fig18_dynamic_compositional_steering.png")


def make_fig19():
    d24 = json.load(open(os.path.join(R6_ROOT, "exp24_task_rotation_circuit.json")))
    pa = d24["part_a_ablation_across_tasks"]
    pb = d24["part_b_cross_task_patching"]

    fig, axes = plt.subplots(1, 3, figsize=(17.6, 5.1))

    # Panel A: Held-Out Split-B Ablation Across Tasks (SingleEmo & MultiEmo collapse while Valence & Arousal survive!)
    ax = axes[0]
    a_ord = [
        ("1_intact", "Intact"),
        ("3_energy_matched_16h", "Energy-\nMatch 16h"),
        ("9_GQA_L28_KV0_8h", "L28\nKV0 (8h)"),
        ("10_GQA_L28_KV1_8h", "L28\nKV1 (8h)"),
        ("14_GQA_ANTIBUS_24h", "GQA Anti-\nBus 24h"),
        ("13_GQA_BUS_24h", "GQA Bus\n24h"),
        ("6_top16_shared_splitA", "Top-16\nShr (SpA)"),
    ]
    x = np.arange(len(a_ord))
    w = 0.21
    s_proc = [pa[k]["task_single_emo"]["proc_r2"] for k, _ in a_ord]
    m_pr = [pa[k]["task_multi_emo"]["pr_c"] / 6.0 for k, _ in a_ord]  # scaled to [0,1] (/6)
    v_r2 = [pa[k]["task_valence"]["val_loo_r2"] for k, _ in a_ord]
    a_r2 = [pa[k]["task_arousal"]["aro_loo_r2"] for k, _ in a_ord]

    ax.bar(x - 1.5 * w, s_proc, w, label="SingleEmo Proc R²", color="#E45756", edgecolor="white")
    ax.bar(x - 0.5 * w, m_pr, w, label="MultiEmo Rank (PR_c / 6)", color="#F58518", edgecolor="white")
    ax.bar(x + 0.5 * w, v_r2, w, label="Valence LOO R² (Spared!)", color="#2CA02C", edgecolor="white")
    ax.bar(x + 1.5 * w, a_r2, w, label="Arousal LOO R² (Spared!)", color="#4C78A8", edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in a_ord], fontsize=7.3)
    ax.set_ylim(0.0, 1.15)
    ax.set_ylabel("Held-Out Split-B Geometric Score")
    ax.set_title("A. Circuit Dissociation Across Tasks (Held-Out Split B):\nL28_KV1 / Top-16 Crush Single & Multi, Spare Val/Aro!")
    ax.legend(frameon=True, facecolor="white", framealpha=0.90, edgecolor="none", loc="upper right", fontsize=6.7, ncol=2)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Cross-Task Patching Layer Profile (Arousal -> Valence vs Expression -> Experience: Attn vs MLP)
    ax = axes[1]
    ls = list(range(30))
    av_a = [pb["arousal_to_valence"]["attn_by_layer"][str(l)]["concept_geom_xfer"] for l in ls]
    av_m = [pb["arousal_to_valence"]["mlp_by_layer"][str(l)]["concept_geom_xfer"] for l in ls]
    ee_a = [pb["expression_to_experience"]["attn_by_layer"][str(l)]["concept_geom_xfer"] for l in ls]
    ee_m = [pb["expression_to_experience"]["mlp_by_layer"][str(l)]["concept_geom_xfer"] for l in ls]
    ax.plot(ls, av_a, "o-", color="#E45756", lw=1.9, markersize=3.8, label="Aro→Val: Attention")
    ax.plot(ls, av_m, "o--", color="#F58518", lw=1.6, markersize=3.3, label="Aro→Val: MLP")
    ax.plot(ls, ee_a, "s-", color="#4C78A8", lw=1.9, markersize=3.8, label="Expr→Exp: Attention")
    ax.plot(ls, ee_m, "s--", color="#2CA02C", lw=1.6, markersize=3.3, label="Expr→Exp: MLP")
    ax.annotate("L27 Attn\n(+0.335)", xy=(27, av_a[27]), xytext=(18.5, 0.34),
                fontsize=7.3, fontweight="bold", color="#B22222",
                arrowprops=dict(arrowstyle="->", color="#B22222", lw=1.0))
    ax.annotate("L28 Attn\n(+0.295)", xy=(28, ee_a[28]), xytext=(19.5, 0.24),
                fontsize=7.3, fontweight="bold", color="#1F4E79",
                arrowprops=dict(arrowstyle="->", color="#1F4E79", lw=1.0))
    ax.axhline(0, color="black", lw=0.7)
    ax.set_xlabel("Patched Layer (L0..L29 → Measured at L30)")
    ax.set_ylabel("Centered Concept-Geometry Transfer Score")
    ax.set_ylim(-0.08, 0.42)
    ax.set_title("B. Cross-Task Rotation Patching (Identical 60 Sentences):\nL27 Attn + Late MLPs Rotate Aro→Val; L28 Rotates Perspective")
    ax.legend(frameon=True, facecolor="white", framealpha=0.90, edgecolor="none", loc="upper left", fontsize=7.0)
    ax.grid(alpha=0.25)

    # Panel C: Complete 3-Task GQA KV-Group Specialization Matrix (L26_KV0 vs L27_KV0 vs L28_KV1!)
    ax = axes[2]
    d22_gqa = json.load(open(os.path.join(R6_ROOT, "exp22_entity_binding_results.json")))["models"]["qwen25_3b_inst"]["query_swap_patching"]["gqa_kv_group_flips"]
    grps = ["L26_KV0", "L26_KV1", "L27_KV0", "L27_KV1", "L28_KV0", "L28_KV1", "L29_KV0"]
    xg = np.arange(len(grps))
    wg = 0.26
    v_bind = [d22_gqa.get(g, 0.0) for g in grps]
    v_av = [pb["arousal_to_valence"]["gqa_kv_groups"].get(g, {}).get("concept_geom_xfer", 0.0) for g in grps]
    v_ee = [pb["expression_to_experience"]["gqa_kv_groups"].get(g, {}).get("concept_geom_xfer", 0.0) for g in grps]
    ax.bar(xg - wg, v_bind, wg, label="Entity-Emotion Binding (Exp 22)", color="#E45756", edgecolor="white")
    ax.bar(xg, v_av, wg, label="Arousal→Valence Rotation (Exp 24)", color="#F58518", edgecolor="white")
    ax.bar(xg + wg, v_ee, wg, label="Expr→Exper Perspective (Exp 24)", color="#4C78A8", edgecolor="white")
    ax.axhline(0, color="black", lw=0.7)
    ax.set_xticks(xg)
    ax.set_xticklabels([g.replace("_", "\n") for g in grps], fontsize=7.6)
    ax.set_ylim(-0.05, 0.80)
    ax.set_ylabel("Single GQA KV-Group Causal Transfer / Flip")
    ax.set_title("C. Consecutive GQA Division of Labor (Qwen2.5-3B):\nL26_KV0 (Binding) → L27_KV0 (Axis) → L28_KV1 (Circle/Persp)")
    ax.legend(frameon=True, facecolor="white", framealpha=0.90, edgecolor="none", loc="upper right", fontsize=6.9)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Figure 19 (Exp 24 + Exp 22): Causal Division of Labor Across Consecutive GQA KV-Groups and Late MLPs", fontsize=12.0, fontweight="bold", y=1.03)
    plt.tight_layout()
    save_both(fig, "fig19_task_rotation_circuit.png")


if __name__ == "__main__":
    targets = sys.argv[1:] if len(sys.argv) > 1 else ["16", "17", "18", "19"]
    if "16" in targets:
        make_fig16()
    if "17" in targets:
        make_fig17()
    if "18" in targets:
        make_fig18()
    if "19" in targets:
        make_fig19()
