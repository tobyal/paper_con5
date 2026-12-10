"""
Generate Round 7 publication-quality figures (Fig 20 - Fig 23):
  - Fig 20 (Exp 25): Mechanistic Bridge Between L26-L28 GQA Switches and L30 Unsupervised Top-K SAE Modules
  - Fig 21 (Exp 26): Pragmatic Irony/Sarcasm vs. Masked Suppression — Internal-vs-Output Gap, LEACE-1D Cure, & L28_KV1 Inversion Circuit
  - Fig 22 (Exp 27): Pretraining Emergence vs. Post-Training Gain Carving (Paired Base -> Instruct Across Qwen2.5-3B & SmolLM2-1.7B)
  - Fig 23 (Exp 28 + Exp 29): Cross-Concept Falsification Boundary (Moral Dilemmas vs. Physical Cycles) & Multi-Turn Empathy/Contagion Dynamics
"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R5_ROOT = r"e:\0_antigravity_projects\paper_con5\results\round5"
R6_ROOT = r"e:\0_antigravity_projects\paper_con5\results\round6"
R7_ROOT = r"e:\0_antigravity_projects\paper_con5\results\round7"
FIG_LOCAL = r"e:\0_antigravity_projects\paper_con5\results\figures"
FIG_ART = r"C:\Users\tobyal\.gemini\antigravity\brain\bc98c0a7-5076-4271-94aa-3662478258a8"
os.makedirs(FIG_LOCAL, exist_ok=True)
os.makedirs(FIG_ART, exist_ok=True)

plt.rcParams.update({
    "font.size": 9.0,
    "axes.titlesize": 9.7,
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


def make_fig20():
    d25 = json.load(open(os.path.join(R7_ROOT, "exp25_sae_gqa_bridge.json")))
    p1, p2, p3 = d25["part1_ablation_to_sae"], d25["part2_l26_binding_to_sae"], d25["part3_task_rotation_to_sae"]

    fig, axes = plt.subplots(1, 3, figsize=(17.6, 5.1))

    # Panel A: Upstream GQA Ablation -> L30 Unsupervised SAE Extinction
    ax = axes[0]
    ord1 = [
        ("1_intact", "Intact"),
        ("2_energy_matched_16h", "Energy-\nMatch 16h"),
        ("3_GQA_L26_KV0_8h", "L26\nKV0"),
        ("4_GQA_L27_KV0_8h", "L27\nKV0"),
        ("5_GQA_L28_KV0_8h", "L28\nKV0"),
        ("6_GQA_L28_KV1_8h", "L28\nKV1 (8h)"),
        ("7_top16_normfree_shared", "NormFree\n16h"),
        ("8_top16_shared_splitA", "Top-16\nShared"),
    ]
    x = np.arange(len(ord1))
    w = 0.27
    ax.bar(x - w, [p1[k]["sae_target_act"] / 2.0 for k, _ in ord1], w, label="L30 SAE Target Act (÷2)", color="#E45756", edgecolor="white")
    ax.bar(x, [p1[k]["sae_single_acc"] for k, _ in ord1], w, label="L30 SAE Single Acc", color="#4C78A8", edgecolor="white")
    ax.bar(x + w, [p1[k]["resid_proc_r2"] for k, _ in ord1], w, label="Residual Proc R²", color="#2CA02C", edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in ord1], fontsize=7.0)
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("Normalized Activation / Accuracy / R²")
    ax.set_title("A. L28_KV1 & Top-16 Shared WRITE L30 SAE Modules:\nAblating 8–16 Heads Extinguishes 60–80% of Target SAE Act!")
    ax.legend(frameon=True, facecolor="white", framealpha=0.90, edgecolor="none", loc="upper right", fontsize=6.9)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: L26_KV0 Push-Pull Toggle Inside L30 Unsupervised SAE Feature Space
    ax = axes[1]
    ord2 = [
        ("1_Clean_Q1_Alice", "Clean Q1\n(Alice)"),
        ("2_Patch_L26_KV1_Ctrl", "Patch L26\nKV1 (Ctrl)"),
        ("3_Patch_L26_KV0_8h", "Patch L26\nKV0 (8h)"),
        ("4_Patch_L28_KV1_8h", "Patch L28\nKV1 (8h)"),
        ("5_Patch_L26KV0+L28KV1", "Patch L26KV0\n+ L28KV1"),
        ("6_Clean_Q2_Bob", "Clean Q2\n(Bob)"),
    ]
    x2 = np.arange(len(ord2))
    w2 = 0.27
    ax.bar(x2 - w2, [p2[k]["e1_mod_act"] for k, _ in ord2], w2, label="SAE Entity-1 (Alice) Act", color="#F58518", edgecolor="white")
    ax.bar(x2, [p2[k]["e2_mod_act"] for k, _ in ord2], w2, label="SAE Entity-2 (Bob) Act", color="#4C78A8", edgecolor="white")
    ax.plot(x2, [p2[k]["logit_e2_gt_e1"] for k, _ in ord2], "ko-", lw=1.8, markersize=5.5, label="Logit Flip P(E2>E1)")
    ax.set_xticks(x2)
    ax.set_xticklabels([l for _, l in ord2], fontsize=7.2)
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("L30 SAE Module Act / Logit Flip Rate")
    ax.set_title("B. L26_KV0 Is a Push-Pull Toggle in SAE Feature Space:\nSimultaneously Suppresses E1 (-62%) & Ignites E2 (+4.1×)!")
    ax.legend(frameon=True, facecolor="white", framealpha=0.90, edgecolor="none", loc="upper left", fontsize=6.9)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: 85° Task Rotation Swaps >92% of Active Top-32 SAE Latents
    ax = axes[2]
    ord3 = [
        ("task_single_emo", "Single\nEmo"),
        ("persp_expression", "Persp\nExpr."),
        ("task_multi_emo", "Multi\nEmo"),
        ("task_valence", "Task\nValence"),
        ("task_arousal", "Task\nArousal"),
        ("persp_experience", "Persp\nExper."),
        ("ctrl_syntax", "Ctrl\nSyntax"),
    ]
    x3 = np.arange(len(ord3))
    w3 = 0.27
    ax.bar(x3 - w3, [p3[k]["sae_recon_r2"] for k, _ in ord3], w3, label="Fixed-SAE Recon R²", color="#4C78A8", edgecolor="white")
    ax.bar(x3, [p3[k]["sae_mod_acc"] for k, _ in ord3], w3, label="Discrete Emo Module Acc", color="#2CA02C", edgecolor="white")
    ax.bar(x3 + w3, [p3[k]["top32_jaccard_vs_single"] for k, _ in ord3], w3, label="Top-32 Feature Jaccard vs Single", color="#E45756", edgecolor="white")
    ax.set_xticks(x3)
    ax.set_xticklabels([l for _, l in ord3], fontsize=7.4)
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("R² / Accuracy / Feature-Set Jaccard")
    ax.set_title("C. 85° Task Rotations Swap >92% of Active SAE Basis:\nTop-32 Jaccard Drops 1.00 → 0.055–0.075 Across Tasks")
    ax.legend(frameon=True, facecolor="white", framealpha=0.90, edgecolor="none", loc="upper right", fontsize=6.9)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Figure 20 (Exp 25): Mechanistic Unification — How L26–L28 GQA Switches Causally Write and Toggle L30 Unsupervised SAE Modules", fontsize=11.6, fontweight="bold", y=1.03)
    plt.tight_layout()
    save_both(fig, "fig20_sae_gqa_causal_bridge.png")


def make_fig21():
    d26 = json.load(open(os.path.join(R7_ROOT, "exp26_pragmatic_irony_results.json")))
    p1, p2, p3, p4 = d26["part1_layer_trajectory"], d26["part2_l30_sae_anatomy"], d26["part3_causal_interventions"], d26["part4_irony_patching"]

    fig, axes = plt.subplots(1, 3, figsize=(17.6, 5.1))

    # Panel A: Layer-by-Layer Internal Probe Pragmatic > Literal vs Output Logit Gap
    ax = axes[0]
    ls = sorted([int(k) for k in p1.keys()])
    ax.plot(ls, [p1[str(l)]["sarcasm"]["prag_gt_lit"] for l in ls], "o-", color="#E45756", lw=2.1, label="Sarcasm: Probe P(Prag > Lit)")
    ax.plot(ls, [p1[str(l)]["masked_internal"]["prag_gt_lit"] for l in ls], "s-", color="#4C78A8", lw=2.0, label="Masked Internal: Probe P(Int > Out)")
    ax.plot(ls, [1.0 - p1[str(l)]["masked_outward"]["prag_gt_lit"] for l in ls], "^--", color="#2CA02C", lw=1.8, label="Masked Outward: Probe P(Out > Int)")
    ax.axhline(0.361, color="#B22222", ls=":", lw=1.5, label="Sarcasm Final Output Logit (0.361!)")
    ax.axhline(0.5, color="gray", ls="--", lw=0.8)
    ax.annotate("Internal Probe knows\nirony (0.69), yet\noutput fails (0.36)!", xy=(32, 0.69), xytext=(15.5, 0.78),
                fontsize=7.3, fontweight="bold", color="#B22222",
                arrowprops=dict(arrowstyle="->", color="#B22222", lw=1.0))
    ax.set_xlabel("Layer Index (Qwen2.5-3B-Instruct)")
    ax.set_ylabel("Pairwise Dominance Accuracy")
    ax.set_ylim(0.25, 1.05)
    ax.set_title("A. Internal-vs-Output Dissociation on Verbal Irony:\nL30–L32 Probe Detects Irony While Output Reverts to Literal")
    ax.legend(frameon=True, facecolor="white", framealpha=0.90, edgecolor="none", loc="lower left", fontsize=6.8)
    ax.grid(alpha=0.25)

    # Panel B: Causal Interventions — LEACE-1D & Top-16 Shared CURE Literal Sarcasm Trap!
    ax = axes[1]
    ord3 = [
        ("1_intact", "Intact"),
        ("2_energy_matched_16h", "Energy-\nMatch"),
        ("3_GQA_L26_KV0_8h", "L26\nKV0"),
        ("5_GQA_L28_KV1_8h", "L28\nKV1"),
        ("7_causal_LEACE_1D_L30", "Causal\nLEACE-1D"),
        ("6_top16_shared_splitA", "Top-16\nShared"),
    ]
    x = np.arange(len(ord3))
    w = 0.26
    ax.bar(x - w, [p3[k]["sarcasm_prag_gt_lit"] for k, _ in ord3], w, label="Sarcasm Prag > Lit ↑", color="#E45756", edgecolor="white")
    ax.bar(x, [p3[k]["sincere_lit_gt_prag"] for k, _ in ord3], w, label="Sincere Control Acc", color="#2CA02C", edgecolor="white")
    ax.bar(x + w, [p3[k]["masked_out_gt_int"] for k, _ in ord3], w, label="Masked Outward Surface Acc", color="#F58518", edgecolor="white")
    ax.axhline(0.5, color="gray", ls="--", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in ord3], fontsize=7.4)
    ax.set_ylim(0.0, 1.15)
    ax.set_ylabel("Zero-Shot Behavioral Accuracy")
    ax.set_title("B. Causal Cure of Literal Sarcasm Trap:\nErasing 1D Valence / Top-16 Doubles Irony Acc (0.36→0.56/0.69)!")
    ax.legend(frameon=True, facecolor="white", framealpha=0.90, edgecolor="none", loc="upper right", fontsize=6.8)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Sarcasm -> Sincere Causal Irony Inversion Patching (Attn vs MLP + Top GQA)
    ax = axes[2]
    ls36 = list(range(36))
    af = [p4["attn_flip"][str(l)] for l in ls36]
    mf = [p4["mlp_flip"][str(l)] for l in ls36]
    ax.plot(ls36, af, "o-", color="#E45756", lw=1.9, markersize=3.8, label="Attention Irony Flip (L28 = +0.258)")
    ax.plot(ls36, mf, "s-", color="#4C78A8", lw=1.9, markersize=3.8, label="MLP Irony Flip (L31 = +0.252)")
    ax.annotate("#1 GQA: L28_KV1\n(+0.223)", xy=(28, af[28]), xytext=(14.5, 0.255),
                fontsize=7.4, fontweight="bold", color="#B22222",
                arrowprops=dict(arrowstyle="->", color="#B22222", lw=1.0))
    ax.annotate("L30–L32 MLPs\n(+0.19/+0.25/+0.15)", xy=(31, mf[31]), xytext=(15.0, 0.175),
                fontsize=7.3, fontweight="bold", color="#1F4E79",
                arrowprops=dict(arrowstyle="->", color="#1F4E79", lw=1.0))
    ax.axhline(0, color="black", lw=0.7)
    ax.set_xlabel("Layer Index (Sarcasm → Sincere Minimal Pair, N=36)")
    ax.set_ylabel("Normalized Causal Irony Inversion Flip")
    ax.set_ylim(-0.06, 0.34)
    ax.set_title("C. Pragmatic Irony Inversion Circuit:\nDriven by L28_KV1 Attention (#1) + L30–L32 Late MLPs")
    ax.legend(frameon=True, facecolor="white", framealpha=0.90, edgecolor="none", loc="upper left", fontsize=7.0)
    ax.grid(alpha=0.25)

    fig.suptitle("Figure 21 (Exp 26): Verbal Irony & Suppressed Emotion — Surface-Valence Trap, Causal LEACE-1D Cure, and L28_KV1 Inversion", fontsize=11.6, fontweight="bold", y=1.03)
    plt.tight_layout()
    save_both(fig, "fig21_pragmatic_irony_conflict.png")


def make_fig22():
    d27 = json.load(open(os.path.join(R7_ROOT, "exp27_base_vs_instruct_results.json")))["models"]
    d18 = json.load(open(os.path.join(R5_ROOT, "exp18_task_controlled_geom.json")))["models"]
    d22 = json.load(open(os.path.join(R6_ROOT, "exp22_entity_binding_results.json")))["models"]
    d24 = json.load(open(os.path.join(R6_ROOT, "exp24_task_rotation_circuit.json")))

    qb = d27["qwen25_3b_base"]
    sb = d27["smollm2_1.7b_base"]
    qi18 = d18["qwen25_3b_inst"]["layers"]["30"]["tasks"]
    qi22 = d22["qwen25_3b_inst"]
    si22 = d22["smollm2_1.7b_inst"]

    fig, axes = plt.subplots(1, 3, figsize=(17.6, 5.1))

    # Panel A: Paired Base vs Instruct Task Rotation Angles & Perspective Carving (Qwen2.5-3B)
    ax = axes[0]
    t_ord = [
        ("task_single_emo", "SingleEmo\n(Proc R²)"),
        ("task_valence", "Valence\n(Val R²)"),
        ("task_arousal", "Arousal\n(θ/90°)"),
        ("persp_experience", "Experience\n(θ/90°)"),
        ("persp_experience_sh", "Experience\n(Sh2D ↓)"),
    ]
    base_vals = [
        qb["part_a_task_geometry"]["task_single_emo"]["proc_r2"],
        qb["part_a_task_geometry"]["task_valence"]["val_loo_r2"],
        qb["part_a_task_geometry"]["task_arousal"]["angle1_to_ref_deg"] / 90.0,
        qb["part_a_task_geometry"]["persp_experience"]["angle1_to_ref_deg"] / 90.0,
        qb["part_a_task_geometry"]["persp_experience"]["shared_2d_energy"],
    ]
    inst_vals = [
        qi18["task_single_emo"]["proc_r2"],
        qi18["task_valence"]["val_loo_r2"],
        qi18["task_arousal"]["p_angle1_deg"] / 90.0,
        qi18["persp_experience"]["p_angle1_deg"] / 90.0,
        qi18["persp_experience"]["shared_2d_energy_frac"],
    ]
    x = np.arange(len(t_ord))
    w = 0.34
    ax.bar(x - w / 2, base_vals, w, label="Qwen2.5-3B BASE (Pretrain Only)", color="#4C78A8", edgecolor="white")
    ax.bar(x + w / 2, inst_vals, w, label="Qwen2.5-3B INSTRUCT (+SFT/RLHF)", color="#F58518", edgecolor="white")
    for xi, (vb, vi) in enumerate(zip(base_vals, inst_vals)):
        ax.text(xi - w / 2, vb + 0.015, f"{vb:.2f}", ha="center", va="bottom", fontsize=7.0)
        ax.text(xi + w / 2, vi + 0.015, f"{vi:.2f}", ha="center", va="bottom", fontsize=7.0)
    ax.annotate("SFT/RLHF specifically\ndecouples Experience\n(57° → 82°!)", xy=(3.17, 0.96), xytext=(2.85, 1.07),
                fontsize=7.0, fontweight="bold", color="#B22222",
                arrowprops=dict(arrowstyle="->", color="#B22222", lw=1.0))
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in t_ord], fontsize=7.4)
    ax.set_ylim(0.0, 1.26)
    ax.set_ylabel("Score / Normalized Angle (θ / 90°)")
    ax.set_title("A. Pretraining Builds 89° Arousal & 1D Valence;\nPost-Training Specifically Carves Experience Separation")
    ax.legend(frameon=True, facecolor="white", framealpha=0.90, edgecolor="none", loc="lower left", fontsize=6.9)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Exact Same 3-Stage GQA Circuit Exists in BASE -> Gain-Amplified by INSTRUCT!
    ax = axes[1]
    stages = [
        "Stage 1\nL26_KV0\n(Binding)",
        "Stage 2\nL27_KV0\n(Aro→Val)",
        "Stage 3\nL28_KV1\n(Expr→Exp)",
        "SmolLM2\nL16_KV7\n(Binding)",
        "SmolLM2\nL15_KV26\n(Binding)",
    ]
    b_gqa = [
        qb["part_b_binding"]["gqa_flips"]["L26_KV0"],
        qb["part_c_circuit"]["cross_task_gqa_patching"]["arousal_to_valence"]["gqa_geom_xfer"]["L27_KV0"],
        qb["part_c_circuit"]["cross_task_gqa_patching"]["expression_to_experience"]["gqa_geom_xfer"]["L28_KV1"],
        sb["part_b_binding"]["gqa_flips"]["L16_KV7"],
        sb["part_b_binding"]["gqa_flips"]["L15_KV26"],
    ]
    i_gqa = [
        qi22["query_swap_patching"]["gqa_kv_group_flips"]["L26_KV0"],
        d24["part_b_cross_task_patching"]["arousal_to_valence"]["gqa_kv_groups"]["L27_KV0"]["concept_geom_xfer"],
        d24["part_b_cross_task_patching"]["expression_to_experience"]["gqa_kv_groups"]["L28_KV1"]["concept_geom_xfer"],
        si22["query_swap_patching"]["gqa_kv_group_flips"]["L16_KV7"],
        si22["query_swap_patching"]["gqa_kv_group_flips"]["L15_KV26"],
    ]
    x2 = np.arange(len(stages))
    ax.bar(x2 - w / 2, b_gqa, w, label="BASE (Pretraining Only)", color="#4C78A8", edgecolor="white")
    ax.bar(x2 + w / 2, i_gqa, w, label="INSTRUCT (Gain Amplified!)", color="#E45756", edgecolor="white")
    for xi, (vb, vi) in enumerate(zip(b_gqa, i_gqa)):
        ax.text(xi - w / 2, vb + 0.015, f"{vb:.2f}", ha="center", va="bottom", fontsize=7.0)
        ax.text(xi + w / 2, vi + 0.015, f"{vi:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax.axvline(2.5, color="gray", ls=":", lw=1.1)
    ax.set_xticks(x2)
    ax.set_xticklabels(stages, fontsize=7.2)
    ax.set_ylim(0.0, 0.82)
    ax.set_ylabel("Single GQA KV-Group Causal Flip / Transfer")
    ax.set_title("B. Exact Same Rank-#1 GQA Heads Exist in BASE:\nPost-Training Amplifies Gain (+18% to +103%), Not Topology!")
    ax.legend(frameon=True, facecolor="white", framealpha=0.90, edgecolor="none", loc="upper right", fontsize=6.9)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: L28_KV1 Ablation Dissociation in Qwen2.5-3B BASE vs INSTRUCT
    ax = axes[2]
    b_ab = qb["part_c_circuit"]["ablation_across_tasks"]
    i_ab = d24["part_a_ablation_across_tasks"]
    metrics_c = ["SingleEmo\nProc R²\n(Intact)", "SingleEmo\nProc R²\n(Abl L28_KV1)", "Valence\nLOO R²\n(Abl L28_KV1)", "Arousal\nLOO R²\n(Abl L28_KV1)"]
    bv_c = [
        b_ab["1_intact"]["task_single_emo"]["proc_r2"],
        b_ab["3_GQA_L28_KV1_8h"]["task_single_emo"]["proc_r2"],
        b_ab["3_GQA_L28_KV1_8h"]["task_valence"]["val_loo_r2"],
        b_ab["3_GQA_L28_KV1_8h"]["task_arousal"]["aro_loo_r2"],
    ]
    iv_c = [
        i_ab["1_intact"]["task_single_emo"]["proc_r2"],
        i_ab["10_GQA_L28_KV1_8h"]["task_single_emo"]["proc_r2"],
        i_ab["10_GQA_L28_KV1_8h"]["task_valence"]["val_loo_r2"],
        i_ab["10_GQA_L28_KV1_8h"]["task_arousal"]["aro_loo_r2"],
    ]
    x3 = np.arange(len(metrics_c))
    ax.bar(x3 - w / 2, bv_c, w, label="Qwen2.5-3B BASE", color="#4C78A8", edgecolor="white")
    ax.bar(x3 + w / 2, iv_c, w, label="Qwen2.5-3B INSTRUCT", color="#2CA02C", edgecolor="white")
    for xi, (vb, vi) in enumerate(zip(bv_c, iv_c)):
        ax.text(xi - w / 2, vb + 0.015, f"{vb:.2f}", ha="center", va="bottom", fontsize=7.2)
        ax.text(xi + w / 2, vi + 0.015, f"{vi:.2f}", ha="center", va="bottom", fontsize=7.2)
    ax.set_xticks(x3)
    ax.set_xticklabels(metrics_c, fontsize=7.5)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Held-Out Split-B Geometric Score")
    ax.set_title("C. Identical L28_KV1 Task Dissociation in BASE:\nCrushes SingleEmo (0.85→0.37), Spares Val (+0.81) & Aro!")
    ax.legend(frameon=True, facecolor="white", framealpha=0.90, edgecolor="none", loc="upper right", fontsize=7.0)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Figure 22 (Exp 27): Pretraining Emergence vs. Post-Training Gain Carving — Paired Base → Instruct Anatomy", fontsize=11.8, fontweight="bold", y=1.03)
    plt.tight_layout()
    save_both(fig, "fig22_base_vs_instruct_origin.png")


def make_fig23():
    d28 = json.load(open(os.path.join(R7_ROOT, "exp28_cross_concept_results.json")))["domains"]
    d29 = json.load(open(os.path.join(R7_ROOT, "exp29_multiturn_empathy_results.json")))
    d16 = json.load(open(os.path.join(R5_ROOT, "exp16_per_rater_mixed_leace.json")))["models"]["qwen25_3b_inst_L30"]

    fig, axes = plt.subplots(1, 3, figsize=(17.6, 5.1))

    # Panel A: Exp 28 Cross-Concept Falsification Boundary (Emotion & Moral Dilemmas vs Physical Cycles!)
    ax = axes[0]
    doms = ["Emotions\n(Exp 16)", "Moral\nDilemmas", "Physical\nCompass", "Calendar\nMonths"]
    xd = np.arange(len(doms))
    w = 0.25
    norm2d_mix = [
        d16["by_prompt_mode"]["single"]["category_norms"]["go_within_rater_opp"]["norm2d_rel_go_single"],
        d28["schwartz_values"]["norms"]["oppmix_2d"],
        d28["physical_compass"]["norms"]["oppmix_2d"],
        d28["physical_months"]["norms"]["oppmix_2d"],
    ]
    auc_2d = [
        d16["by_prompt_mode"]["single"]["separability_auc"]["opp_coexist_vs_neutral_2d_auc"],
        d28["schwartz_values"]["aucs"]["oppmix_vs_neutral_2d"],
        d28["physical_compass"]["aucs"]["oppmix_vs_neutral_2d"],
        d28["physical_months"]["aucs"]["oppmix_vs_neutral_2d"],
    ]
    auc_orth = [
        d16["by_prompt_mode"]["single"]["separability_auc"]["opp_coexist_vs_neutral_orth_auc"],
        d28["schwartz_values"]["aucs"]["oppmix_vs_neutral_orth"],
        d28["physical_compass"]["aucs"]["oppmix_vs_neutral_orth"],
        d28["physical_months"]["aucs"]["oppmix_vs_neutral_orth"],
    ]
    ax.bar(xd - w, [v / 2.2 for v in norm2d_mix], w, label="OppMix 2D Norm (÷2.2; <0.4 = Cancel)", color="#E45756", edgecolor="white")
    ax.bar(xd, auc_2d, w, label="Mix vs Neutral 2D AUC", color="#F58518", edgecolor="white")
    ax.bar(xd + w, auc_orth, w, label="Mix vs Neutral Orth AUC", color="#4C78A8", edgecolor="white")
    ax.axvline(1.5, color="black", ls="--", lw=1.0)
    ax.text(0.5, 1.04, "Subjective Coexistable", ha="center", fontsize=7.4, fontweight="bold", color="#1F4E79")
    ax.text(2.5, 1.04, "Physical Mutually Exclusive", ha="center", fontsize=7.4, fontweight="bold", color="#900000")
    ax.set_xticks(xd)
    ax.set_xticklabels(doms, fontsize=7.8)
    ax.set_ylim(0.0, 1.15)
    ax.set_ylabel("Normalized 2D Norm / ROC-AUC")
    ax.set_title("A. Exp 28 Cross-Concept Falsification Boundary:\n2D Origin Cancellation Occurs ONLY in Coexistable Domains!")
    ax.legend(frameon=True, facecolor="white", framealpha=0.90, edgecolor="none", loc="lower right", fontsize=6.6)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Exp 28 Causal LEACE-2D Double Dissociation in Schwartz Moral Dilemmas (vs Compass)
    ax = axes[1]
    conds_b = ["Intact", "LEACE-1D", "LEACE-2D", "RAND-2D"]
    keys_b = ["intact", "causal_LEACE_1D", "causal_LEACE_2D", "causal_RAND_2D"]
    xb = np.arange(len(conds_b))
    sv = d28["schwartz_values"]["causal_leace"]
    pc = d28["physical_compass"]["causal_leace"]
    ax.bar(xb - w, [sv[k]["single_zs_acc"] for k in keys_b], w, label="Moral Single Acc (Drops)", color="#E45756", edgecolor="white")
    ax.bar(xb, [sv[k]["oppmix_t2"] for k in keys_b], w, label="Moral Dilemma T2 (DOUBLES!)", color="#2CA02C", edgecolor="white")
    ax.bar(xb + w, [sv[k]["oppmix_t3"] for k in keys_b], w, label="Moral Dilemma T3 (0.35→0.67!)", color="#4C78A8", edgecolor="white")
    ax.plot(xb, [pc[k]["oppmix_t2"] for k in keys_b], "ko--", lw=1.6, markersize=5.0, label="Physical Compass T2 (Flat!)")
    ax.set_xticks(xb)
    ax.set_xticklabels(conds_b, fontsize=7.8)
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("Zero-Shot Accuracy / Opposite-Pair Recovery")
    ax.set_title("B. Causal LEACE Double Dissociation Beyond Emotions:\nMoral Dilemmas Double (0.125→0.250); Compass Flat (0.08)")
    ax.legend(frameon=True, facecolor="white", framealpha=0.90, edgecolor="none", loc="upper right", fontsize=6.6)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Exp 29 Multi-Turn Causal Contagion Interventions (Independent mE5-large Evaluation of Assistant Replies)
    ax = axes[2]
    p3 = d29["part3_causal_contagion"]
    ord_c = [
        ("1_Intact_Assistant", "Intact\nAsst"),
        ("2_EnergyMatched_16h_Ctrl", "Energy-\nMatch"),
        ("3_Ablate_L26_KV0_8h", "Abl L26\nKV0"),
        ("4_Ablate_L28_KV1_8h", "Abl L28\nKV1"),
        ("5_Ablate_Top16_Shared", "Abl Top16\nShared"),
        ("6_Inject_UserNeg_Primal_L26", "Inject User\nNeg L26"),
    ]
    xc = np.arange(len(ord_c))
    ax.bar(xc - w, [p3[k]["neg_contagion_prob"] for k, _ in ord_c], w, label="Neg Contagion Prob", color="#E45756", edgecolor="white")
    ax.bar(xc, [p3[k]["exact_user_emo_echo_prob"] for k, _ in ord_c], w, label="Exact User-Emo Echo Prob", color="#F58518", edgecolor="white")
    ax.bar(xc + w, [p3[k]["pos_support_prob"] for k, _ in ord_c], w, label="Supportive Pos Tone Prob", color="#2CA02C", edgecolor="white")
    ax.set_xticks(xc)
    ax.set_xticklabels([l for _, l in ord_c], fontsize=7.2)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Independent mE5 Probability on Assistant Reply")
    ax.set_title("C. Exp 29 Multi-Turn Empathy vs. Emotional Contagion:\nRole-Isolation Ablations vs. Direct Primal Contagion")
    ax.legend(frameon=True, facecolor="white", framealpha=0.90, edgecolor="none", loc="upper left", fontsize=6.8)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Figure 23 (Exp 28 & 29): Cross-Concept Falsification Boundary (Moral Dilemmas vs. Physical Cycles) and Multi-Turn Contagion", fontsize=11.6, fontweight="bold", y=1.03)
    plt.tight_layout()
    save_both(fig, "fig23_cross_concept_and_multiturn.png")


if __name__ == "__main__":
    targets = sys.argv[1:] if len(sys.argv) > 1 else ["20", "21", "22", "23"]
    if "20" in targets:
        make_fig20()
    if "21" in targets:
        make_fig21()
    if "22" in targets:
        make_fig22()
    if "23" in targets:
        make_fig23()
