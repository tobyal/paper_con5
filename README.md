# Emotion Representation Geometry AutoResearch (`paper_con5`)

An open-ended, multi-round empirical investigation into the **geometric organization of emotion and human concepts in pretrained language models**, building upon the core scientific question of **Yamauchi & Aizawa (ACL 2026, Best Theme Paper)** (*Mapping the Circumplex of Affect: Geometric Analysis of Emotion Representations via Hyperspherical Contrastive Learning*).

Across **4 rounds and 15 experimental suites (`Exp 01`–`Exp 15`)** spanning **7 model architectures/checkpoints** (`mE5-large`, `mxbai-embed-large-v1`, `Qwen3-Embedding-4B`, `Qwen2.5-3B` Base/Instruct, `SmolLM2-1.7B` Base/Instruct, and `Mamba-1.4B` SSM) and **3 concept domains** (Emolit-12 & GoEmotions emotions, Schwartz's 20 basic human values, and controlled PDTB 4-class discourse relations), this repository documents 17 empirical findings (`F1`–`F17`), full reproducible code, verified JSON results, and 11 multi-panel figures.

---

## Research Reports

- **Rounds 1–2 (`Exp 01`–`Exp 08`, Findings `F1`–`F8`)**: [reports/research_report.md](reports/research_report.md)
  - Baseline reproduction (`CircularCSE` / `SoftCSE` / `SINCERE` / `CE` × `GPT`/`nGPT`), `CD-r` 1D-confounding analysis (`F1`), depth decoupling & Dynamic Spectral Routing (`F2`–`F3`), Static vs. Confusion dissociation (`F4`), `DualGram` Pareto dominance (`F5`), mixed-emotion antipodal cancellation (`F6`), Geometry vs. Semantics & `nGPT` LR ablation (`F7`), causal steering & dual-appraisal binding (`F8`).
- **Round 3 (`Exp 09`–`Exp 12`, Findings `F9`–`F14`)**: [reports/research_report_round3.md](reports/research_report_round3.md)
  - `Qwen2.5-3B` Attention vs. MLP causal mean-ablation double dissociation (`F9`), cross-architecture Dynamic Spectral Routing comparing `Mamba-1.4B` SSM vs. `SmolLM2-1.7B` & `Qwen2.5-3B` Transformers (`F10`), causal asymmetry origin ($V W_U^\top$) & Primal–Dual steering trade-off (`F11`–`F12`), `NonNeg_SparseBasis` & multi-slot mixed-emotion decoding (`F13`), cross-domain generalization to Schwartz 20-Values and PDTB Discourse 3D simplex (`F14`).
- **Round 4 (`Exp 13`–`Exp 15`, Findings `F15`–`F17`)**: [reports/research_report_round4.md](reports/research_report_round4.md)
  - Primal–Dual interpolation $u(\gamma)$ in open-ended free-text generation & unmasking the Perplexity/Classifier evaluation trap (`F15`), 128-head attribution, alternating GQA KV-group routing bus (`L26 KV-0 → L28 KV-1 → L30/31 KV-0`), and 16-head (`2.8%`) cross-domain universal routing core (`F16`), native LLM mixed-emotion 2D antipodal cancellation (`0.61×`) + high-D orthogonal non-negative superposition (`1.29×`) & two-clause token trajectory (`F17`).

- **Round 5 (`Exp 16`–`Exp 20`, Findings `F18`–`F22`)**: [reports/research_report_round5.md](reports/research_report_round5.md)
  - Per-rater GoEmotions mixed-emotion auditing & causal LEACE (`F18`), unsupervised Top-K SAE sparse modules (`F19`), task-controlled common-basis geometry (`F20`), head specificity audit (`F21`), matched-strength steering & static-vs-functional dissociation (`F22`).
- **Round 6 (`Exp 21`–`Exp 24`, Findings `F23`–`F26`)**: [reports/research_report_round6.md](reports/research_report_round6.md)
  - Cross-scale & SSM vs. Transformer LEACE/SAE (`F23`), entity-binding vs. same-subject coexistence circuit (`F24`), dynamic compositional steering (`F25`), task-rotation GQA circuit (`F26`).
- **Round 7 (`Exp 25`–`Exp 29`, Findings `F27`–`F35`)**: [reports/research_report_round7.md](reports/research_report_round7.md)
  - SAE × GQA causal bridge (`F27`–`F28`), pragmatic irony & surface-vs-deep conflict (`F29`–`F30`), paired Base vs. Instruct origin (`F31`–`F32`), moral dilemma vs. physical compass boundary (`F33`), multi-turn emotion dynamics & empathy contagion (`F34`–`F35`).
- **Round 8 — Beyond Bipolar Affect (`Exp 30`–`Exp 33`, Findings `F36`–`F41`, `Fig 24`–`Fig 27`)**: [reports/research_report_round8.md](reports/research_report_round8.md)
  - Brand-new word-count-balanced 4×4 factorial $(p, n)$ + Larsen–McGraw (2011) benchmark (`data/esm_factorial_dataset.json`); pre-query **Acute Evaluative Cone** ($54^\circ	ext{--}67^\circ$ across 5 models including Mamba-1.4B SSM) & **sub-additive composition** (`F36`–`F37`); task-driven unipolar orthogonalization ($84^\circ	ext{--}89^\circ$) vs. Cacioppo's bipolar funnel, behavioral negativity dominance, and $s 
eq 	ext{Arousal}$ (`F38`); **4-way causal `LEACE_P/N/V/S` mirror double dissociation** & cross-cell 1D P-restoration (`F39`); frequency-matched SAE audit & honest cross-task null (`F40`); real-world per-rater GoEmotions consensus stratification (`2+ Rater Coexist > Inter-Rater Disagree`, $p=0.0011$) & cross-concept angle gradient (`F41`).
- **Round 9 — Origin, Cross-Family Universality & Circuits (`Exp 34`–`Exp 36`, Findings `F42`–`F46`, `Fig 28`–`Fig 30`)**: [reports/research_report_round9.md](reports/research_report_round9.md)
  - Cross-family Base vs. Instruct origin of asymmetric negativity dominance (`Qwen2.5`, `Llama-3.2`, `Gemma-2`), final-4-layer logit-lens burst, bipolar readout leakage & surgical `LEACE_N_only` de-biasing (`F42`); universal 3-family 4-way causal double dissociation (`Qwen2.5-7B`, `Llama-3.2-3B`, `Gemma-2-2B`), downstream 4-action supportive decision mirror dissociation, and blind cross-family judged open-ended empathetic generation + autoregressive KV-cache bypass boundary (`F43`–`F44`); layerwise L18–L19 bifurcation, scale-shifting Attn-vs-MLP division of labor, and causal 12-head hub ablation & bidirectional cross-task head patching (`F45`–`F46`).

- **Round 10 — Task-Dependent Aggregation & Rigorous Falsification (`Exp 37`–`Exp 40` + `Exp 39B`, Findings `F47`–`F50`, `Fig 31`–`Fig 34`)**: [reports/research_report_round10.md](reports/research_report_round10.md)
  - Acute-cone specificity audit with non-affective 4×4 physical-antonym & visual×acoustic vividness controls (`F47`: falsifies emotion-uniqueness of ~60° angle while confirming semantic domain-specificity of $e_s^{	ext{affect}}$); unified fixed-raw coordinate tracking (`F48`: 10×–50× bipolar funnel via 74°–88° readout rotation without full-$D$ erasure + causal `narrative_end` 2D cross-position transport); single fixed-projector causal dissociation (`F49`: pre-query `narrative_end` `LEACE_S` `-45%/-55%` keeping `Span_V` 100%, continuous $\lambda \in [0,1.25]$ norm-matched sweep, non-affective physical control, cross-scenario 1D restoration); zero-shot generalization from 42 artificial Set-A texts to a 144-item 5-contrast benchmark (`data/exp40_independent_diagnostics.json`, zero-emotion-word implicit pragmatics `AUC=0.96–1.00`) and 491 real-world per-rater GoEmotions comments (`F50`).

---

## Repository Structure

```text
paper_con5/
├── reports/                     # Round 1-2, Round 3, and Round 4 research reports (GitHub-ready)
├── results/
│   └── figures/                 # All 11 multi-panel figures (fig1 through fig11)
├── experiments/                 # Verified JSON summaries & metrics for Exp 01-15
├── src/                         # All training, probing, causal ablation, steering & plotting scripts
│   ├── metrics.py               # Geometry, Procrustes, Cyclic Kendall tau, VAD, confusion metrics
│   ├── models.py                # GPT/nGPT heads, SINCERE/SoftCSE/CircularCSE/DualGram/BivarCirc
│   ├── train_exp.py             # Exp 01, 04, 05 training & evaluation driver
│   ├── exp02_pretrained_probe.py
│   ├── exp06_causal_and_appraisal.py
│   ├── exp07_mixed_emotions.py
│   ├── exp08_goemotions_confirmatory.py
│   ├── exp09_circuit_ablation.py
│   ├── exp10_asymmetry_and_svf.py
│   ├── exp10b_primal_dual_control.py
│   ├── exp11_multivector_mixed.py
│   ├── exp12_crossdomain_values_discourse.py
│   ├── exp13_primal_dual_generation.py
│   ├── exp14_head_localization_crossdomain.py
│   ├── exp15_llm_native_mixed_sparse.py
│   ├── make_figures.py / make_figures_round3.py / make_figures_round4.py
│   └── summarize_results.py / summarize_round3.py
└── refs/
    └── abstracts.txt            # Reference literature abstracts (ACL/EMNLP/NAACL 2025-2026)
```

---

## Reproducing Datasets & Models

Large model caches (`.hf_cache/`), embedding dumps (`*.npz`), and third-party corpora (`seed_paper/`, `data/`) are excluded via `.gitignore`:

1. **Seed Paper & Emolit-12**: Clone [yama11235/EmpiricalCircumplexModel](https://github.com/yama11235/EmpiricalCircumplexModel) into `seed_paper/EmpiricalCircumplexModel/`.
2. **GoEmotions**: Place raw `train.tsv`, `dev.tsv`, `test.tsv`, and `emotions.txt` under `data/goemotions/`.
3. **Schwartz 20 Human Values**: Clone [DeepRCL/Steering_Geometry](https://github.com/DeepRCL/Steering_Geometry) into `data/steering_geometry_repo/` and place `final_dataset_200.csv` under `data/schwartz/`.
4. **Environment**: Python 3.10+, PyTorch 2.6+ (CUDA), `transformers`, `scikit-learn`, `scipy`, `pandas`, `matplotlib`. Experiments were executed on NVIDIA RTX A6000 (48 GB) GPUs.
