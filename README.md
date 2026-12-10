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
