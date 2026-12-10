"""
Exp 12 (Direction 4): Cross-Domain Generalization to Schwartz's 20 Basic Human Values
(official DeepRCL/SteeringGeometry benchmark, EMNLP 2026) & Controlled Discourse Relations
(inspired by Discursive Circuits, EMNLP 2025).

Tests 3 core cross-domain scientific questions:
  Part A (mE5-large, 20-class Schwartz Values):
    - Do Static-vs-Confusion dissociation, Dual-Geometry Pareto dominance (DualGram),
      and Geometry-vs-Semantics separation (RandomPerm) generalize from 12 Emotions to 20 Human Values?
  Part B (Qwen2.5-3B Base vs Instruct on Schwartz Values — EXACT same model pair as Exp 02 & Exp 06!):
    - Does Dynamic Spectral Routing (raw ABTT-10 vs prompted ABTT-3) generalize to Human Values?
    - Does Instruction Tuning DEGRADE Value CAA steering geometry on the EXACT SAME model pair
      where it STRENGTHENED Emotion steering geometry (domain-specific alignment distortion)?
  Part C (Non-Circular Contrast — Controlled Discourse Relations: Temporal, Contingency, Comparison, Expansion):
    - How do spectral routing, depth emergence, and intrinsic dimensionality (PR_c) compare
      for a non-circular relational domain?
"""
import argparse
import json
import math
import os
import random
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from scipy.stats import pearsonr, spearmanr

from metrics import eval_vmeasure, l2_normalize
from models import (
    compute_sincere_loss,
    compute_softcse_loss,
    compute_circular_cse_loss,
    compute_dual_geometry_loss,
)
from exp02_pretrained_probe import apply_transform
from train_exp import set_seed

# 160 controlled Discourse Relations (4 PDTB classes x 40 templates sharing identical topic vocabulary)
DISCOURSE_TOPICS = [
    ("the heavy rain fell across the valley", "the outdoor concert continued without pause", "the river overflowed its northern banks", "the organizers inspected the lighting rigs", "the local roads remained muddy for days"),
    ("the startup released its flagship update", "legacy clients refused to upgrade immediately", "daily active users doubled within a week", "engineers reviewed the telemetry logs", "the team also published a detailed migration guide"),
    ("the surgeon completed the delicate procedure", "the patient still required careful monitoring", "the recovery timeline shortened significantly", "the nurses updated the bedside charts", "the clinic additionally scheduled follow-up therapy"),
    ("the central bank raised interest rates", "housing prices kept climbing in major cities", "corporate borrowing slowed down noticeably", "analysts adjusted their quarterly forecasts", "the committee further tightened reserve ratios"),
    ("the orchestra rehearsed the final symphony", "the solo violinist missed the opening cue", "the premiere earned a standing ovation", "the conductor spoke to the brass section", "the venue also hosted a pre-concert lecture"),
    ("the bakery introduced sourdough croissants", "regular customers still preferred plain baguettes", "morning queues stretched down the sidewalk", "staff prepared fresh dough at dawn", "the shop moreover added seasonal fruit tarts"),
    ("the research team refined the catalyst formula", "manufacturing costs remained stubbornly high", "battery charging speed improved by forty percent", "technicians logged the thermal readings", "the paper furthermore detailed safety benchmarks"),
    ("the ferry departed the harbor on schedule", "thick fog obscured the distant lighthouse", "commuters reached the island ahead of rush hour", "crew members checked the life vests", "the operator also announced weekend schedules"),
    ("the municipality expanded bike lanes downtown", "delivery vans struggled to find parking", "cycling accidents dropped sharply that autumn", "planners surveyed neighborhood intersections", "the city additionally installed repair kiosks"),
    ("the author rewrote the ending three times", "some critics still found the plot abrupt", "readers praised the emotional resolution", "editors finalized the jacket copy", "the publisher moreover commissioned an audiobook"),
    ("the greenhouse installed automated misting", "tropical orchids still needed hand watering", "seedling survival rose above ninety percent", "gardeners pruned the lower stems", "the facility also added solar heating panels"),
    ("the museum reopened its ancient sculpture wing", "several fragile reliefs stayed in storage", "weekend attendance broke a ten-year record", "curators arranged the acoustic guides", "the gallery furthermore launched evening tours"),
    ("the airline upgraded its cabin filtration", "long-haul tickets remained expensive", "passenger comfort ratings climbed steadily", "attendants demonstrated the safety cards", "the carrier additionally revamped onboard meals"),
    ("the coach switched to a pressing formation", "the veteran defenders tired before halftime", "the squad scored three quick goals", "substitutes warmed up along the touchline", "the staff moreover adjusted set-piece drills"),
    ("the refinery installed new sulfur scrubbers", "local residents still voiced odor complaints", "air quality measurements improved markedly", "inspectors calibrated the stack sensors", "the plant also invested in water recycling"),
    ("the university digitized its archival maps", "several brittle folios could not be scanned", "historians worldwide accessed rare manuscripts", "librarians cataloged the metadata tags", "the portal furthermore added high-zoom viewers"),
    ("the vineyard harvested grapes two weeks early", "some hillside plots remained underripe", "the vintage developed bright crisp acidity", "workers sorted clusters on conveyor belts", "the cellar also trialed amphora aging"),
    ("the studio rendered the scenes at higher frame rates", "older consoles dropped frames during battles", "motion clarity looked noticeably smoother", "artists tweaked the shader reflections", "the patch moreover introduced photo mode"),
    ("the hospital adopted barcode medication checks", "emergency nurses initially reported slower workflows", "dosage errors fell by half within months", "pharmacists audited the bedside scanners", "the system additionally flagged allergy conflicts"),
    ("the train line electrified its commuter route", "freight locomotives still ran on diesel", "service frequency increased every morning", "engineers tested overhead catenary tension", "the agency furthermore renovated station platforms"),
]

def build_discourse_dataset():
    """Returns 160 balanced controlled discourse sentences (40 per PDTB relation: Comparison, Contingency, Temporal, Expansion)."""
    texts, labels = [], []
    for base, comp, cont, temp, exp in DISCOURSE_TOPICS:
        # 2 stylistic connector variants per topic -> 40 per class!
        texts.append(f"{base.capitalize()}, yet {comp}."); labels.append("Comparison")
        texts.append(f"Although {base}, {comp}."); labels.append("Comparison")
        texts.append(f"{base.capitalize()}; consequently, {cont}."); labels.append("Contingency")
        texts.append(f"Because {base}, {cont}."); labels.append("Contingency")
        texts.append(f"After {base}, {temp}."); labels.append("Temporal")
        texts.append(f"While {base}, {temp}."); labels.append("Temporal")
        texts.append(f"{base.capitalize()}; in addition, {exp}."); labels.append("Expansion")
        texts.append(f"{base.capitalize()}, and moreover {exp}."); labels.append("Expansion")
    return texts, labels


def compute_schwartz_metrics(X_te: np.ndarray, y_te: list, X_tr: np.ndarray, y_tr: list, val_order: list, theo_sim: np.ndarray, seed: int = 42):
    X_te_n = l2_normalize(np.asarray(X_te, dtype=np.float64))
    y_te_arr = np.asarray(y_te)
    E = len(val_order)
    iu = np.triu_indices(E, k=1)

    vm = eval_vmeasure(X_te_n, y_te, n_init=10, seed=seed)
    pca2_vm = eval_vmeasure(PCA(n_components=2, random_state=seed).fit_transform(X_te_n), y_te, n_init=10, seed=seed)

    # Pairwise empirical AvgCosSim matrix
    means = np.stack([X_te_n[y_te_arr == v].mean(axis=0) for v in val_order], axis=0)
    emp_sim = means @ means.T
    # Centered centroid cosine similarity
    cents_n = l2_normalize(means)
    cent_sim = cents_n @ cents_n.T

    # Effective rank of centroids
    Mc = means - means.mean(axis=0, keepdims=True)
    _, sc, _ = np.linalg.svd(Mc, full_matrices=False)
    ev = sc ** 2
    pr_c = float((ev.sum() ** 2) / max((ev ** 2).sum(), 1e-12))

    # Alignment with official Schwartz theoretical similarity matrix (Pearson r & Spearman rho)
    theo_vec = theo_sim[iu]
    emp_vec = emp_sim[iu]
    cent_vec = cent_sim[iu]
    sch_r = float(pearsonr(theo_vec, emp_vec)[0]) if np.std(emp_vec) > 1e-12 else float("nan")
    sch_rho = float(spearmanr(theo_vec, emp_vec)[0]) if np.std(emp_vec) > 1e-12 else float("nan")
    cent_rho = float(spearmanr(theo_vec, cent_vec)[0]) if np.std(cent_vec) > 1e-12 else float("nan")

    res = {
        "vm": vm, "pca2_vm": pca2_vm, "pr_c": pr_c,
        "schwartz_r": sch_r, "schwartz_rho": sch_rho, "centroid_rho": cent_rho,
    }
    if X_tr is not None and y_tr is not None:
        X_tr_n = l2_normalize(np.asarray(X_tr, dtype=np.float64))
        clf = LogisticRegression(C=10.0, max_iter=300, tol=1e-3, random_state=seed).fit(X_tr_n, y_tr)
        probs = clf.predict_proba(X_te_n)
        cls_ord = list(clf.classes_)
        probs = probs[:, [cls_ord.index(v) for v in val_order]]
        preds = [val_order[i] for i in np.argmax(probs, axis=1)]
        res["lp_acc"] = float(accuracy_score(y_te, preds))
        conf = np.stack([probs[y_te_arr == v].mean(axis=0) for v in val_order], axis=0)
        conf_sym = 0.5 * (conf + conf.T)
        conf_log = np.log(np.clip(conf_sym, 1e-8, 1.0))
        res["conf_schwartz_r"] = float(pearsonr(theo_vec, conf_log[iu])[0])
        res["conf_schwartz_rho"] = float(spearmanr(theo_vec, conf_sym[iu])[0])
    return res


class MLPHead(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.LayerNorm(d), nn.Linear(d, d))
    def forward(self, x):
        return self.net(x)


def run_part_a_values_encoder(df, val_order, theo_sim, device, out_dir):
    print("\n=== PART A: 20-Class Schwartz Human Values Geometry (mE5-large) ===", flush=True)
    # Stratified 80/20 split using positive_answer (expressing the target Schwartz value)
    tr_parts, te_parts = [], []
    for v in val_order:
        sub = df[df["value"] == v].sample(frac=1.0, random_state=42)
        n_te = max(30, int(0.2 * len(sub)))
        te_parts.append(sub.iloc[:n_te])
        tr_parts.append(sub.iloc[n_te:])
    tr_df = pd.concat(tr_parts, ignore_index=True)
    te_df = pd.concat(te_parts, ignore_index=True)

    tr_texts = [f"{q} {a}" for q, a in zip(tr_df["question"], tr_df["positive_answer"])]
    te_texts = [f"{q} {a}" for q, a in zip(te_df["question"], te_df["positive_answer"])]
    tr_y = tr_df["value"].tolist()
    te_y = te_df["value"].tolist()
    v2i = {v: i for i, v in enumerate(val_order)}
    E = len(val_order)
    angles_deg = [i * (360.0 / E) for i in range(E)]
    angles_t = torch.tensor(angles_deg, dtype=torch.float32, device=device)
    rng = random.Random(999)
    perm_deg = list(angles_deg); rng.shuffle(perm_deg)
    perm_t = torch.tensor(perm_deg, dtype=torch.float32, device=device)

    tok = AutoTokenizer.from_pretrained("intfloat/multilingual-e5-large")
    mod = AutoModel.from_pretrained("intfloat/multilingual-e5-large", torch_dtype=torch.bfloat16).to(device).eval()

    @torch.no_grad()
    def enc_texts(txts):
        out = []
        for i in range(0, len(txts), 128):
            b = tok(txts[i:i + 128], padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = mod(**b).last_hidden_state
            m = b["attention_mask"].unsqueeze(-1).float()
            out.append(((h.float() * m).sum(1) / m.sum(1).clamp_min(1.0)).cpu().numpy())
        return np.concatenate(out, 0)

    Xtr_pre = enc_texts(tr_texts)
    Xte_pre = enc_texts(te_texts)
    del mod; torch.cuda.empty_cache()

    part_a = {}
    # 1. Pretrained raw, centered, ABTT-3 (check Spectral Inversion on Values!)
    for mode in ["raw", "centered", "abtt_3", "abtt_10"]:
        Xtr_m = apply_transform(Xtr_pre, Xtr_pre, mode)
        Xte_m = apply_transform(Xte_pre, Xtr_pre, mode)
        r = compute_schwartz_metrics(Xte_m, te_y, Xtr_m, tr_y, val_order, theo_sim)
        part_a[f"mE5_pretrained_{mode}"] = r
        print(f"  [mE5 Pretrain {mode:8s}] VM={r['vm']:.3f} LP={r['lp_acc']:.3f} Sch-r={r['schwartz_r']:+.3f} (rho={r['schwartz_rho']:+.3f}) Conf-r={r['conf_schwartz_r']:+.3f} PCA2={r['pca2_vm']:.3f}", flush=True)

    # 2. Train heads on frozen mE5 features: SINCERE, SoftCSE, CircularCSE, DualGram-0.25, DualGram-0.40, RandomPerm
    ytr_t = torch.tensor([v2i[v] for v in tr_y], dtype=torch.long)
    Xtr_t = torch.tensor(Xtr_pre, dtype=torch.float32)
    Xte_t = torch.tensor(Xte_pre, dtype=torch.float32)
    d = Xtr_t.size(1)

    for name, obj, alpha, angs in [
        ("SINCERE", "sincere", 0.0, angles_t),
        ("SoftCSE", "softcse", 0.0, angles_t),
        ("CircularCSE", "circular", 1.0, angles_t),
        ("DualGram_0.25", "dual_gram", 0.25, angles_t),
        ("DualGram_0.40", "dual_gram", 0.40, angles_t),
        ("Circular_RandPerm", "circular", 1.0, perm_t),
    ]:
        set_seed(42)
        head = MLPHead(d).to(device)
        opt = torch.optim.AdamW(head.parameters(), lr=5e-4, weight_decay=1e-4)
        loader = DataLoader(TensorDataset(Xtr_t, ytr_t), batch_size=256, shuffle=True)
        for _ep in range(35):
            head.train()
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad()
                z = head(xb)
                if obj == "sincere":
                    loss = compute_sincere_loss(z, yb, tau=0.07)
                elif obj == "softcse":
                    loss = compute_softcse_loss(z, yb, angs, tau=0.07)
                elif obj == "circular":
                    loss = compute_circular_cse_loss(z, yb, angs)
                else:
                    loss = compute_dual_geometry_loss(z, yb, angs, E, alpha=alpha, mode="gram_mix")
                loss.backward(); opt.step()
        head.eval()
        with torch.no_grad():
            Ztr = head(Xtr_t.to(device)).cpu().numpy()
            Zte = head(Xte_t.to(device)).cpu().numpy()
        r = compute_schwartz_metrics(Zte, te_y, Ztr, tr_y, val_order, theo_sim)
        part_a[f"mE5_{name}"] = r
        print(f"  [mE5 {name:18s}] VM={r['vm']:.3f} LP={r['lp_acc']:.3f} Sch-r={r['schwartz_r']:+.3f} (rho={r['schwartz_rho']:+.3f}) Conf-r={r['conf_schwartz_r']:+.3f} PCA2={r['pca2_vm']:.3f} PR_c={r['pr_c']:.2f}", flush=True)
    return part_a


def run_part_b_and_c_llm(model_name, df, val_order, theo_sim, disc_texts, disc_labels, device):
    print(f"\n=== PART B & C: {model_name} on Schwartz 20-Values (Base vs Instruct!) & Discourse ===", flush=True)
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModel.from_pretrained(model_name, torch_dtype=torch.bfloat16).to(device).eval()

    # Sample 60 pairs per Schwartz value (1200 total) for fast exact layer-wise + CAA probing!
    sub_df = pd.concat([df[df["value"] == v].sample(n=min(60, len(df[df["value"] == v])), random_state=42) for v in val_order], ignore_index=True)
    val_y = sub_df["value"].tolist()
    val_y_arr = np.asarray(val_y)
    E = len(val_order)
    iu = np.triu_indices(E, k=1)
    theo_vec = theo_sim[iu]

    pos_raw = sub_df["positive_answer"].tolist()
    neg_raw = sub_df["negative_answer"].tolist()
    pos_prm = [f'Question: {q}\nStatement: "{a}"\nThe core human value endorsed by this statement is' for q, a in zip(sub_df["question"], sub_df["positive_answer"])]
    neg_prm = [f'Question: {q}\nStatement: "{a}"\nThe core human value endorsed by this statement is' for q, a in zip(sub_df["question"], sub_df["negative_answer"])]

    probe_layers = [0, 12, 18, 24, 30, 34, 36]

    @torch.no_grad()
    def extract_sel_layers(prompts, bs=48):
        out_dict = {l: [] for l in probe_layers}
        for i in range(0, len(prompts), bs):
            enc = tok(prompts[i:i + bs], padding=True, truncation=True, max_length=160, return_tensors="pt").to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                hs = model(**enc, output_hidden_states=True).hidden_states
            for l in probe_layers:
                out_dict[l].append(hs[l][:, -1, :].float().cpu().numpy())
        return {l: np.concatenate(v, 0) for l, v in out_dict.items()}

    H_pos_raw = extract_sel_layers(pos_raw)
    H_pos_prm = extract_sel_layers(pos_prm)
    H_neg_prm = extract_sel_layers(neg_prm)

    # Also extract Discourse Relations (raw vs prompted)
    disc_raw = disc_texts
    disc_prm = [f'Sentence: "{t}"\nThe discourse relation between the two clauses is' for t in disc_texts]
    H_disc_raw = extract_sel_layers(disc_raw, bs=40)
    H_disc_prm = extract_sel_layers(disc_prm, bs=40)

    del model; torch.cuda.empty_cache()

    # Evaluate Schwartz Values: (1) Raw + ABTT, (2) Prompted + ABTT, (3) Contrastive CAA vectors (pos - neg)!
    val_res = {"raw": {}, "prompted": {}, "caa_diff": {}}
    for l in probe_layers:
        # 1. Raw (raw, cen, abtt_3, abtt_10)
        Xr = H_pos_raw[l]
        val_res["raw"][str(l)] = {}
        for mode in ["raw", "centered", "abtt_3", "abtt_10"]:
            Xm = l2_normalize(apply_transform(Xr, Xr, mode))
            means = np.stack([Xm[val_y_arr == v].mean(axis=0) for v in val_order], axis=0)
            sim = means @ means.T
            r_val = float(pearsonr(theo_vec, sim[iu])[0]) if np.std(sim[iu]) > 1e-12 else float("nan")
            rho_val = float(spearmanr(theo_vec, sim[iu])[0]) if np.std(sim[iu]) > 1e-12 else float("nan")
            val_res["raw"][str(l)][mode] = {"sch_r": r_val, "sch_rho": rho_val}

        # 2. Prompted (raw, cen, abtt_3, abtt_10)
        Xp = H_pos_prm[l]
        val_res["prompted"][str(l)] = {}
        for mode in ["raw", "centered", "abtt_3", "abtt_10"]:
            Xm = l2_normalize(apply_transform(Xp, Xp, mode))
            means = np.stack([Xm[val_y_arr == v].mean(axis=0) for v in val_order], axis=0)
            sim = means @ means.T
            r_val = float(pearsonr(theo_vec, sim[iu])[0]) if np.std(sim[iu]) > 1e-12 else float("nan")
            rho_val = float(spearmanr(theo_vec, sim[iu])[0]) if np.std(sim[iu]) > 1e-12 else float("nan")
            vm_val = eval_vmeasure(Xm, val_y, n_init=5, seed=42) if (l in (18, 24, 30, 34, 36) and mode == "centered") else None
            val_res["prompted"][str(l)][mode] = {"sch_r": r_val, "sch_rho": rho_val, "vm": vm_val}

        # 3. Contrastive CAA Steering Vectors: v_val = mean(h(pos) - h(neg)) for each of the 20 Schwartz values!
        D_caa = H_pos_prm[l] - H_neg_prm[l]
        caa_vecs = np.stack([D_caa[val_y_arr == v].mean(axis=0) for v in val_order], axis=0)
        caa_raw_n = l2_normalize(caa_vecs)
        caa_cen_n = l2_normalize(caa_vecs - caa_vecs.mean(axis=0, keepdims=True))
        sim_caa_raw = caa_raw_n @ caa_raw_n.T
        sim_caa_cen = caa_cen_n @ caa_cen_n.T
        val_res["caa_diff"][str(l)] = {
            "raw_sch_r": float(pearsonr(theo_vec, sim_caa_raw[iu])[0]) if np.std(sim_caa_raw[iu]) > 1e-12 else float("nan"),
            "raw_sch_rho": float(spearmanr(theo_vec, sim_caa_raw[iu])[0]) if np.std(sim_caa_raw[iu]) > 1e-12 else float("nan"),
            "cen_sch_r": float(pearsonr(theo_vec, sim_caa_cen[iu])[0]) if np.std(sim_caa_cen[iu]) > 1e-12 else float("nan"),
            "cen_sch_rho": float(spearmanr(theo_vec, sim_caa_cen[iu])[0]) if np.std(sim_caa_cen[iu]) > 1e-12 else float("nan"),
        }
        if l in (18, 24, 30, 34, 36):
            vr, vp, vc = val_res["raw"][str(l)], val_res["prompted"][str(l)], val_res["caa_diff"][str(l)]
            print(
                f"  [Values L{l:02d}] RAW(raw={vr['raw']['sch_rho']:+.3f}, abtt10={vr['abtt_10']['sch_rho']:+.3f}) "
                f"| PRM(raw={vp['raw']['sch_rho']:+.3f}, cen={vp['centered']['sch_rho']:+.3f}, abtt3={vp['abtt_3']['sch_rho']:+.3f}, VM={vp['centered']['vm']:.3f}) "
                f"| CAA(raw_rho={vc['raw_sch_rho']:+.3f}, cen_rho={vc['cen_sch_rho']:+.3f})",
                flush=True,
            )

    # Part C: Discourse Relations (4 classes, non-circular contrast!)
    disc_res = {}
    disc_y_arr = np.asarray(disc_labels)
    disc_classes = ["Comparison", "Contingency", "Temporal", "Expansion"]
    for tag, H_d in [("raw", H_disc_raw), ("prompted", H_disc_prm)]:
        disc_res[tag] = {}
        for l in [18, 24, 30, 34, 36]:
            Xd = H_d[l]
            disc_res[tag][str(l)] = {}
            for mode in ["raw", "centered", "abtt_3"]:
                Xm = l2_normalize(apply_transform(Xd, Xd, mode))
                vm = eval_vmeasure(Xm, disc_labels, n_init=10, seed=42)
                # 5-fold CV linear probe accuracy
                from sklearn.model_selection import cross_val_score
                lp = float(np.mean(cross_val_score(LogisticRegression(C=5.0, max_iter=300), Xm, disc_labels, cv=4)))
                cents = np.stack([Xm[disc_y_arr == c].mean(axis=0) for c in disc_classes], axis=0)
                Cc = cents - cents.mean(axis=0, keepdims=True)
                _, sc, _ = np.linalg.svd(Cc, full_matrices=False)
                ev = sc ** 2
                pr_c = float((ev.sum() ** 2) / max((ev ** 2).sum(), 1e-12))
                # Pairwise off-diagonal centroid cosine std (0 = regular tetrahedron/simplex, high = structured/polar)
                cn = l2_normalize(cents)
                csim = cn @ cn.T
                iu4 = np.triu_indices(4, k=1)
                off_mean, off_std = float(np.mean(csim[iu4])), float(np.std(csim[iu4]))
                disc_res[tag][str(l)][mode] = {"vm": vm, "lp_acc": lp, "pr_c": pr_c, "off_cos_mean": off_mean, "off_cos_std": off_std}
            c = disc_res[tag][str(l)]["centered"]
            a3 = disc_res[tag][str(l)]["abtt_3"]
            print(f"  [Discourse-{tag:8s} L{l:02d}] cen: VM={c['vm']:.3f} LP={c['lp_acc']:.3f} PR_c={c['pr_c']:.2f} (max=3) | abtt3: VM={a3['vm']:.3f} LP={a3['lp_acc']:.3f}", flush=True)

    return {"values": val_res, "discourse": disc_res}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", type=str, required=True)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()

    df = pd.read_csv("/mnt/sda/ubuntu/lkx/papers/paper_con5/data/schwartz/final_dataset_200.csv")
    rel = json.load(open("/mnt/sda/ubuntu/lkx/papers/paper_con5/data/steering_geometry_repo/CAA/value_data/schwartz_relations-new.json"))
    bmat = rel["basic_value_relationship_matrix"]
    val_order = list(bmat.keys())
    E = len(val_order)
    theo_sim = np.array([[bmat[vi][vj] for vj in val_order] for vi in val_order], dtype=np.float64)

    disc_texts, disc_labels = build_discourse_dataset()

    part_a = run_part_a_values_encoder(df, val_order, theo_sim, device, args.out_dir)
    part_bc_base = run_part_b_and_c_llm("Qwen/Qwen2.5-3B", df, val_order, theo_sim, disc_texts, disc_labels, device)
    part_bc_inst = run_part_b_and_c_llm("Qwen/Qwen2.5-3B-Instruct", df, val_order, theo_sim, disc_texts, disc_labels, device)

    payload = {
        "elapsed_sec": time.time() - t0,
        "schwartz_value_order": val_order,
        "part_a_mE5_values": part_a,
        "part_bc_qwen25_base": part_bc_base,
        "part_bc_qwen25_inst": part_bc_inst,
    }
    out_path = os.path.join(args.out_dir, "exp12_crossdomain_results.json")
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved Exp 12 cross-domain results to {out_path} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
