"""
Exp 07: Mixed-Emotion Compositionality & Antipodal Cancellation Test
on Real Multi-Label GoEmotions Texts across Representation Geometries
(Pretrained, SINCERE, SoftCSE, CircularCSE, CE, Dual-Geometry).
"""
import argparse
import json
import os
import numpy as np
import torch
from collections import Counter

from metrics import ECM12_ANGLES, angle_diff_deg, l2_normalize


def load_multilabel_goemotions(data_dir: str, valid_labels: set):
    emo_path = os.path.join(data_dir, "emotions.txt")
    with open(emo_path) as f:
        emotions = [line.strip() for line in f if line.strip()]
    if len(emotions) == 27:
        emotions.append("neutral")

    samples = []
    for split in ("train.tsv", "dev.tsv", "test.tsv"):
        path = os.path.join(data_dir, split)
        with open(path) as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 2:
                    continue
                txt = parts[0].strip()
                ids = [int(x) for x in parts[1].split(",") if x.strip() != ""]
                lbls = [emotions[i] for i in ids if i < len(emotions)]
                # Keep exact 2-label mixed emotion instances where BOTH emotions are in ECM-12!
                if len(lbls) == 2 and lbls[0] in valid_labels and lbls[1] in valid_labels and lbls[0] != lbls[1]:
                    samples.append((txt, lbls[0], lbls[1]))
    return samples


def analyze_mixed_embeddings(
    X_mixed: np.ndarray,
    pairs: list,
    X_ref: np.ndarray,
    y_ref: list,
    present: list,
):
    X_m = l2_normalize(X_mixed)
    X_r = l2_normalize(X_ref)
    y_r = np.asarray(y_ref)
    centroids = l2_normalize(np.stack([X_r[y_r == l].mean(axis=0) for l in present], axis=0))
    l2i = {l: i for i, l in enumerate(present)}

    sims = X_m @ centroids.T  # [N, 12]
    buckets = {"adjacent_30_60": [], "orthogonal_90_120": [], "opposite_150_180": []}

    for idx, (e1, e2) in enumerate(pairs):
        d_ang = angle_diff_deg(ECM12_ANGLES[e1], ECM12_ANGLES[e2])
        if d_ang <= 60.0:
            bname = "adjacent_30_60"
        elif d_ang <= 120.0:
            bname = "orthogonal_90_120"
        else:
            bname = "opposite_150_180"

        i1, i2 = l2i[e1], l2i[e2]
        s1, s2 = float(sims[idx, i1]), float(sims[idx, i2])
        order = np.argsort(sims[idx])[::-1]
        top1 = int(order[0])
        top2 = {int(order[0]), int(order[1])}
        top3 = {int(order[0]), int(order[1]), int(order[2])}

        # Linear superposition target: Norm(c1 + c2)
        c_sum = centroids[i1] + centroids[i2]
        c_sum_norm = np.linalg.norm(c_sum)
        sup_cos = float(X_m[idx] @ (c_sum / c_sum_norm)) if c_sum_norm > 1e-6 else float("nan")

        # Spurious third-emotion leakage: top1 is NEITHER e1 NOR e2!
        spurious_top1 = float(top1 not in (i1, i2))
        both_in_top2 = float({i1, i2} == top2)
        both_in_top3 = float({i1, i2}.issubset(top3))
        either_in_top1 = float(top1 in (i1, i2))
        both_positive = float(s1 > 0.0 and s2 > 0.0)
        min_pair_cos = min(s1, s2)
        max_other_cos = float(np.max([sims[idx, k] for k in range(len(present)) if k not in (i1, i2)]))
        # Margin of weaker true emotion over best spurious third emotion
        dual_margin = min_pair_cos - max_other_cos

        buckets[bname].append({
            "d_ang": d_ang,
            "s1": s1,
            "s2": s2,
            "min_pair_cos": min_pair_cos,
            "dual_margin": dual_margin,
            "spurious_top1": spurious_top1,
            "both_in_top2": both_in_top2,
            "both_in_top3": both_in_top3,
            "either_in_top1": either_in_top1,
            "both_positive": both_positive,
            "sup_cos": sup_cos,
            "top1_lbl": present[top1],
        })

    summary = {}
    for bname, rows in buckets.items():
        if not rows:
            summary[bname] = {"n": 0}
            continue
        summary[bname] = {
            "n": len(rows),
            "both_in_top2": float(np.mean([r["both_in_top2"] for r in rows])),
            "both_in_top3": float(np.mean([r["both_in_top3"] for r in rows])),
            "spurious_top1_rate": float(np.mean([r["spurious_top1"] for r in rows])),
            "min_pair_cos": float(np.mean([r["min_pair_cos"] for r in rows])),
            "dual_margin": float(np.mean([r["dual_margin"] for r in rows])),
            "both_positive_rate": float(np.mean([r["both_positive"] for r in rows])),
            "sup_cos": float(np.nanmean([r["sup_cos"] for r in rows])),
            "top_spurious_emotions": Counter([r["top1_lbl"] for r in rows if r["spurious_top1"] > 0]).most_common(5),
        }
    return summary


if __name__ == "__main__":
    samples = load_multilabel_goemotions("/mnt/sda/ubuntu/lkx/papers/paper_con5/data/goemotions", set(ECM12_ANGLES.keys()))
    print(f"Found {len(samples)} dual-emotion GoEmotions samples within ECM-12!")
    by_bucket = Counter()
    pair_cnt = Counter()
    for _, e1, e2 in samples:
        d = angle_diff_deg(ECM12_ANGLES[e1], ECM12_ANGLES[e2])
        b = "adj" if d <= 60 else ("orth" if d <= 120 else "opp")
        by_bucket[b] += 1
        pair_cnt[tuple(sorted((e1, e2)))] += 1
    print("Buckets:", dict(by_bucket))
    print("Top opposite pairs:", [(p, c) for p, c in pair_cnt.most_common() if angle_diff_deg(ECM12_ANGLES[p[0]], ECM12_ANGLES[p[1]]) >= 150][:10])
