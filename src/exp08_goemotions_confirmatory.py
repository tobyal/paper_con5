"""
Exp 08: Independent Confirmatory Experiment on GoEmotions-9 (Reddit) with mxbai-embed-large-v1.
Tests ALL core discoveries on a completely independent dataset & third backbone:
  1. Static vs Functional/Confusion geometry dissociation (SINCERE)
  2. Dual-Geometry (DualGram alpha=0.25) breaking the VM vs CD-r vs PCA2-VM trade-off
  3. Geometry vs Semantics separation (CircularCSE True ECM vs Random-Permuted Ring)
  4. Mixed-Emotion Antipodal Cancellation (opposite vs adjacent multi-label Reddit texts)
  5. Cross-dataset zero-shot transfer (GoEmotions-trained -> Emolit-12 literary test set)
"""
import argparse
import json
import os
import random
import time
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer

from metrics import (
    ECM12_ANGLES,
    ECM12_POLARITY,
    compute_geometry_metrics,
    eval_vmeasure,
    l2_normalize,
)
from models import (
    compute_sincere_loss,
    compute_softcse_loss,
    compute_circular_cse_loss,
    compute_dual_geometry_loss,
)
from train_exp import EmotionHeadModel, TextDataset, eval_pca_curve, set_seed
from exp07_mixed_emotions import load_multilabel_goemotions, analyze_mixed_embeddings

GO9_LABELS = ["love", "joy", "excitement", "surprise", "anger", "fear", "disgust", "sadness", "relief"]


def load_go9_splits(data_dir: str, max_train_per_cls: int = 400, seed: int = 42):
    with open(os.path.join(data_dir, "emotions.txt")) as f:
        emotions = [l.strip() for l in f if l.strip()]
    if len(emotions) == 27:
        emotions.append("neutral")

    def read_single(fname):
        by_lbl = {l: [] for l in GO9_LABELS}
        with open(os.path.join(data_dir, fname)) as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 2:
                    continue
                ids = [int(x) for x in parts[1].split(",") if x.strip() != ""]
                if len(ids) == 1 and ids[0] < len(emotions):
                    lbl = emotions[ids[0]]
                    if lbl in by_lbl:
                        by_lbl[lbl].append(parts[0].strip())
        return by_lbl

    tr_map = read_single("train.tsv")
    dev_map = read_single("dev.tsv")
    # Merge train + dev to boost rarer classes (like relief/disgust/fear), keep test.tsv strictly held-out!
    for l in GO9_LABELS:
        tr_map[l].extend(dev_map[l])
    te_map = read_single("test.tsv")

    rng = random.Random(seed)
    # Balance train to min(max_train_per_cls, min_available) or upsample minority slightly? Better: cap at 250/class (or exact available if <250) so all 9 classes are well-balanced!
    min_tr = min(len(tr_map[l]) for l in GO9_LABELS)
    cap_tr = min(max_train_per_cls, max(min_tr, 250))
    tr_texts, tr_y = [], []
    for l in GO9_LABELS:
        pool = list(tr_map[l])
        rng.shuffle(pool)
        if len(pool) >= cap_tr:
            chosen = pool[:cap_tr]
        else:
            # Mild balanced repeat for rare class (relief has ~100-150 in GoEmotions train+dev)
            chosen = (pool * (cap_tr // len(pool) + 1))[:cap_tr]
        tr_texts.extend(chosen)
        tr_y.extend([l] * len(chosen))

    # Held-out test.tsv (natural distribution, cap at 100/class for balanced clustering)
    te_texts, te_y = [], []
    for l in GO9_LABELS:
        pool = list(te_map[l])
        rng.shuffle(pool)
        chosen = pool[:100]
        te_texts.extend(chosen)
        te_y.extend([l] * len(chosen))

    # Shuffle train
    idx = list(range(len(tr_texts)))
    rng.shuffle(idx)
    tr_texts = [tr_texts[i] for i in idx]
    tr_y = [tr_y[i] for i in idx]
    print(f"GoEmotions-9 splits: train={len(tr_texts)} (per class ~{cap_tr}), test={len(te_texts)} ({ {l: len(te_map[l]) for l in GO9_LABELS} })", flush=True)
    return tr_texts, tr_y, te_texts, te_y


def run_one(args, tr_texts, tr_y, te_texts, te_y, emolit_te_texts, emolit_te_y, mix_texts, mix_pairs):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()

    eval_angle_map = {l: ECM12_ANGLES[l] for l in GO9_LABELS}
    if args.angle_scheme == "ecm":
        train_angle_map = dict(eval_angle_map)
    elif args.angle_scheme == "random_perm":
        rng = random.Random(777)
        angs = list(eval_angle_map.values())
        rng.shuffle(angs)
        train_angle_map = dict(zip(GO9_LABELS, angs))
    else:
        raise ValueError(args.angle_scheme)

    label2id = {l: i for i, l in enumerate(GO9_LABELS)}
    train_angles_t = torch.tensor([train_angle_map[l] for l in GO9_LABELS], dtype=torch.float32, device=device)

    tok = AutoTokenizer.from_pretrained(args.model_name)
    backbone = AutoModel.from_pretrained(args.model_name, torch_dtype=torch.bfloat16).to(device)
    cfg = backbone.config
    head_type = "none" if args.objective == "pretrained" else args.head_type
    model = EmotionHeadModel(
        backbone=backbone,
        hidden_size=cfg.hidden_size,
        num_heads=cfg.num_attention_heads,
        pool_type="cls",
        head_type=head_type,
        num_classes=len(GO9_LABELS),
        use_ce_head=False,
        dropout=0.1 if args.objective == "softcse" else 0.0,
    ).to(device=device, dtype=torch.bfloat16)

    if model.head is not None and head_type == "ngpt":
        model.head.normalize_weights()

    losses = []
    if args.objective != "pretrained":
        tr_ds = TextDataset(tr_texts, [label2id[l] for l in tr_y])
        def collate(batch):
            txts, ys = zip(*batch)
            enc = tok(list(txts), padding=True, truncation=True, max_length=128, return_tensors="pt")
            return enc["input_ids"], enc["attention_mask"], torch.tensor(ys, dtype=torch.long)
        loader = DataLoader(tr_ds, batch_size=128, shuffle=True, collate_fn=collate)
        opt = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.01)

        for ep in range(1, args.epochs + 1):
            model.train()
            ep_l, n = 0.0, 0
            for ids, mask, yb in loader:
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    emb = model(ids.to(device), mask.to(device))
                    yb = yb.to(device)
                    if args.objective == "sincere":
                        loss = compute_sincere_loss(emb, yb, tau=0.05)
                    elif args.objective == "softcse":
                        loss = compute_softcse_loss(emb, yb, train_angles_t, tau=0.05)
                    elif args.objective == "circular":
                        loss = compute_circular_cse_loss(emb, yb, train_angles_t, margin=0.0)
                    elif args.objective == "dual_gram":
                        loss = compute_dual_geometry_loss(emb, yb, train_angles_t, len(GO9_LABELS), alpha=args.alpha, mode="gram_mix")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                if model.head is not None and head_type == "ngpt":
                    model.head.normalize_weights()
                ep_l += float(loss.item()); n += 1
            losses.append(ep_l / max(n, 1))

    model.eval()
    @torch.no_grad()
    def encode(texts):
        out = []
        for i in range(0, len(texts), 128):
            enc = tok(texts[i:i + 128], padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                e = model(enc["input_ids"], enc["attention_mask"])
            out.append(e.float().cpu().numpy())
        return np.concatenate(out, axis=0)

    X_tr = encode(tr_texts)
    X_te = encode(te_texts)
    X_emo = encode(emolit_te_texts)
    X_mix = encode(mix_texts)

    m_go, _, present = compute_geometry_metrics(X_te, te_y, X_tr, tr_y, angle_map=eval_angle_map, polarity_map=ECM12_POLARITY, seed=args.seed)
    pca_go = eval_pca_curve(X_te, te_y, dims=(2, 4, 8, 16, 32), seed=args.seed)

    # Zero-shot back-transfer to Emolit-12 (including 3 UNSEEN emotions: boredom, calmness, trust!)
    m_emo12, _, _ = compute_geometry_metrics(X_emo, emolit_te_y, None, None, angle_map=ECM12_ANGLES, polarity_map=ECM12_POLARITY, seed=args.seed)
    seen_mask = [y in set(GO9_LABELS) for y in emolit_te_y]
    unseen_mask = [y not in set(GO9_LABELS) for y in emolit_te_y]
    m_emo_seen, _, _ = compute_geometry_metrics(
        X_emo[seen_mask], [y for y, f in zip(emolit_te_y, seen_mask) if f],
        X_tr, tr_y, angle_map=eval_angle_map, polarity_map=ECM12_POLARITY, seed=args.seed
    )
    emo_unseen_vm = eval_vmeasure(X_emo[unseen_mask], [y for y, f in zip(emolit_te_y, unseen_mask) if f], n_init=10, seed=args.seed)

    # Mixed-emotion test on GoEmotions dual-label samples (strictly using test+dev+train multi-label, none in single-label train!)
    mix_res = analyze_mixed_embeddings(X_mix, mix_pairs, X_tr, tr_y, present)

    payload = {
        "args": vars(args),
        "losses": losses,
        "go9_metrics": m_go,
        "go9_pca_curve": pca_go,
        "emolit12_transfer": {
            "all12_vm": m_emo12["v_measure"],
            "all12_cd_r": m_emo12["cd_r_off"],
            "all12_ang_r": m_emo12["angle_r_off"],
            "seen9_vm": m_emo_seen["v_measure"],
            "seen9_lp_acc": m_emo_seen["lp_acc"],
            "seen9_nc_acc": m_emo_seen["nc_acc"],
            "unseen3_vm": emo_unseen_vm,
        },
        "mixed_emotions": mix_res,
    }
    with open(os.path.join(args.out_dir, "results.json"), "w") as f:
        json.dump(payload, f, indent=2)

    opp = mix_res.get("opposite_150_180", {})
    print(
        f"[CONF-DONE] {os.path.basename(args.out_dir):26s} | Go9: VM={m_go['v_measure']:.3f} CD-r={m_go['cd_r_off']:+.3f} "
        f"Ang-r={m_go['angle_r_off']:+.3f} WinPol={m_go['within_pol_angle_r']:+.3f} LP={m_go['lp_acc']:.3f} "
        f"Conf-CD={m_go['conf_cd_r']:+.3f} PCA2={pca_go['2']:.3f} PR_c={m_go['pr_centroids']:.2f} | "
        f"Emolit12-Xfer: VM={m_emo12['v_measure']:.3f} CD={m_emo12['cd_r_off']:+.3f} LP9={m_emo_seen['lp_acc']:.3f} | "
        f"MixOpp: Top2={opp.get('both_in_top2',0):.3f} Spur={opp.get('spurious_top1_rate',0):.3f} | {time.time()-t0:.1f}s",
        flush=True,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_name", type=str, default="mixedbread-ai/mxbai-embed-large-v1")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out_root", type=str, required=True)
    base_args = p.parse_args()

    go_dir = "/mnt/sda/ubuntu/lkx/papers/paper_con5/data/goemotions"
    tr_texts, tr_y, te_texts, te_y = load_go9_splits(go_dir, max_train_per_cls=300, seed=base_args.seed)
    emolit_te = pd.read_csv("/mnt/sda/ubuntu/lkx/papers/paper_con5/seed_paper/EmpiricalCircumplexModel/dataset/emolit_12labels_test.csv")
    mix_samples = load_multilabel_goemotions(go_dir, set(GO9_LABELS))
    mix_texts = [s[0] for s in mix_samples]
    mix_pairs = [(s[1], s[2]) for s in mix_samples]

    configs = [
        ("mxbai_go9_pretrained", "pretrained", "none", 0.0, "ecm"),
        ("mxbai_go9_sincere_gpt", "sincere", "gpt", 0.0, "ecm"),
        ("mxbai_go9_softcse_gpt", "softcse", "gpt", 0.0, "ecm"),
        ("mxbai_go9_circular_gpt", "circular", "gpt", 1.0, "ecm"),
        ("mxbai_go9_dualgram025_gpt", "dual_gram", "gpt", 0.25, "ecm"),
        ("mxbai_go9_dualgram040_gpt", "dual_gram", "gpt", 0.40, "ecm"),
        ("mxbai_go9_circular_perm_gpt", "circular", "gpt", 1.0, "random_perm"),
    ]
    for name, obj, head, alpha, scheme in configs:
        a = argparse.Namespace(
            model_name=base_args.model_name,
            objective=obj,
            head_type=head,
            alpha=alpha,
            angle_scheme=scheme,
            epochs=base_args.epochs,
            seed=base_args.seed,
            out_dir=os.path.join(base_args.out_root, name),
        )
        run_one(a, tr_texts, tr_y, te_texts, te_y, emolit_te["text"].tolist(), emolit_te["sentiment"].tolist(), mix_texts, mix_pairs)


if __name__ == "__main__":
    main()
