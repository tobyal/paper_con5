"""
Clean, modular, reproducible training & geometric evaluation runner for Emotion Representation Geometry research.
Supports:
- Full Seed Paper reproduction (mE5, mxbai, Qwen3-Embedding-4B, Qwen3-4B, Qwen2.5-3B; GPT vs nGPT; SINCERE, SoftCSE, CircularCSE)
- Standard supervised Cross-Entropy baseline (CE)
- Dual-Geometry objectives (dual_gram, dual_split)
- Permuted / controlled angle schemes (ecm, valence_shuffled, random_perm_1/2/3, adversarial)
- Label-count scaling (2, 3, 4, 6, 12) & data-efficiency subsampling
- PCA dimensionality reduction robustness curve (d = 2, 4, 8, 16, 32, 64, full)
- Fast exact hidden-state caching for frozen LLM backbones
- Zero-shot / OOD transfer evaluation on GoEmotions (27 emotions + neutral)
"""
import argparse
import json
import math
import os
import random
import time
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModel, AutoTokenizer
from sklearn.decomposition import PCA

from metrics import (
    ECM12_ANGLES,
    ECM12_POLARITY,
    compute_geometry_metrics,
    eval_vmeasure,
    l2_normalize,
)
from exp07_mixed_emotions import load_multilabel_goemotions, analyze_mixed_embeddings
from models import (
    TransformerHeadBlock,
    pool_hidden,
    compute_sincere_loss,
    compute_softcse_loss,
    compute_circular_cse_loss,
    compute_dual_geometry_loss,
)

# Exact Figure 10 label subsets from Seed Paper (ACL 2026)
LABEL_SUBSETS = {
    2: {"love": 0.0, "disgust": 180.0},
    3: {"surprise": 90.0, "sadness": 210.0, "trust": 330.0},
    4: {"love": 0.0, "surprise": 90.0, "disgust": 180.0, "calmness": 270.0},
    6: {"love": 0.0, "excitement": 60.0, "anger": 120.0, "disgust": 180.0, "boredom": 240.0, "relief": 300.0},
    12: dict(ECM12_ANGLES),
}


def build_angle_map(subset_k: int, scheme: str) -> Dict[str, float]:
    base = dict(LABEL_SUBSETS[subset_k])
    if scheme == "ecm" or subset_k != 12:
        return base
    labels = list(base.keys())
    angles = [base[l] for l in labels]
    if scheme == "valence_shuffled":
        # Preserve Positive half-plane angles {0,30,60,300,330}, Neutral {90,270}, Negative {120,150,180,210,240}
        # Scramble arousal ordering maximally within Pos and Neg!
        return {
            "excitement": 300.0, "relief": 60.0, "love": 330.0, "trust": 30.0, "joy": 0.0,
            "surprise": 270.0, "calmness": 90.0,
            "anger": 240.0, "boredom": 120.0, "fear": 210.0, "sadness": 150.0, "disgust": 180.0,
        }
    elif scheme.startswith("random_perm_"):
        perm_seed = int(scheme.split("_")[-1]) + 100
        rng = random.Random(perm_seed)
        shuffled = list(angles)
        rng.shuffle(shuffled)
        return dict(zip(labels, shuffled))
    elif scheme == "adversarial":
        adv_order = [
            "love", "anger", "joy", "disgust", "excitement", "sadness",
            "trust", "fear", "relief", "boredom", "surprise", "calmness",
        ]
        return {lbl: float(i * 30.0) for i, lbl in enumerate(adv_order)}
    else:
        raise ValueError(f"Unknown angle_scheme: {scheme}")


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class TextDataset(Dataset):
    def __init__(self, texts: List[str], labels: List[int]):
        self.texts = texts
        self.labels = labels

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        return self.texts[idx], self.labels[idx]


class CachedHiddenDataset(Dataset):
    def __init__(self, hidden: torch.Tensor, mask: torch.Tensor, labels: torch.Tensor):
        self.hidden = hidden
        self.mask = mask
        self.labels = labels

    def __len__(self):
        return self.labels.size(0)

    def __getitem__(self, idx):
        return self.hidden[idx], self.mask[idx], self.labels[idx]


class EmotionHeadModel(nn.Module):
    def __init__(
        self,
        backbone: Optional[nn.Module],
        hidden_size: int,
        num_heads: int,
        pool_type: str,
        head_type: str,
        num_classes: int,
        use_ce_head: bool = False,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.backbone = backbone
        self.pool_type = pool_type
        self.head_type = head_type
        self.dropout = nn.Dropout(dropout)
        if head_type in ("gpt", "ngpt"):
            self.head = TransformerHeadBlock(
                n_embd=hidden_size,
                n_head=num_heads,
                use_ngpt=(head_type == "ngpt"),
                bias=False,
            )
        else:
            self.head = None
        self.ce_linear = nn.Linear(hidden_size, num_classes) if use_ce_head else None

    def forward_from_hidden(self, seq_h: torch.Tensor, attention_mask: torch.Tensor, return_intermediates: bool = False):
        seq_h = self.dropout(seq_h)
        if self.head is not None:
            if return_intermediates:
                out_h, inter = self.head(seq_h, attention_mask, return_intermediates=True)
                pooled = pool_hidden(out_h, attention_mask, self.pool_type)
                pooled_inter = {k: pool_hidden(v, attention_mask, self.pool_type) for k, v in inter.items()}
                return pooled, pooled_inter
            out_h = self.head(seq_h, attention_mask)
            pooled = pool_hidden(out_h, attention_mask, self.pool_type)
        else:
            pooled = pool_hidden(seq_h, attention_mask, self.pool_type)
        return pooled

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, return_intermediates: bool = False):
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        seq_h = outputs.last_hidden_state
        return self.forward_from_hidden(seq_h, attention_mask, return_intermediates=return_intermediates)


@torch.no_grad()
def extract_backbone_hiddens(backbone, tokenizer, texts: List[str], max_len: int, batch_size: int, device: torch.device):
    backbone.eval()
    all_h = []
    all_m = []
    enc_all = tokenizer(texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
    input_ids = enc_all["input_ids"]
    attn_mask = enc_all["attention_mask"]
    N = input_ids.size(0)
    for i in range(0, N, batch_size):
        ids_b = input_ids[i:i + batch_size].to(device)
        m_b = attn_mask[i:i + batch_size].to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = backbone(input_ids=ids_b, attention_mask=m_b)
            h_b = out.last_hidden_state.to(dtype=torch.bfloat16).cpu()
        all_h.append(h_b)
        all_m.append(m_b.cpu())
    return torch.cat(all_h, dim=0), torch.cat(all_m, dim=0)


def eval_pca_curve(X_test: np.ndarray, y_test: List[str], dims=(2, 4, 8, 16, 32, 64), seed: int = 42):
    X_norm = l2_normalize(np.asarray(X_test, dtype=np.float64))
    res = {}
    max_d = min(X_norm.shape[0] - 1, X_norm.shape[1])
    for d in dims:
        if d > max_d:
            continue
        Xp = PCA(n_components=d, random_state=seed).fit_transform(X_norm)
        res[str(d)] = eval_vmeasure(Xp, y_test, n_init=10, seed=seed)
    res["full"] = eval_vmeasure(X_norm, y_test, n_init=10, seed=seed)
    return res


def load_goemotions_eval(data_dir: str, max_per_label: int = 100, seed: int = 42):
    emo_path = os.path.join(data_dir, "emotions.txt")
    test_path = os.path.join(data_dir, "test.tsv")
    with open(emo_path) as f:
        emotions = [line.strip() for line in f if line.strip()]
    if len(emotions) == 27:
        emotions.append("neutral")
    rows = []
    with open(test_path) as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                continue
            text = parts[0]
            lbls = [int(x) for x in parts[1].split(",") if x.strip() != ""]
            rows.append((text, [emotions[i] for i in lbls if i < len(emotions)]))
    single = [(t, ls[0]) for t, ls in rows if len(ls) == 1]
    multi = [(t, ls) for t, ls in rows if len(ls) >= 2]
    rng = random.Random(seed)
    by_lbl: Dict[str, List[str]] = {}
    for t, l in single:
        by_lbl.setdefault(l, []).append(t)
    texts_s, labels_s = [], []
    for l in sorted(by_lbl.keys()):
        pool = by_lbl[l]
        if len(pool) < 10:
            continue
        rng.shuffle(pool)
        chosen = pool[:max_per_label]
        texts_s.extend(chosen)
        labels_s.extend([l] * len(chosen))
    return texts_s, labels_s, multi


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_name", type=str, default="intfloat/multilingual-e5-large")
    p.add_argument("--pool_type", type=str, default="cls", choices=["cls", "last", "mean"])
    p.add_argument("--freeze_backbone", action="store_true")
    p.add_argument("--head_type", type=str, default="ngpt", choices=["gpt", "ngpt", "none"])
    p.add_argument("--objective", type=str, default="circular",
                   choices=["pretrained", "sincere", "softcse", "circular", "ce", "dual_gram", "dual_split", "bivariate_circ"])
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--tau", type=float, default=0.05)
    p.add_argument("--margin", type=float, default=0.0)
    p.add_argument("--angle_scheme", type=str, default="ecm")
    p.add_argument("--label_subset", type=int, default=12, choices=[2, 3, 4, 6, 12])
    p.add_argument("--samples_per_class", type=int, default=500)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--max_len", type=int, default=128)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cache_dir", type=str, default="")
    p.add_argument("--out_dir", type=str, required=True)
    p.add_argument("--eval_goemotions", action="store_true")
    p.add_argument("--save_intermediates", action="store_true")
    args = p.parse_args()

    set_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_root = "/mnt/sda/ubuntu/lkx/papers/paper_con5/seed_paper/EmpiricalCircumplexModel/dataset"
    full_tr_df = pd.read_csv(f"{data_root}/emolit_12labels_train.csv")
    full_te_df = pd.read_csv(f"{data_root}/emolit_12labels_test.csv")

    train_angle_map = build_angle_map(args.label_subset, args.angle_scheme)
    eval_angle_map = LABEL_SUBSETS[args.label_subset]
    keep_labels = sorted(eval_angle_map.keys(), key=lambda l: eval_angle_map[l])

    tr_df = full_tr_df[full_tr_df["sentiment"].isin(keep_labels)].reset_index(drop=True)
    te_df = full_te_df[full_te_df["sentiment"].isin(keep_labels)].reset_index(drop=True)

    if args.samples_per_class < 500:
        tr_parts = []
        for lbl in keep_labels:
            sub = tr_df[tr_df["sentiment"] == lbl].sample(n=args.samples_per_class, random_state=args.seed)
            tr_parts.append(sub)
        tr_df = pd.concat(tr_parts, ignore_index=True)

    tr_df = tr_df.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)

    label2id = {lbl: i for i, lbl in enumerate(keep_labels)}
    id2label = {i: lbl for lbl, i in label2id.items()}
    train_angles_tensor = torch.tensor(
        [train_angle_map[id2label[i]] for i in range(len(keep_labels))],
        dtype=torch.float32,
        device=device,
    )

    tr_texts = tr_df["text"].tolist()
    tr_y_str = tr_df["sentiment"].tolist()
    tr_y_id = [label2id[l] for l in tr_y_str]
    te_texts = te_df["text"].tolist()
    te_y_str = te_df["sentiment"].tolist()

    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if args.pool_type == "last":
        tokenizer.padding_side = "right"

    use_cache = args.freeze_backbone and args.cache_dir != ""
    cache_file = ""
    if use_cache:
        os.makedirs(args.cache_dir, exist_ok=True)
        safe_name = args.model_name.replace("/", "__")
        cache_file = os.path.join(args.cache_dir, f"{safe_name}_max{args.max_len}_emolit12.pt")

    backbone = None
    hidden_size = None
    num_heads = None
    H_go, M_go, go_y_str = None, None, None

    if use_cache and os.path.exists(cache_file):
        print(f"[Cache HIT] Loading frozen backbone hidden states from {cache_file}")
        cached = torch.load(cache_file, map_location="cpu", weights_only=False)
        hidden_size = cached["hidden_size"]
        num_heads = cached["num_heads"]
        tr_idx = [i for i, l in enumerate(full_tr_df["sentiment"].tolist()) if l in set(keep_labels)]
        if args.samples_per_class < 500:
            rng = np.random.default_rng(args.seed)
            sel = []
            for lbl in keep_labels:
                cands = [i for i in tr_idx if full_tr_df["sentiment"].iloc[i] == lbl]
                sel.extend(rng.choice(cands, size=args.samples_per_class, replace=False).tolist())
            tr_idx = sel
        rng = np.random.default_rng(args.seed)
        rng.shuffle(tr_idx)
        te_idx = [i for i, l in enumerate(full_te_df["sentiment"].tolist()) if l in set(keep_labels)]

        H_tr, M_tr = cached["H_tr"][tr_idx], cached["M_tr"][tr_idx]
        tr_y_str = [full_tr_df["sentiment"].iloc[i] for i in tr_idx]
        tr_y_id = [label2id[l] for l in tr_y_str]
        H_te, M_te = cached["H_te"][te_idx], cached["M_te"][te_idx]
        te_y_str = [full_te_df["sentiment"].iloc[i] for i in te_idx]
        if args.eval_goemotions and "H_go" in cached:
            H_go, M_go, go_y_str = cached["H_go"], cached["M_go"], cached["go_y_str"]
    else:
        print(f"Loading backbone {args.model_name}...")
        backbone = AutoModel.from_pretrained(args.model_name, torch_dtype=torch.bfloat16).to(device)
        cfg = backbone.config
        hidden_size = getattr(cfg, "hidden_size", getattr(cfg, "d_model", 1024))
        num_heads = getattr(cfg, "num_attention_heads", 16)
        if args.freeze_backbone:
            for param in backbone.parameters():
                param.requires_grad = False
            backbone.eval()
            if use_cache:
                print(f"[Cache MISS] Extracting full Emolit-12 (+ GoEmotions) hidden states to {cache_file}...")
                H_tr_full, M_tr_full = extract_backbone_hiddens(backbone, tokenizer, full_tr_df["text"].tolist(), args.max_len, 64, device)
                H_te_full, M_te_full = extract_backbone_hiddens(backbone, tokenizer, full_te_df["text"].tolist(), args.max_len, 64, device)
                go_texts, go_labels, _ = load_goemotions_eval("/mnt/sda/ubuntu/lkx/papers/paper_con5/data/goemotions")
                H_go_full, M_go_full = extract_backbone_hiddens(backbone, tokenizer, go_texts, args.max_len, 64, device)
                torch.save({
                    "hidden_size": hidden_size,
                    "num_heads": num_heads,
                    "H_tr": H_tr_full,
                    "M_tr": M_tr_full,
                    "H_te": H_te_full,
                    "M_te": M_te_full,
                    "H_go": H_go_full,
                    "M_go": M_go_full,
                    "go_y_str": go_labels,
                }, cache_file)
                del backbone
                torch.cuda.empty_cache()
                backbone = None
                tr_idx = [i for i, l in enumerate(full_tr_df["sentiment"].tolist()) if l in set(keep_labels)]
                if args.samples_per_class < 500:
                    rng = np.random.default_rng(args.seed)
                    sel = []
                    for lbl in keep_labels:
                        cands = [i for i in tr_idx if full_tr_df["sentiment"].iloc[i] == lbl]
                        sel.extend(rng.choice(cands, size=args.samples_per_class, replace=False).tolist())
                    tr_idx = sel
                rng = np.random.default_rng(args.seed)
                rng.shuffle(tr_idx)
                te_idx = [i for i, l in enumerate(full_te_df["sentiment"].tolist()) if l in set(keep_labels)]
                H_tr, M_tr = H_tr_full[tr_idx], M_tr_full[tr_idx]
                tr_y_str = [full_tr_df["sentiment"].iloc[i] for i in tr_idx]
                tr_y_id = [label2id[l] for l in tr_y_str]
                H_te, M_te = H_te_full[te_idx], M_te_full[te_idx]
                te_y_str = [full_te_df["sentiment"].iloc[i] for i in te_idx]
                H_go, M_go, go_y_str = H_go_full, M_go_full, go_labels

    head_type = "none" if args.objective == "pretrained" else args.head_type
    model = EmotionHeadModel(
        backbone=backbone,
        hidden_size=hidden_size,
        num_heads=num_heads,
        pool_type=args.pool_type,
        head_type=head_type,
        num_classes=len(keep_labels),
        use_ce_head=(args.objective == "ce"),
        dropout=0.1 if args.objective == "softcse" else 0.0,
    ).to(device=device, dtype=torch.bfloat16)

    if model.head is not None and head_type == "ngpt":
        model.head.normalize_weights()

    train_losses = []
    if args.objective != "pretrained":
        trainable_params = [param for param in model.parameters() if param.requires_grad]
        optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.0 if head_type == "ngpt" else 0.01)

        if use_cache:
            tr_ds = CachedHiddenDataset(H_tr, M_tr, torch.tensor(tr_y_id, dtype=torch.long))
            tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)
        else:
            tr_ds = TextDataset(tr_texts, tr_y_id)
            def collate_fn(batch):
                txts, ys = zip(*batch)
                enc = tokenizer(list(txts), padding=True, truncation=True, max_length=args.max_len, return_tensors="pt")
                return enc["input_ids"], enc["attention_mask"], torch.tensor(ys, dtype=torch.long)
            tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)

        for epoch in range(1, args.epochs + 1):
            model.train()
            if backbone is not None and args.freeze_backbone:
                backbone.eval()
            ep_loss = 0.0
            n_steps = 0
            for batch in tr_loader:
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    if use_cache:
                        h_b, m_b, y_b = batch
                        emb = model.forward_from_hidden(h_b.to(device), m_b.to(device))
                    else:
                        ids_b, m_b, y_b = batch
                        emb = model(ids_b.to(device), m_b.to(device))
                    y_b = y_b.to(device)
                    if args.objective == "sincere":
                        loss = compute_sincere_loss(emb, y_b, tau=args.tau)
                    elif args.objective == "softcse":
                        loss = compute_softcse_loss(emb, y_b, train_angles_tensor, tau=args.tau)
                    elif args.objective == "circular":
                        loss = compute_circular_cse_loss(emb, y_b, train_angles_tensor, margin=args.margin)
                    elif args.objective == "ce":
                        logits = model.ce_linear(F.normalize(emb, dim=-1).to(emb.dtype))
                        loss = F.cross_entropy(logits.float() / args.tau, y_b)
                    elif args.objective == "dual_gram":
                        loss = compute_dual_geometry_loss(
                            emb, y_b, train_angles_tensor, num_classes=len(keep_labels),
                            alpha=args.alpha, mode="gram_mix", tau=args.tau,
                        )
                    elif args.objective == "bivariate_circ":
                        loss = compute_dual_geometry_loss(
                            emb, y_b, train_angles_tensor, num_classes=len(keep_labels),
                            alpha=args.alpha, mode="bivariate_circ", tau=args.tau,
                        )
                    elif args.objective == "dual_split":
                        loss = compute_dual_geometry_loss(
                            emb, y_b, train_angles_tensor, num_classes=len(keep_labels),
                            alpha=args.alpha, mode="subspace_split", tau=args.tau,
                        )
                    else:
                        raise ValueError(args.objective)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                if model.head is not None and head_type == "ngpt":
                    model.head.normalize_weights()
                ep_loss += float(loss.item())
                n_steps += 1
            mean_loss = ep_loss / max(n_steps, 1)
            train_losses.append(mean_loss)
            if epoch in (1, 5, 10, args.epochs):
                print(f"  Epoch {epoch:02d}/{args.epochs} | loss={mean_loss:.4f} | elapsed={time.time()-t0:.1f}s", flush=True)

    model.eval()
    @torch.no_grad()
    def encode_all(texts_or_H, M_opt=None, return_inter=False):
        embs = []
        inters = {k: [] for k in ["input", "attn", "after_attn", "mlp", "output"]} if return_inter else None
        if use_cache:
            N = texts_or_H.size(0)
            for i in range(0, N, args.batch_size):
                h_b = texts_or_H[i:i + args.batch_size].to(device)
                m_b = M_opt[i:i + args.batch_size].to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    if return_inter and model.head is not None:
                        e_b, inter_b = model.forward_from_hidden(h_b, m_b, return_intermediates=True)
                        for k in inters:
                            inters[k].append(inter_b[k].float().cpu().numpy())
                    else:
                        e_b = model.forward_from_hidden(h_b, m_b)
                embs.append(e_b.float().cpu().numpy())
        else:
            N = len(texts_or_H)
            for i in range(0, N, args.batch_size):
                enc = tokenizer(
                    texts_or_H[i:i + args.batch_size], padding=True, truncation=True,
                    max_length=args.max_len, return_tensors="pt"
                ).to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    if return_inter and model.head is not None:
                        e_b, inter_b = model(enc["input_ids"], enc["attention_mask"], return_intermediates=True)
                        for k in inters:
                            inters[k].append(inter_b[k].float().cpu().numpy())
                    else:
                        e_b = model(enc["input_ids"], enc["attention_mask"])
                embs.append(e_b.float().cpu().numpy())
        X = np.concatenate(embs, axis=0)
        if return_inter and model.head is not None:
            inters = {k: np.concatenate(v, axis=0) for k, v in inters.items()}
            return X, inters
        return X, None

    if use_cache:
        X_tr, _ = encode_all(H_tr, M_tr, return_inter=False)
        X_te, inter_te = encode_all(H_te, M_te, return_inter=args.save_intermediates)
    else:
        X_tr, _ = encode_all(tr_texts, return_inter=False)
        X_te, inter_te = encode_all(te_texts, return_inter=args.save_intermediates)

    if args.objective == "dual_split":
        def combine_split(X):
            c = l2_normalize(X[:, :2]) * math.sqrt(args.alpha)
            d = l2_normalize(X[:, 2:]) * math.sqrt(1.0 - args.alpha)
            return np.concatenate([c, d], axis=1)
        X_tr = combine_split(X_tr)
        X_te = combine_split(X_te)

    metrics, sim_mat, present = compute_geometry_metrics(
        X_te, te_y_str, X_tr, tr_y_str,
        angle_map=eval_angle_map, polarity_map=ECM12_POLARITY, seed=args.seed,
    )
    if args.angle_scheme != "ecm" and args.label_subset == 12:
        train_pol = {l: ECM12_POLARITY[l] for l in keep_labels}
        m_tr_target, _, _ = compute_geometry_metrics(
            X_te, te_y_str, None, None,
            angle_map=train_angle_map, polarity_map=train_pol, seed=args.seed,
        )
        metrics["target_angle_r_off"] = m_tr_target["angle_r_off"]
        metrics["target_circ_alignment"] = m_tr_target["circ_alignment"]
        metrics["target_procrustes_r2"] = m_tr_target["procrustes_r2"]

    pca_curve = eval_pca_curve(X_te, te_y_str, dims=(2, 4, 8, 16, 32, 64), seed=args.seed)

    X_te_norm = l2_normalize(X_te)
    X_tr_norm = l2_normalize(X_tr)
    pca_fit = PCA(n_components=min(2, X_te_norm.shape[1]), random_state=args.seed).fit(X_tr_norm)
    X_te_top2 = pca_fit.transform(X_te_norm)
    X_tr_top2 = pca_fit.transform(X_tr_norm)
    X_te_res = X_te_norm - pca_fit.inverse_transform(X_te_top2)
    X_tr_res = X_tr_norm - pca_fit.inverse_transform(X_tr_top2)

    m_top2, _, _ = compute_geometry_metrics(X_te_top2, te_y_str, X_tr_top2, tr_y_str, angle_map=eval_angle_map, seed=args.seed)
    m_res, _, _ = compute_geometry_metrics(X_te_res, te_y_str, X_tr_res, tr_y_str, angle_map=eval_angle_map, seed=args.seed)

    subspace_summary = {
        "top2_v_measure": m_top2["v_measure"],
        "top2_cd_r_off": m_top2["cd_r_off"],
        "top2_angle_r_off": m_top2["angle_r_off"],
        "top2_lp_acc": m_top2.get("lp_acc", float("nan")),
        "res_v_measure": m_res["v_measure"],
        "res_cd_r_off": m_res["cd_r_off"],
        "res_angle_r_off": m_res["angle_r_off"],
        "res_lp_acc": m_res.get("lp_acc", float("nan")),
    }

    go_results = {}
    if args.eval_goemotions:
        if use_cache and H_go is not None:
            X_go, _ = encode_all(H_go, M_go, return_inter=False)
        else:
            go_texts, go_y_str, _ = load_goemotions_eval("/mnt/sda/ubuntu/lkx/papers/paper_con5/data/goemotions")
            X_go, _ = encode_all(go_texts, return_inter=False)
        if args.objective == "dual_split":
            X_go = combine_split(X_go)
        X_go_norm = l2_normalize(X_go)
        go_results["all28_v_measure"] = eval_vmeasure(X_go_norm, go_y_str, n_init=10, seed=args.seed)
        X_go_2d = PCA(n_components=2, random_state=args.seed).fit_transform(X_go_norm)
        go_results["all28_pca2_v_measure"] = eval_vmeasure(X_go_2d, go_y_str, n_init=10, seed=args.seed)
        overlap = {"love", "joy", "excitement", "surprise", "anger", "fear", "disgust", "sadness", "relief"}
        seen_idx = [i for i, l in enumerate(go_y_str) if l in overlap]
        unseen_idx = [i for i, l in enumerate(go_y_str) if l not in overlap]
        if seen_idx:
            X_go_seen = X_go_norm[seen_idx]
            y_go_seen = [go_y_str[i] for i in seen_idx]
            m_go_seen, _, _ = compute_geometry_metrics(X_go_seen, y_go_seen, X_tr_norm, tr_y_str, angle_map=ECM12_ANGLES, seed=args.seed)
            go_results["seen9_v_measure"] = m_go_seen["v_measure"]
            go_results["seen9_cd_r_off"] = m_go_seen["cd_r_off"]
            go_results["seen9_angle_r_off"] = m_go_seen["angle_r_off"]
            go_results["seen9_lp_acc"] = m_go_seen.get("lp_acc", float("nan"))
            go_results["seen9_nc_acc"] = m_go_seen.get("nc_acc", float("nan"))
        if unseen_idx:
            X_go_unseen = X_go_norm[unseen_idx]
            y_go_unseen = [go_y_str[i] for i in unseen_idx]
            go_results["unseen_v_measure"] = eval_vmeasure(X_go_unseen, y_go_unseen, n_init=10, seed=args.seed)
            X_go_unseen_2d = PCA(n_components=2, random_state=args.seed).fit_transform(X_go_unseen)
            go_results["unseen_pca2_v_measure"] = eval_vmeasure(X_go_unseen_2d, y_go_unseen, n_init=10, seed=args.seed)
            neu_idx = [i for i, l in enumerate(go_y_str) if l == "neutral"]
            if neu_idx:
                neu_c = l2_normalize(X_go_norm[neu_idx].mean(axis=0, keepdims=True))[0]
                tr_c = l2_normalize(np.stack([X_tr_norm[np.array(tr_y_str) == l].mean(axis=0) for l in present], axis=0))
                go_results["neutral_to_ecm12_cos"] = {l: float(neu_c @ tr_c[i]) for i, l in enumerate(present)}
        np.savez_compressed(os.path.join(args.out_dir, "goemotions_embs.npz"), X=X_go.astype(np.float32), y=np.array(go_y_str))
        # Also evaluate real multi-label mixed emotions (adjacent vs orthogonal vs opposite/antipodal)
        if not use_cache and args.label_subset == 12:
            mix_samples = load_multilabel_goemotions("/mnt/sda/ubuntu/lkx/papers/paper_con5/data/goemotions", set(present))
            mix_texts = [s[0] for s in mix_samples]
            mix_pairs = [(s[1], s[2]) for s in mix_samples]
            X_mix, _ = encode_all(mix_texts, return_inter=False)
            if args.objective == "dual_split":
                X_mix = combine_split(X_mix)
            go_results["mixed_emotions"] = analyze_mixed_embeddings(X_mix, mix_pairs, X_tr_norm, tr_y_str, present)

    inter_summary = {}
    if inter_te is not None:
        for k, arr in inter_te.items():
            mk, _, _ = compute_geometry_metrics(arr, te_y_str, None, None, angle_map=eval_angle_map, seed=args.seed)
            inter_summary[k] = {
                "v_measure": mk["v_measure"],
                "cd_r_off": mk["cd_r_off"],
                "angle_r_off": mk["angle_r_off"],
                "pr_all": mk["pr_all"],
                "mean_norm": float(np.mean(np.linalg.norm(arr, axis=1))),
                "std_norm": float(np.std(np.linalg.norm(arr, axis=1))),
            }

    payload = {
        "args": vars(args),
        "elapsed_sec": time.time() - t0,
        "train_losses": train_losses,
        "metrics": metrics,
        "pca_curve": pca_curve,
        "subspace_summary": subspace_summary,
        "goemotions": go_results,
        "intermediates": inter_summary,
        "label_order": present,
        "sim_matrix": sim_mat.tolist(),
    }
    with open(os.path.join(args.out_dir, "results.json"), "w") as f:
        json.dump(payload, f, indent=2)
    np.savez_compressed(
        os.path.join(args.out_dir, "embeddings.npz"),
        X_train=X_tr.astype(np.float32),
        y_train=np.array(tr_y_str),
        X_test=X_te.astype(np.float32),
        y_test=np.array(te_y_str),
    )

    print(
        f"[DONE] {args.out_dir} | VM={metrics['v_measure']:.4f} | CD-r={metrics['cd_r_off']:.4f} "
        f"| CD-all={metrics['cd_r_all']:.4f} | Ang-r={metrics['angle_r_off']:.4f} "
        f"| WinPol-r={metrics['within_pol_angle_r']:.4f} | LP={metrics.get('lp_acc', float('nan')):.4f} "
        f"| Conf-CD-r={metrics.get('conf_cd_r', float('nan')):.4f} | PCA2-VM={pca_curve.get('2', float('nan')):.4f} "
        f"| PR_c={metrics['pr_centroids']:.2f} | time={time.time()-t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
