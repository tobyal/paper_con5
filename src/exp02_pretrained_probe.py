"""
Exp 02: Deep Layer-wise, Pooling, Centering/ABTT, Prompting, and Spectral Analysis
of Natural Pretrained Emotion Geometry across Encoder, LLM-Encoder, and Decoder-Only LLMs.
"""
import argparse
import json
import os
import time
import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import LeaveOneOut
from scipy.stats import pearsonr

from metrics import (
    ECM12_ANGLES,
    ECM12_POLARITY,
    NRC_VAD_12,
    compute_geometry_metrics,
    l2_normalize,
)


def apply_transform(X: np.ndarray, X_ref: np.ndarray, mode: str) -> np.ndarray:
    """Apply anisotropy removal / centering fitted strictly on X_ref (no test leakage)."""
    X = np.asarray(X, dtype=np.float64)
    X_ref = np.asarray(X_ref, dtype=np.float64)
    if mode == "raw":
        return X
    mu = X_ref.mean(axis=0, keepdims=True)
    Xc = X - mu
    if mode == "centered":
        return Xc
    if mode.startswith("abtt_"):
        k = int(mode.split("_")[1])
        X_ref_c = X_ref - mu
        pca = PCA(n_components=min(k, X_ref_c.shape[0] - 1, X_ref_c.shape[1])).fit(X_ref_c)
        comps = pca.components_
        return Xc - (Xc @ comps.T) @ comps
    raise ValueError(f"Unknown transform mode: {mode}")


def spectral_energy_profile(X_all: np.ndarray, y: list, present: list):
    """Measure where between-class emotion centroid variance lives along the global covariance eigenspectrum."""
    Xc = X_all - X_all.mean(axis=0, keepdims=True)
    _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    ev = S ** 2
    ev_frac = ev / np.clip(ev.sum(), 1e-12, None)
    pr_global = float((ev.sum() ** 2) / np.clip((ev ** 2).sum(), 1e-12, None))
    pc1_frac = float(ev_frac[0])

    y_arr = np.asarray(y)
    centroids = np.stack([Xc[y_arr == l].mean(axis=0) for l in present], axis=0)
    centroids = centroids - centroids.mean(axis=0, keepdims=True)
    proj = centroids @ Vt.T
    emo_energy_per_pc = np.sum(proj ** 2, axis=0)
    total_emo = float(np.clip(emo_energy_per_pc.sum(), 1e-12, None))
    emo_frac = emo_energy_per_pc / total_emo
    R = len(emo_frac)

    top10 = float(emo_frac[:min(10, R)].sum())
    top50 = float(emo_frac[:min(50, R)].sum())
    tail = float(emo_frac[min(100, R):].sum()) if R > 100 else 0.0
    ranks = np.arange(R, dtype=np.float64) / max(R - 1, 1)
    mean_rank = float(np.sum(emo_frac * ranks))
    log_ev = np.log(np.clip(ev_frac, 1e-12, None))
    emo_log_ev = float(np.sum(emo_frac * log_ev))
    iso_log_ev = float(np.mean(log_ev))
    return {
        "pc1_var_frac": pc1_frac,
        "pr_global": pr_global,
        "emo_energy_top10": top10,
        "emo_energy_top50": top50,
        "emo_energy_tail100": tail,
        "emo_mean_pc_rank": mean_rank,
        "emo_vs_iso_log_ev": emo_log_ev - iso_log_ev,
    }


def vad_axis_decodability(X_te: np.ndarray, y_te: list, present: list):
    """LOO Ridge regression R^2 and Pearson r from the 12 class centroids to human V, A, D ratings."""
    X_norm = l2_normalize(X_te)
    y_arr = np.asarray(y_te)
    C = np.stack([X_norm[y_arr == l].mean(axis=0) for l in present], axis=0)
    C = C - C.mean(axis=0, keepdims=True)
    out = {}
    for axis_idx, name in enumerate(["valence", "arousal", "dominance"]):
        target = np.array([NRC_VAD_12[l][axis_idx] for l in present])
        preds = np.zeros_like(target)
        loo = LeaveOneOut()
        for tr_i, te_i in loo.split(C):
            reg = Ridge(alpha=1.0).fit(C[tr_i], target[tr_i])
            preds[te_i] = reg.predict(C[te_i])
        r = float(pearsonr(target, preds)[0]) if np.std(preds) > 1e-12 else 0.0
        ss_res = float(np.sum((target - preds) ** 2))
        ss_tot = float(np.sum((target - target.mean()) ** 2))
        r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
        out[f"{name}_loo_r"] = r
        out[f"{name}_loo_r2"] = float(r2)
    return out


@torch.no_grad()
def extract_all_layers(model, tokenizer, texts: list, pool_types: list, max_len: int, batch_size: int, device):
    model.eval()
    results = {pt: None for pt in pool_types}
    N = len(texts)
    for i in range(0, N, batch_size):
        enc = tokenizer(
            texts[i:i + batch_size], padding=True, truncation=True, max_length=max_len, return_tensors="pt"
        ).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(**enc, output_hidden_states=True)
        hs = out.hidden_states
        mask = enc["attention_mask"]
        lengths = (mask.long().sum(dim=1) - 1).clamp(min=0)
        b_idx = torch.arange(mask.size(0), device=device)
        mask_f = mask.unsqueeze(-1).float()
        mask_sum = mask_f.sum(dim=1).clamp_min(1.0)

        for pt in pool_types:
            if results[pt] is None:
                results[pt] = [[] for _ in range(len(hs))]
            for li, h in enumerate(hs):
                hf = h.float()
                if pt == "cls":
                    v = hf[:, 0]
                elif pt == "last":
                    v = hf[b_idx, lengths]
                elif pt == "mean":
                    v = (hf * mask_f).sum(dim=1) / mask_sum
                else:
                    raise ValueError(pt)
                results[pt][li].append(v.cpu().numpy().astype(np.float32))

    for pt in pool_types:
        results[pt] = [np.concatenate(chunks, axis=0) for chunks in results[pt]]
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_name", type=str, required=True)
    p.add_argument("--pool_types", type=str, default="mean,last")
    p.add_argument("--prompt_mode", type=str, default="raw", choices=["raw", "emotion_prompt"])
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--max_len", type=int, default=128)
    p.add_argument("--out_dir", type=str, required=True)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()

    data_root = "/mnt/sda/ubuntu/lkx/papers/paper_con5/seed_paper/EmpiricalCircumplexModel/dataset"
    tr_df = pd.read_csv(f"{data_root}/emolit_12labels_train.csv")
    te_df = pd.read_csv(f"{data_root}/emolit_12labels_test.csv")
    tr_sub = pd.concat(
        [tr_df[tr_df["sentiment"] == l].sample(n=200, random_state=42) for l in sorted(ECM12_ANGLES.keys())],
        ignore_index=True,
    )

    def fmt(texts):
        if args.prompt_mode == "raw":
            return texts
        return [f'Text: "{t}"\nThe emotion expressed by this text is' for t in texts]

    tr_texts = fmt(tr_sub["text"].tolist())
    te_texts = fmt(te_df["text"].tolist())
    tr_y = tr_sub["sentiment"].tolist()
    te_y = te_df["sentiment"].tolist()

    pool_types = [x.strip() for x in args.pool_types.split(",") if x.strip()]
    tok = AutoTokenizer.from_pretrained(args.model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    print(f"Loading {args.model_name} (prompt={args.prompt_mode}, pools={pool_types})...", flush=True)
    model = AutoModel.from_pretrained(args.model_name, torch_dtype=torch.bfloat16).to(device).eval()

    tr_layers = extract_all_layers(model, tok, tr_texts, pool_types, args.max_len, args.batch_size, device)
    te_layers = extract_all_layers(model, tok, te_texts, pool_types, args.max_len, args.batch_size, device)
    num_layers = len(te_layers[pool_types[0]])
    del model
    torch.cuda.empty_cache()

    present = sorted(ECM12_ANGLES.keys(), key=lambda l: ECM12_ANGLES[l])

    records = []
    for pt in pool_types:
        for li in range(num_layers):
            X_tr_raw = tr_layers[pt][li]
            X_te_raw = te_layers[pt][li]
            spec = spectral_energy_profile(X_te_raw, te_y, present)

            modes = ["raw", "centered"]
            if li == num_layers - 1 or li % 3 == 0 or li == num_layers // 2:
                modes.extend(["abtt_3", "abtt_10"])

            for mode in modes:
                X_tr_m = apply_transform(X_tr_raw, X_tr_raw, mode)
                X_te_m = apply_transform(X_te_raw, X_tr_raw, mode)
                do_lp = (li == num_layers - 1 or li == 0 or li % 3 == 0 or li == num_layers // 2)
                m, _, _ = compute_geometry_metrics(
                    X_te_m, te_y,
                    X_tr_m if do_lp else None,
                    tr_y if do_lp else None,
                    angle_map=ECM12_ANGLES,
                    polarity_map=ECM12_POLARITY,
                    seed=42,
                )
                vad_dec = vad_axis_decodability(X_te_m, te_y, present) if do_lp else {}
                rec = {
                    "model": args.model_name,
                    "prompt_mode": args.prompt_mode,
                    "pool": pt,
                    "layer": li,
                    "layer_frac": li / max(num_layers - 1, 1),
                    "transform": mode,
                    **m,
                    **vad_dec,
                    **(spec if mode == "raw" else {}),
                }
                records.append(rec)

        sub_c = [r for r in records if r["pool"] == pt and r["transform"] == "centered"]
        best_cd = max(sub_c, key=lambda r: r["cd_r_off"] if not np.isnan(r["cd_r_off"]) else -9)
        best_vm = max(sub_c, key=lambda r: r["v_measure"])
        last_raw = [r for r in records if r["pool"] == pt and r["transform"] == "raw" and r["layer"] == num_layers - 1][0]
        last_c = [r for r in records if r["pool"] == pt and r["transform"] == "centered" and r["layer"] == num_layers - 1][0]
        print(
            f"[{pt}] Last(raw): VM={last_raw['v_measure']:.3f} CD-r={last_raw['cd_r_off']:.3f} Ang-r={last_raw['angle_r_off']:.3f} WinPol={last_raw['within_pol_angle_r']:.3f} LP={last_raw.get('lp_acc', float('nan')):.3f}\n"
            f"[{pt}] Last(cen): VM={last_c['v_measure']:.3f} CD-r={last_c['cd_r_off']:.3f} Ang-r={last_c['angle_r_off']:.3f} WinPol={last_c['within_pol_angle_r']:.3f} LP={last_c.get('lp_acc', float('nan')):.3f}\n"
            f"[{pt}] Best-CD(cen) @L{best_cd['layer']:02d}/{num_layers-1}: VM={best_cd['v_measure']:.3f} CD-r={best_cd['cd_r_off']:.3f} Ang-r={best_cd['angle_r_off']:.3f} WinPol={best_cd['within_pol_angle_r']:.3f} VAD-r={best_cd['vad_r_off']:.3f}\n"
            f"[{pt}] Best-VM(cen) @L{best_vm['layer']:02d}/{num_layers-1}: VM={best_vm['v_measure']:.3f} CD-r={best_vm['cd_r_off']:.3f} Ang-r={best_vm['angle_r_off']:.3f} WinPol={best_vm['within_pol_angle_r']:.3f}",
            flush=True,
        )

    out_path = os.path.join(args.out_dir, "layer_probe_results.json")
    with open(out_path, "w") as f:
        json.dump(records, f, indent=2)
    print(f"Saved {len(records)} records to {out_path} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
