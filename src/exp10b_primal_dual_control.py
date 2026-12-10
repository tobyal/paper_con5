"""
Exp 10b: Mechanistic Control for Primal-Dual Misalignment (Exp 10 follow-up).
Tests WHY static difference-of-means steering v_t has only cos~0.28 with true causal gradient g_t
despite cross-context gradient flatness (cos~0.92), and what happens to causal circumplex transfer
CD-r and asymmetry when steering with primal vs covariance-corrected vs dual bases!

Compares 6 unit-norm steering bases at exact same step scale (0.15 * mean_norm):
  1. static_diff_mean:  v_t = mean(h|y=t) - mean(h)           [primal / covariant]
  2. whitened_lda:      u_t = (Sigma_w + lam I)^{-1} v_t      [covariance-corrected primal]
  3. probe_weight:      w_probe[t] (L2 LogisticRegression)    [discriminative dual from h alone]
  4. unembed_row:       W_U[t] - mean(W_U[12])                [static output-head dual]
  5. mean_svf_grad:     mean_c grad_h logP(t | h_c)           [averaged causal dual]
  6. exact_local_svf:   grad_h logP(t | h_c)                  [context-specific causal dual]
"""
import json, os, time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from sklearn.linear_model import LogisticRegression
from scipy.stats import pearsonr

from metrics import ECM12_ANGLES, ECM12_POLARITY, angle_diff_deg, polarity_dist, l2_normalize
from exp10_asymmetry_and_svf import get_last_hiddens


def eval_transfer_metrics(T, cd_mat):
    E = T.shape[0]
    off = ~np.eye(E, dtype=bool)
    iu = np.triu_indices(E, k=1)
    T_sym = 0.5 * (T + T.T)
    T_asym = 0.5 * (T - T.T)
    num = np.linalg.norm(T_asym[off])
    den = np.linalg.norm(T_sym[off]) + 1e-12
    cd_r = float(-pearsonr(cd_mat[off], T[off])[0])
    cd_r_sym = float(-pearsonr(cd_mat[iu], T_sym[iu])[0])
    return {
        "cd_r": cd_r,
        "cd_r_sym": cd_r_sym,
        "asym_index": float(num / den),
        "diag_mean": float(np.mean(np.diag(T))),
        "off_mean": float(np.mean(T[off])),
    }


def run_primal_dual(model_name: str, layer: int, beta: float, device: torch.device):
    print(f"\n=== Exp 10b Primal-Dual Control: {model_name} (L{layer}, beta={beta}) ===", flush=True)
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16).to(device).eval()

    present = sorted(ECM12_ANGLES.keys(), key=lambda l: ECM12_ANGLES[l])
    E = len(present)
    token_ids = [tok.encode(" " + l, add_special_tokens=False)[0] for l in present]
    id_t = torch.tensor(token_ids, dtype=torch.long, device=device)
    cd_mat = np.zeros((E, E))
    for i, li in enumerate(present):
        for j, lj in enumerate(present):
            cd_mat[i, j] = polarity_dist(ECM12_POLARITY[li], ECM12_POLARITY[lj]) + angle_diff_deg(ECM12_ANGLES[li], ECM12_ANGLES[lj]) / 30.0

    data_root = "/mnt/sda/ubuntu/lkx/papers/paper_con5/seed_paper/EmpiricalCircumplexModel/dataset"
    tr_df = pd.read_csv(f"{data_root}/emolit_12labels_train.csv")
    te_df = pd.read_csv(f"{data_root}/emolit_12labels_test.csv")
    tr_sub = pd.concat([tr_df[tr_df["sentiment"] == l].sample(n=150, random_state=42) for l in present], ignore_index=True)
    steer_prompts = [f'Text: "{t}"\nThe primary emotion expressed in this text is' for t in tr_sub["text"].tolist()]
    H_tr = get_last_hiddens(model, tok, steer_prompts, layer, 64, device)
    D = H_tr.shape[1]
    mean_norm = float(np.mean(np.linalg.norm(H_tr, axis=1)))
    scale = beta * (mean_norm * 0.15)
    global_mu = H_tr.mean(axis=0)
    y_tr = tr_sub["sentiment"].values
    y_idx = np.array([present.index(l) for l in y_tr])

    # 1. Static primal diff-of-means
    V_diff = np.stack([H_tr[y_tr == l].mean(axis=0) - global_mu for l in present], axis=0)
    # 2. Whitened LDA: (Sigma_within + lam I)^{-1} V_diff
    H_within = np.concatenate([H_tr[y_tr == l] - H_tr[y_tr == l].mean(axis=0, keepdims=True) for l in present], axis=0)
    Sigma_w = (H_within.T @ H_within) / len(H_within)
    lam = 0.05 * np.trace(Sigma_w) / D
    V_white = np.linalg.solve(Sigma_w + lam * np.eye(D), V_diff.T).T
    # 3. Discriminative probe weight (fit purely on H_tr, no W_U or gradients!)
    Hc = H_tr - global_mu
    clf = LogisticRegression(C=0.1, max_iter=300, tol=1e-3, random_state=42).fit(Hc / (np.std(Hc) + 1e-8), y_idx)
    V_probe = clf.coef_.copy()
    # 4. Static unembedding row (W_U[t] - mean(W_U[12]))
    W_U = model.lm_head.weight[id_t].detach().float().cpu().numpy()
    V_wu = W_U - W_U.mean(axis=0, keepdims=True)

    bases = {
        "static_diff_mean": l2_normalize(V_diff),
        "whitened_lda": l2_normalize(V_white),
        "probe_weight": l2_normalize(V_probe),
        "unembed_row": l2_normalize(V_wu),
    }

    # Neutral evaluation prompts (30 GoEmotions neutral sentences)
    neutral_texts = []
    with open("/mnt/sda/ubuntu/lkx/papers/paper_con5/data/goemotions/test.tsv") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2 and parts[1].strip() == "27":
                txt = parts[0].strip()
                if 20 <= len(txt) <= 160:
                    neutral_texts.append(txt)
            if len(neutral_texts) >= 30:
                break
    neu_prompts = [f'Text: "{t}"\nThe primary emotion expressed in this text is' for t in neutral_texts]

    # Emotional context prompts: 4 real Emolit test sentences per starting emotion (48 total)
    ctx_prompts_by_emo = {}
    for l in present:
        sub = te_df[te_df["sentiment"] == l].sample(n=4, random_state=42)["text"].tolist()
        ctx_prompts_by_emo[l] = [f'Text: "{t}"\nThe primary emotion expressed in this text is' for t in sub]

    block_mod = model.model.layers[layer - 1]

    def get_exact_grads_batch(prompts_list):
        """Returns mean unit gradient [12, D] across prompts_list."""
        enc = tok(prompts_list, padding=True, truncation=True, max_length=160, return_tensors="pt").to(device)
        saved = {}
        def cap_hook(_m, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            h_req = h.detach().clone().requires_grad_(True)
            saved["h"] = h_req
            return (h_req,) + out[1:] if isinstance(out, tuple) else h_req
        grads = []
        for t in range(E):
            hd = block_mod.register_forward_hook(cap_hook)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(**enc).logits[:, -1, :].float()
            hd.remove()
            logp = F.log_softmax(logits, dim=-1)[:, token_ids[t]].mean()
            g = torch.autograd.grad(logp, saved["h"])[0][:, -1, :].detach().float().mean(dim=0)
            grads.append(F.normalize(g, dim=0).cpu().numpy())
            model.zero_grad(set_to_none=True)
        return np.stack(grads, axis=0)  # [12, D]

    G_neu = get_exact_grads_batch(neu_prompts[:12])  # [12, D]
    G_ctx = np.stack([get_exact_grads_batch(ctx_prompts_by_emo[l]) for l in present], axis=0)  # [12_ctx, 12_tgt, D]
    G_mean = l2_normalize(G_ctx.mean(axis=0))
    bases["mean_svf_grad"] = G_mean

    @torch.no_grad()
    def eval_prompts_logp(prompts_list, steer_np=None):
        hd = None
        if steer_np is not None:
            sv = torch.tensor(steer_np * scale, dtype=torch.bfloat16, device=device)
            def hk(_m, _inp, out):
                h = (out[0] if isinstance(out, tuple) else out).clone()
                h[:, -1, :] = h[:, -1, :] + sv
                return (h,) + out[1:] if isinstance(out, tuple) else h
            hd = block_mod.register_forward_hook(hk)
        try:
            enc = tok(prompts_list, padding=True, truncation=True, max_length=160, return_tensors="pt").to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(**enc).logits[:, -1, :].float()
            return F.log_softmax(logits, dim=-1)[:, token_ids].cpu().numpy()
        finally:
            if hd is not None:
                hd.remove()

    base_neu_lp = eval_prompts_logp(neu_prompts, None).mean(axis=0)  # [12]
    base_ctx_lp = {s: eval_prompts_logp(ctx_prompts_by_emo[present[s]], None) for s in range(E)}

    results = {}
    for name in ["static_diff_mean", "whitened_lda", "probe_weight", "unembed_row", "mean_svf_grad", "exact_local_svf"]:
        # Cosine alignment with exact gradients
        if name == "exact_local_svf":
            cos_neu, cos_ctx = 1.0, 1.0
        else:
            B = bases[name]
            cos_neu = float(np.mean(np.sum(B * G_neu, axis=1)))
            cos_ctx = float(np.mean(np.sum(B[None, :, :] * G_ctx, axis=2)))

        # Neutral 12x12 transfer matrix
        T_neu = np.zeros((E, E), dtype=np.float64)
        for a in range(E):
            v = G_neu[a] if name == "exact_local_svf" else bases[name][a]
            T_neu[a] = eval_prompts_logp(neu_prompts, v).mean(axis=0) - base_neu_lp
        tm = eval_transfer_metrics(T_neu, cd_mat)

        # 12 emotional contexts x 11 targets
        flips_all, flips_opp, boosts_all = [], [], []
        for s in range(E):
            p_list = ctx_prompts_by_emo[present[s]]
            blp = base_ctx_lp[s]
            for t in range(E):
                if t == s:
                    continue
                v = G_ctx[s, t] if name == "exact_local_svf" else bases[name][t]
                lp = eval_prompts_logp(p_list, v)
                fl = (np.argmax(lp, axis=1) == t).astype(float)
                bo = lp[:, t] - blp[:, t]
                flips_all.extend(fl.tolist())
                boosts_all.extend(bo.tolist())
                if angle_diff_deg(ECM12_ANGLES[present[s]], ECM12_ANGLES[present[t]]) >= 149.0:
                    flips_opp.extend(fl.tolist())

        r = {
            "cos_with_grad_neu": cos_neu,
            "cos_with_grad_ctx": cos_ctx,
            "flip_all": float(np.mean(flips_all)),
            "flip_opp": float(np.mean(flips_opp)),
            "boost_all": float(np.mean(boosts_all)),
            "transfer_cd_r": tm["cd_r"],
            "transfer_cd_r_sym": tm["cd_r_sym"],
            "transfer_asym": tm["asym_index"],
            "diag_mean": tm["diag_mean"],
        }
        results[name] = r
        print(
            f"  [{name:17s}] cos(g)={cos_ctx:.3f} | flip={r['flip_all']:.3f} (opp={r['flip_opp']:.3f}) boost={r['boost_all']:+.2f} "
            f"| Transfer CD-r={r['transfer_cd_r']:.3f} (sym={r['transfer_cd_r_sym']:.3f}) asym={r['transfer_asym']:.3f}",
            flush=True,
        )

    del model; torch.cuda.empty_cache()
    return results


def main():
    out_dir = "/mnt/sda/ubuntu/lkx/papers/paper_con5/experiments/exp10_asymmetry_svf"
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    out = {
        "qwen25_3b_base_L34": run_primal_dual("Qwen/Qwen2.5-3B", 34, 1.0, device),
        "qwen25_3b_inst_L34": run_primal_dual("Qwen/Qwen2.5-3B-Instruct", 34, 1.0, device),
        "qwen25_3b_inst_L30": run_primal_dual("Qwen/Qwen2.5-3B-Instruct", 30, 1.0, device),
    }
    path = os.path.join(out_dir, "exp10b_primal_dual_control.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {path} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
