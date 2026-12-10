"""
Exp 10 (Direction 2):
  Part A: Causal Steering Asymmetry Decomposition (Qwen2.5-3B Base & Instruct at L30 & L34)
    - Separates (1) Softmax / base-rate prior effects, (2) Unembedding row norm ||W_U[b]||,
      (3) Direct linear readout v_a^T W_U[b] vs full nonlinear downstream circuit (L34->L36),
      and (4) True residual psychological asymmetry (negativity / high-arousal dominance).
  Part B: Context-Dependent Steering Vector Fields (SVF, inspired by EMNLP 2026)
    - Steers from ALL 12 emotional starting contexts (real Emolit test texts for each state c)
      toward all 12 target emotions t!
    - Measures context-dependent steering gain & backfire rate as a function of circumplex angle dtheta(c, t).
    - Computes exact local input-gradient steering directions g_{c -> t} = grad_h log P(t | h_c)
      and measures curvature / context-divergence cos(g_{c1->t}, g_{c2->t}).
    - Directly compares Static Global Steering (v_t) vs Local Transition (mu_t - mu_c) vs Local SVF Gradient (g_{c->t})!
"""
import argparse
import json
import os
import time
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from scipy.stats import pearsonr, spearmanr

from metrics import ECM12_ANGLES, ECM12_POLARITY, angle_diff_deg, polarity_dist, l2_normalize


@torch.no_grad()
def get_last_hiddens(model, tok, prompts: list, layer_idx: int, batch_size: int, device):
    vecs = []
    old = tok.padding_side
    tok.padding_side = "left"
    for i in range(0, len(prompts), batch_size):
        enc = tok(prompts[i:i + batch_size], padding=True, truncation=True, max_length=160, return_tensors="pt").to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(**enc, output_hidden_states=True)
        h = out.hidden_states[layer_idx][:, -1, :].float()
        vecs.append(h.cpu().numpy())
    tok.padding_side = old
    return np.concatenate(vecs, axis=0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_name", type=str, required=True)
    p.add_argument("--layer", type=int, default=34)
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--out_dir", type=str, required=True)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()

    tok = AutoTokenizer.from_pretrained(args.model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    print(f"Loading {args.model_name} for Exp 10 (L={args.layer})...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(args.model_name, torch_dtype=torch.bfloat16).to(device).eval()

    present = sorted(ECM12_ANGLES.keys(), key=lambda l: ECM12_ANGLES[l])
    E = len(present)
    l2i = {l: i for i, l in enumerate(present)}
    token_ids = [tok.encode(" " + l, add_special_tokens=False)[0] for l in present]

    # Build ECM distance matrices
    cd_mat = np.zeros((E, E)); ang_mat = np.zeros((E, E))
    for i, li in enumerate(present):
        for j, lj in enumerate(present):
            ad = angle_diff_deg(ECM12_ANGLES[li], ECM12_ANGLES[lj]) / 30.0
            ang_mat[i, j] = ad
            cd_mat[i, j] = polarity_dist(ECM12_POLARITY[li], ECM12_POLARITY[lj]) + ad
    off_mask = ~np.eye(E, dtype=bool)
    iu_off = np.triu_indices(E, k=1)

    # 1. Extract difference-of-means steering vectors from Emolit train (150/class)
    data_root = "/mnt/sda/ubuntu/lkx/papers/paper_con5/seed_paper/EmpiricalCircumplexModel/dataset"
    tr_df = pd.read_csv(f"{data_root}/emolit_12labels_train.csv")
    te_df = pd.read_csv(f"{data_root}/emolit_12labels_test.csv")
    tr_sub = pd.concat([tr_df[tr_df["sentiment"] == l].sample(n=150, random_state=42) for l in present], ignore_index=True)
    steer_prompts = [f'Text: "{t}"\nThe primary emotion expressed in this text is' for t in tr_sub["text"].tolist()]
    H_tr = get_last_hiddens(model, tok, steer_prompts, args.layer, 64, device)
    mean_norm = float(np.mean(np.linalg.norm(H_tr, axis=1)))
    global_mu = H_tr.mean(axis=0)
    y_tr = tr_sub["sentiment"].values
    centroids = np.stack([H_tr[y_tr == l].mean(axis=0) for l in present], axis=0)  # [12, d]
    diff_vecs = centroids - global_mu[None, :]
    unit_vecs = l2_normalize(diff_vecs)

    # Neutral evaluation prompts (60 real GoEmotions neutral sentences)
    neutral_texts = []
    with open("/mnt/sda/ubuntu/lkx/papers/paper_con5/data/goemotions/test.tsv") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2 and parts[1].strip() == "27":
                txt = parts[0].strip()
                if 20 <= len(txt) <= 160:
                    neutral_texts.append(txt)
            if len(neutral_texts) >= 60:
                break
    neu_prompts = [f'Text: "{t}"\nThe primary emotion expressed in this text is' for t in neutral_texts]

    # Helper to extract BOTH raw logits (pre-softmax) and log_probs (post-softmax) under steering
    @torch.no_grad()
    def eval_logits_and_logp(prompts, steer_vec_np=None):
        block_idx = args.layer - 1
        handle = None
        if steer_vec_np is not None:
            sv = torch.tensor(steer_vec_np, dtype=torch.bfloat16, device=device)
            def hook_fn(_m, _inp, out):
                h = out[0] if isinstance(out, tuple) else out
                h = h.clone()
                h[:, -1, :] = h[:, -1, :] + sv
                return (h,) + out[1:] if isinstance(out, tuple) else h
            handle = model.model.layers[block_idx].register_forward_hook(hook_fn)
        try:
            all_logits, all_logp = [], []
            for i in range(0, len(prompts), 30):
                enc = tok(prompts[i:i + 30], padding=True, truncation=True, max_length=160, return_tensors="pt").to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    full_logits = model(**enc).logits[:, -1, :].float()
                sel_logits = full_logits[:, token_ids]
                # Center raw logits across the 12 tokens to remove global logit shift
                sel_logp = torch.log_softmax(full_logits, dim=-1)[:, token_ids]
                all_logits.append(sel_logits.cpu().numpy())
                all_logp.append(sel_logp.cpu().numpy())
            return np.concatenate(all_logits, axis=0), np.concatenate(all_logp, axis=0)
        finally:
            if handle is not None:
                handle.remove()

    # ================= PART A: ASYMMETRY DECOMPOSITION =================
    print("\n=== PART A: Causal Transfer Asymmetry Decomposition ===", flush=True)
    scale = args.beta * (mean_norm * 0.15)
    base_logits, base_logp = eval_logits_and_logp(neu_prompts, None)
    base_prior_logp = base_logp.mean(axis=0)  # [12]
    base_prior_logits = base_logits.mean(axis=0)

    T_logp = np.zeros((E, E))
    T_logit_raw = np.zeros((E, E))
    T_logit_rel12 = np.zeros((E, E))  # relative to 12-class mean logit

    for a in range(E):
        lg, lp = eval_logits_and_logp(neu_prompts, unit_vecs[a] * scale)
        T_logp[a] = (lp - base_logp).mean(axis=0)
        d_lg = (lg - base_logits).mean(axis=0)
        T_logit_raw[a] = d_lg
        T_logit_rel12[a] = d_lg - d_lg.mean()

    # Unembedding matrix rows for the 12 emotion tokens
    W_U_12 = model.lm_head.weight.detach().float()[token_ids].cpu().numpy()  # [12, d]
    W_U_norms = np.linalg.norm(W_U_12, axis=1)  # [12]
    W_U_unit = l2_normalize(W_U_12)

    # 1. Direct linear projection: v_a^T W_U[b] vs norm-equalized v_a^T (W_U[b]/||W_U[b]||)
    T_direct_raw = (unit_vecs @ W_U_12.T) * scale
    T_direct_normeq = (unit_vecs @ W_U_unit.T) * scale
    # 2. Norm-equalized downstream logit shift: T_logit_rel12[a, b] / W_U_norms[b]
    T_logit_normeq = T_logit_rel12 / (W_U_norms[None, :] / W_U_norms.mean())
    # 3. Column-z-scored (removes target-token sensitivity/prior completely!)
    T_col_centered = T_logit_rel12 - T_logit_rel12.mean(axis=0, keepdims=True)
    T_double_centered = T_logit_rel12 - T_logit_rel12.mean(axis=0, keepdims=True) - T_logit_rel12.mean(axis=1, keepdims=True) + T_logit_rel12.mean()

    def asym_metrics(M, tag):
        M_off = M * off_mask
        asym = float(np.linalg.norm(M_off - M_off.T) / max(np.linalg.norm(M_off), 1e-12))
        cd_r = float(pearsonr(cd_mat[off_mask], -M[off_mask])[0])
        sym_r = float(pearsonr(cd_mat[iu_off], -(0.5 * (M + M.T))[iu_off])[0])
        # Compute net column susceptibility vs row dominance
        row_mag = np.mean(np.abs(M_off), axis=1)
        col_mag = np.mean(np.abs(M_off), axis=0)
        # Positive-to-Negative vs Negative-to-Positive suppression asymmetry!
        pos_i = [i for i, l in enumerate(present) if ECM12_POLARITY[l] == "pos"]
        neg_i = [i for i, l in enumerate(present) if ECM12_POLARITY[l] == "neg"]
        pos_to_neg = float(np.mean(M[np.ix_(pos_i, neg_i)]))
        neg_to_pos = float(np.mean(M[np.ix_(neg_i, pos_i)]))
        print(f"  {tag:24s} | asym={asym:.3f} | CD-r={cd_r:.3f} (sym={sym_r:.3f}) | Pos->Neg={pos_to_neg:+.3f} vs Neg->Pos={neg_to_pos:+.3f}", flush=True)
        return {
            "asym": asym, "cd_r": cd_r, "sym_cd_r": sym_r,
            "pos_to_neg": pos_to_neg, "neg_to_pos": neg_to_pos,
            "row_mag": row_mag.tolist(), "col_mag": col_mag.tolist(),
        }

    asym_summary = {
        "T_logp (post-softmax)": asym_metrics(T_logp, "T_logp (post-softmax)"),
        "T_logit_raw (pre-smax)": asym_metrics(T_logit_raw, "T_logit_raw (pre-smax)"),
        "T_logit_rel12": asym_metrics(T_logit_rel12, "T_logit_rel12"),
        "T_logit_normeq": asym_metrics(T_logit_normeq, "T_logit_normeq"),
        "T_double_centered": asym_metrics(T_double_centered, "T_double_centered"),
        "T_direct_W_U_raw": asym_metrics(T_direct_raw, "T_direct_W_U_raw"),
        "T_direct_W_U_normeq": asym_metrics(T_direct_normeq, "T_direct_W_U_normeq"),
        "direct_vs_actual_r": float(pearsonr(T_direct_raw[off_mask], T_logit_rel12[off_mask])[0]),
        "col_mag_vs_WU_norm_r": float(pearsonr(np.mean(np.abs(T_logit_rel12 * off_mask), axis=0), W_U_norms)[0]),
        "col_mag_vs_base_logp_r": float(pearsonr(np.mean(np.abs(T_logit_rel12 * off_mask), axis=0), base_prior_logp)[0]),
        "W_U_norms": {l: float(W_U_norms[i]) for i, l in enumerate(present)},
        "base_prior_logp": {l: float(base_prior_logp[i]) for i, l in enumerate(present)},
    }
    print(f"  Direct W_U vs Actual L{args.layer}->L36 r = {asym_summary['direct_vs_actual_r']:.3f} | "
          f"col_mag vs ||W_U|| r = {asym_summary['col_mag_vs_WU_norm_r']:.3f} | "
          f"col_mag vs base_logP r = {asym_summary['col_mag_vs_base_logp_r']:.3f}", flush=True)

    # ================= PART B: CONTEXT-DEPENDENT STEERING VECTOR FIELDS (SVF) =================
    print("\n=== PART B: Context-Dependent Steering Vector Fields (12 Starting Emotional Contexts) ===", flush=True)
    # Take 12 real Emolit test texts per emotion (144 emotional starting contexts)
    ctx_prompts = {}
    for l in present:
        sub = te_df[te_df["sentiment"] == l].sample(n=12, random_state=42)
        ctx_prompts[l] = [f'Text: "{t}"\nThe primary emotion expressed in this text is' for t in sub["text"].tolist()]

    # B1. Compute exact local gradient vectors g_{c -> t} = E_{x in c}[ grad_{h_L} (logit_t - mean(logit_12)) ]
    # Notice: we only need grad wrt the single [B, d] hidden vector at layer L, last token! Fast & exact!
    local_grads = np.zeros((E, E, H_tr.shape[1]), dtype=np.float64)  # [src_ctx c, target t, d]
    block_idx = args.layer - 1

    # Base logits for each starting context
    ctx_base_lp = {}
    ctx_base_lg = {}
    for c_idx, c_lbl in enumerate(present):
        lg, lp = eval_logits_and_logp(ctx_prompts[c_lbl], None)
        ctx_base_lg[c_lbl] = lg
        ctx_base_lp[c_lbl] = lp

    # Compute exact local input-gradient field at layer L for each (src_ctx c, target t)
    for c_idx, c_lbl in enumerate(present):
        enc = tok(ctx_prompts[c_lbl], padding=True, truncation=True, max_length=160, return_tensors="pt").to(device)
        # Capture input to block_idx+1 (output of block_idx)
        for t_idx in range(E):
            captured = {}
            def hook_grad(_m, _inp, out):
                h = out[0] if isinstance(out, tuple) else out
                h_leaf = h.detach().clone().requires_grad_(True)
                captured["h"] = h_leaf
                return (h_leaf,) + out[1:] if isinstance(out, tuple) else h_leaf
            hnd = model.model.layers[block_idx].register_forward_hook(hook_grad)
            try:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(**enc).logits[:, -1, :].float()
                logp_t = torch.log_softmax(logits, dim=-1)[:, token_ids[t_idx]].mean()
                g = torch.autograd.grad(logp_t, captured["h"])[0][:, -1, :].mean(dim=0)  # [d]
                local_grads[c_idx, t_idx] = g.detach().float().cpu().numpy()
            finally:
                hnd.remove()

    # Measure curvature / context-dependence of the local gradient field!
    # For each target emotion t, compute pairwise cosine similarity of grad(logP(t)|h_c1) vs grad(logP(t)|h_c2) across starting contexts c1 != c2!
    grad_unit = np.zeros_like(local_grads)
    for c in range(E):
        grad_unit[c] = l2_normalize(local_grads[c])

    same_target_cos = []
    grad_vs_static_cos = []
    grad_cos_by_ctx_angle = {"adj_30_60": [], "orth_90_120": [], "opp_150_180": []}
    for t_idx in range(E):
        G_t = grad_unit[:, t_idx, :]  # [12, d]
        C_t = G_t @ G_t.T
        same_target_cos.append(float(np.mean(C_t[iu_off])))
        grad_vs_static_cos.append(float(np.mean(G_t @ unit_vecs[t_idx])))
        for c1 in range(E):
            for c2 in range(c1 + 1, E):
                ad = angle_diff_deg(ECM12_ANGLES[present[c1]], ECM12_ANGLES[present[c2]])
                if ad <= 60:
                    grad_cos_by_ctx_angle["adj_30_60"].append(float(C_t[c1, c2]))
                elif ad <= 120:
                    grad_cos_by_ctx_angle["orth_90_120"].append(float(C_t[c1, c2]))
                else:
                    grad_cos_by_ctx_angle["opp_150_180"].append(float(C_t[c1, c2]))

    # B2. Direct Steering Comparison across all 12x12 (source_ctx c -> target t) pairs:
    #   Method 1: Static Global Vector (v_t)
    #   Method 2: Local Centroid Transition (Norm(mu_t - mu_c))
    #   Method 3: Local SVF Gradient (Norm(g_{c -> t}))
    # Evaluate on target logP boost, target top-1 flip success, and backfire rate (boost < 0)!
    methods = ["static_global", "local_diff", "svf_grad"]
    svf_stats = {m: {"all": [], "adj_30_60": [], "orth_90_120": [], "opp_150_180": []} for m in methods}

    for c_idx, c_lbl in enumerate(present):
        base_lp_c = ctx_base_lp[c_lbl]  # [12, 12]
        for t_idx in range(E):
            if c_idx == t_idx:
                continue
            ad = angle_diff_deg(ECM12_ANGLES[c_lbl], ECM12_ANGLES[present[t_idx]])
            bkt = "adj_30_60" if ad <= 60 else ("orth_90_120" if ad <= 120 else "opp_150_180")
            vecs_m = {
                "static_global": unit_vecs[t_idx],
                "local_diff": l2_normalize((centroids[t_idx] - centroids[c_idx])[None, :])[0],
                "svf_grad": grad_unit[c_idx, t_idx],
            }
            for m_name, v_dir in vecs_m.items():
                _, lp_s = eval_logits_and_logp(ctx_prompts[c_lbl], v_dir * scale)
                delta_t = lp_s[:, t_idx] - base_lp_c[:, t_idx]  # [12]
                top1_flip = (np.argmax(lp_s, axis=1) == t_idx).astype(float)
                backfire = (delta_t < 0.0).astype(float)
                rec = {
                    "boost": float(np.mean(delta_t)),
                    "flip_rate": float(np.mean(top1_flip)),
                    "backfire_rate": float(np.mean(backfire)),
                }
                svf_stats[m_name]["all"].append(rec)
                svf_stats[m_name][bkt].append(rec)

    svf_agg = {}
    for m_name in methods:
        svf_agg[m_name] = {}
        for bkt in ["all", "adj_30_60", "orth_90_120", "opp_150_180"]:
            rows = svf_stats[m_name][bkt]
            svf_agg[m_name][bkt] = {
                "mean_boost": float(np.mean([r["boost"] for r in rows])),
                "flip_rate": float(np.mean([r["flip_rate"] for r in rows])),
                "backfire_rate": float(np.mean([r["backfire_rate"] for r in rows])),
            }
        a = svf_agg[m_name]
        print(
            f"  [SVF {m_name:13s}] ALL: boost={a['all']['mean_boost']:+.2f} flip={a['all']['flip_rate']:.3f} backfire={a['all']['backfire_rate']:.3f} "
            f"| ADJ: flip={a['adj_30_60']['flip_rate']:.3f} | ORTH: flip={a['orth_90_120']['flip_rate']:.3f} "
            f"| OPP(150-180): boost={a['opp_150_180']['mean_boost']:+.2f} flip={a['opp_150_180']['flip_rate']:.3f} backfire={a['opp_150_180']['backfire_rate']:.3f}",
            flush=True,
        )

    curvature_summary = {
        "mean_cross_context_grad_cos": float(np.mean(same_target_cos)),
        "mean_grad_vs_static_cos": float(np.mean(grad_vs_static_cos)),
        "grad_cos_adj_ctx": float(np.mean(grad_cos_by_ctx_angle["adj_30_60"])),
        "grad_cos_orth_ctx": float(np.mean(grad_cos_by_ctx_angle["orth_90_120"])),
        "grad_cos_opp_ctx": float(np.mean(grad_cos_by_ctx_angle["opp_150_180"])),
    }
    print(f"  [Field Curvature] cross-ctx grad cos = {curvature_summary['mean_cross_context_grad_cos']:.3f} "
          f"(adj={curvature_summary['grad_cos_adj_ctx']:.3f}, opp={curvature_summary['grad_cos_opp_ctx']:.3f}) | "
          f"grad vs static_v cos = {curvature_summary['mean_grad_vs_static_cos']:.3f}", flush=True)

    payload = {
        "model_name": args.model_name,
        "layer": args.layer,
        "beta": args.beta,
        "scale": scale,
        "label_order": present,
        "elapsed_sec": time.time() - t0,
        "asymmetry_decomposition": asym_summary,
        "T_logp": T_logp.tolist(),
        "T_logit_rel12": T_logit_rel12.tolist(),
        "T_direct_raw": T_direct_raw.tolist(),
        "field_curvature": curvature_summary,
        "svf_comparison": svf_agg,
    }
    with open(os.path.join(args.out_dir, "exp10_results.json"), "w") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved Exp 10 results to {args.out_dir} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
