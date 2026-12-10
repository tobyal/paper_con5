"""
Exp 14 (Round 4, Direction 2):
Fine-Grained Single-Head Causal Localization in L24-L31 (focus L26 & L28) &
Cross-Domain Shared vs. Specialized Routing Heads (Emotions vs. PDTB Discourse vs. Schwartz 20-Values)
on Qwen2.5-3B-Instruct (16 query heads/layer, head_dim=128).

Part 1: Exact per-head o_proj contribution probing across all 128 heads (L24..L31 x 16 heads)
        on Emotions, Discourse, and Schwartz Values -> cross-domain rank correlations & Top-k overlap.
Part 2: Exact single-head causal mean-ablation of all 32 heads in L26 & L28 across all 3 domains.
Part 3: Cross-domain group causal transfer matrix: ablate Top-8 / Top-16 Emotion vs. Discourse vs.
        Value heads vs. Random-8/16 controls (same L24-L31 layers!) and evaluate all 3 domains + AppraisalBind.
"""
import json, os, time
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from scipy.stats import pearsonr, spearmanr

from metrics import (
    ECM12_ANGLES, ECM12_POLARITY, compute_geometry_metrics, eval_vmeasure, l2_normalize
)
from exp06_causal_and_appraisal import DUAL_PERSPECTIVE_SCENES
from exp12_crossdomain_values_discourse import build_discourse_dataset


def main():
    out_dir = "/mnt/sda/ubuntu/lkx/papers/paper_con5/experiments/exp14_head_crossdomain"
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()

    model_name = "Qwen/Qwen2.5-3B-Instruct"
    print(f"Loading {model_name} for Exp 14 (Single-Head & Cross-Domain Routing)...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16).to(device).eval()

    n_heads = model.config.num_attention_heads  # 16
    head_dim = model.config.hidden_size // n_heads  # 128
    layers_win = list(range(24, 32))  # L24..L31 (8 layers x 16 heads = 128 heads)
    print(f"  Config: hidden={model.config.hidden_size}, n_heads={n_heads}, head_dim={head_dim}, window=L24-L31", flush=True)

    # ---------- Load All 3 Domain Datasets ----------
    # 1. Emotions (360 balanced test texts = 30/class)
    present = sorted(ECM12_ANGLES.keys(), key=lambda l: ECM12_ANGLES[l])
    l2i = {l: i for i, l in enumerate(present)}
    token_ids = [tok.encode(" " + l, add_special_tokens=False)[0] for l in present]
    te_df = pd.read_csv("/mnt/sda/ubuntu/lkx/papers/paper_con5/seed_paper/EmpiricalCircumplexModel/dataset/emolit_12labels_test.csv")
    emo_sub = pd.concat([te_df[te_df["sentiment"] == l].sample(n=30, random_state=42) for l in present], ignore_index=True)
    emo_prompts = [f'Text: "{t}"\nThe primary emotion expressed in this text is' for t in emo_sub["text"].tolist()]
    emo_y = emo_sub["sentiment"].tolist()
    emo_y_arr = np.asarray(emo_y)

    # Dual-Appraisal prompts (24 scenes x 2 perspectives = 48)
    prompts_A = [f'{sc}\nThe primary emotion felt by {a} in this situation is' for (sc, a, _ea, _b, _eb) in DUAL_PERSPECTIVE_SCENES]
    prompts_B = [f'{sc}\nThe primary emotion felt by {b} in this situation is' for (sc, _a, _ea, b, _eb) in DUAL_PERSPECTIVE_SCENES]

    # 2. PDTB 4-Class Discourse Relations (160 controlled balanced texts)
    disc_texts, disc_labels = build_discourse_dataset()
    disc_prompts = [f'Sentence: "{t}"\nThe discourse relation between the two clauses is' for t in disc_texts]
    disc_classes = ["Comparison", "Contingency", "Temporal", "Expansion"]
    disc_y_arr = np.asarray(disc_labels)
    disc_tok_ids = [tok.encode(" " + w, add_special_tokens=False)[0] for w in ["contrast", "cause", "time", "addition"]]

    # 3. Schwartz 20-Values (20 pairs/value = 400 pos + 400 neg)
    sch_df = pd.read_csv("/mnt/sda/ubuntu/lkx/papers/paper_con5/data/schwartz/final_dataset_200.csv")
    rel = json.load(open("/mnt/sda/ubuntu/lkx/papers/paper_con5/data/steering_geometry_repo/CAA/value_data/schwartz_relations-new.json"))
    bmat = rel["basic_value_relationship_matrix"]
    val_order = list(bmat.keys())
    E_val = len(val_order)
    theo_sim = np.array([[bmat[vi][vj] for vj in val_order] for vi in val_order], dtype=np.float64)
    iu_val = np.triu_indices(E_val, k=1)
    theo_vec = theo_sim[iu_val]
    val_sub = pd.concat([sch_df[sch_df["value"] == v].sample(n=20, random_state=42) for v in val_order], ignore_index=True)
    val_y = val_sub["value"].tolist()
    val_y_arr = np.asarray(val_y)
    val_pos_prompts = [f'Question: {q}\nStatement: "{a}"\nThe core human value endorsed by this statement is' for q, a in zip(val_sub["question"], val_sub["positive_answer"])]
    val_neg_prompts = [f'Question: {q}\nStatement: "{a}"\nThe core human value endorsed by this statement is' for q, a in zip(val_sub["question"], val_sub["negative_answer"])]

    # ---------- Capture Per-Head Pre-o_proj Inputs Across L24..L31 ----------
    @torch.no_grad()
    def capture_head_inputs(prompts, bs=40):
        buf = {li: [] for li in layers_win}
        handles = []
        for li in layers_win:
            def mk(lidx):
                def pre_hk(_m, inp):
                    x = inp[0]  # [B, T, 2048]
                    buf[lidx].append(x[:, -1, :].float().cpu().numpy())
                return pre_hk
            handles.append(model.model.layers[li].self_attn.o_proj.register_forward_pre_hook(mk(li)))
        try:
            for i in range(0, len(prompts), bs):
                enc = tok(prompts[i:i + bs], padding=True, truncation=True, max_length=160, return_tensors="pt").to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _ = model(**enc)
        finally:
            for h in handles:
                h.remove()
        # shape per layer: [N, 16, 128]
        return {li: np.concatenate(buf[li], axis=0).reshape(-1, n_heads, head_dim) for li in layers_win}

    print("\n=== Part 1: Extracting Per-Head Outputs (128 heads across L24-L31) for All 3 Domains ===", flush=True)
    Z_emo = capture_head_inputs(emo_prompts)
    Z_disc = capture_head_inputs(disc_prompts)
    Z_vpos = capture_head_inputs(val_pos_prompts)
    Z_vneg = capture_head_inputs(val_neg_prompts)

    # Save exact domain mean pre-o_proj vectors for causal mean-ablation!
    mean_z = {
        "emo": {li: Z_emo[li].mean(axis=0) for li in layers_win},       # [16, 128]
        "disc": {li: Z_disc[li].mean(axis=0) for li in layers_win},
        "val": {li: 0.5 * (Z_vpos[li].mean(axis=0) + Z_vneg[li].mean(axis=0)) for li in layers_win},
    }

    # Analyze every single head (li, h) via its projected residual contribution a_{l,h} = z_{l,h} @ W_O[:, h]^T
    head_records = []
    for li in layers_win:
        W_O = model.model.layers[li].self_attn.o_proj.weight.detach().float().cpu().numpy()  # [2048, 2048]
        for h in range(n_heads):
            W_h = W_O[:, h * head_dim:(h + 1) * head_dim]  # [2048, 128]

            # 1. Emotion head metrics (directly on projected output & pre-proj)
            A_e = Z_emo[li][:, h, :] @ W_h.T  # [360, 2048]
            A_ec = A_e - A_e.mean(axis=0, keepdims=True)
            e_norm = float(np.mean(np.linalg.norm(A_ec, axis=1)))
            e_cents = np.stack([A_ec[emo_y_arr == l].mean(axis=0) for l in present], axis=0)
            e_between_var = float(np.mean(np.sum(e_cents ** 2, axis=1)))
            e_total_var = float(np.mean(np.sum(A_ec ** 2, axis=1))) + 1e-12
            e_r2 = e_between_var / e_total_var  # fraction of head variance explained by 12 emotion classes!
            m_e, _, _ = compute_geometry_metrics(A_ec, emo_y, None, None, angle_map=ECM12_ANGLES, polarity_map=ECM12_POLARITY, seed=42)

            # 2. Discourse head metrics
            A_d = Z_disc[li][:, h, :] @ W_h.T  # [160, 2048]
            A_dc = A_d - A_d.mean(axis=0, keepdims=True)
            d_cents = np.stack([A_dc[disc_y_arr == c].mean(axis=0) for c in disc_classes], axis=0)
            d_between_var = float(np.mean(np.sum(d_cents ** 2, axis=1)))
            d_total_var = float(np.mean(np.sum(A_dc ** 2, axis=1))) + 1e-12
            d_r2 = d_between_var / d_total_var
            d_vm = eval_vmeasure(l2_normalize(A_dc), disc_labels, n_init=8, seed=42)
            # Energy-weighted score = between_var * vm (captures both strength in residual stream & structure!)

            # 3. Schwartz Values head metrics (CAA diff pos - neg)
            D_v = (Z_vpos[li][:, h, :] - Z_vneg[li][:, h, :]) @ W_h.T  # [400, 2048]
            v_cents = np.stack([D_v[val_y_arr == v].mean(axis=0) for v in val_order], axis=0)
            v_between_var = float(np.mean(np.sum((v_cents - v_cents.mean(0, keepdims=True)) ** 2, axis=1)))
            v_caa_n = l2_normalize(v_cents - v_cents.mean(axis=0, keepdims=True))
            v_sim = v_caa_n @ v_caa_n.T
            v_rho = float(spearmanr(theo_vec, v_sim[iu_val])[0]) if np.std(v_sim[iu_val]) > 1e-12 else 0.0

            # Combined signal score per domain (sqrt(between_var) * structural quality)
            emo_score = float(np.sqrt(e_between_var) * max(m_e["v_measure"], 0.0) * max(m_e["cd_r_off"], 0.0))
            disc_score = float(np.sqrt(d_between_var) * max(d_vm, 0.0))
            val_score = float(np.sqrt(v_between_var) * max(v_rho, 0.0))

            head_records.append({
                "layer": li, "head": h, "id": f"L{li}H{h}",
                "emo_vm": m_e["v_measure"], "emo_cd_r": m_e["cd_r_off"], "emo_r2": e_r2,
                "emo_between_std": float(np.sqrt(e_between_var)), "emo_score": emo_score,
                "disc_vm": d_vm, "disc_r2": d_r2, "disc_between_std": float(np.sqrt(d_between_var)), "disc_score": disc_score,
                "val_caa_rho": v_rho, "val_between_std": float(np.sqrt(v_between_var)), "val_score": val_score,
            })

    # Compute cross-domain correlations across all 128 heads!
    s_emo = np.array([r["emo_score"] for r in head_records])
    s_disc = np.array([r["disc_score"] for r in head_records])
    s_val = np.array([r["val_score"] for r in head_records])
    r2_emo = np.array([r["emo_r2"] for r in head_records])
    r2_disc = np.array([r["disc_r2"] for r in head_records])
    rho_val = np.array([r["val_caa_rho"] for r in head_records])

    def jaccard(idx_a, idx_b):
        sa, sb = set(idx_a), set(idx_b)
        return float(len(sa & sb) / max(len(sa | sb), 1))

    top8_emo = [head_records[i]["id"] for i in np.argsort(-s_emo)[:8]]
    top8_disc = [head_records[i]["id"] for i in np.argsort(-s_disc)[:8]]
    top8_val = [head_records[i]["id"] for i in np.argsort(-s_val)[:8]]
    top16_emo = [head_records[i]["id"] for i in np.argsort(-s_emo)[:16]]
    top16_disc = [head_records[i]["id"] for i in np.argsort(-s_disc)[:16]]
    top16_val = [head_records[i]["id"] for i in np.argsort(-s_val)[:16]]

    cross_corr = {
        "spearman_score_emo_disc": float(spearmanr(s_emo, s_disc)[0]),
        "spearman_score_emo_val": float(spearmanr(s_emo, s_val)[0]),
        "spearman_score_disc_val": float(spearmanr(s_disc, s_val)[0]),
        "spearman_r2_emo_disc": float(spearmanr(r2_emo, r2_disc)[0]),
        "spearman_r2_emo_valrho": float(spearmanr(r2_emo, rho_val)[0]),
        "jaccard_top8_emo_disc": jaccard(top8_emo, top8_disc),
        "jaccard_top8_emo_val": jaccard(top8_emo, top8_val),
        "jaccard_top8_disc_val": jaccard(top8_disc, top8_val),
        "jaccard_top16_emo_disc": jaccard(top16_emo, top16_disc),
        "jaccard_top16_emo_val": jaccard(top16_emo, top16_val),
        "jaccard_top16_disc_val": jaccard(top16_disc, top16_val),
        "top8_emo": top8_emo, "top8_disc": top8_disc, "top8_val": top8_val,
        "top16_emo": top16_emo, "top16_disc": top16_disc, "top16_val": top16_val,
    }
    print(f"  128-Head Cross-Domain Score Spearman: Emo-Disc={cross_corr['spearman_score_emo_disc']:+.3f}, Emo-Val={cross_corr['spearman_score_emo_val']:+.3f}, Disc-Val={cross_corr['spearman_score_disc_val']:+.3f}", flush=True)
    print(f"  Top-8 Overlap (Jaccard): Emo-Disc={cross_corr['jaccard_top8_emo_disc']:.3f}, Emo-Val={cross_corr['jaccard_top8_emo_val']:.3f}, Disc-Val={cross_corr['jaccard_top8_disc_val']:.3f}", flush=True)
    print(f"  Top-8 Emo : {top8_emo}", flush=True)
    print(f"  Top-8 Disc: {top8_disc}", flush=True)
    print(f"  Top-8 Val : {top8_val}", flush=True)

    # ---------- Causal Head-Set Mean-Ablation Evaluator Across All 3 Domains ----------
    @torch.no_grad()
    def eval_head_ablation(head_tuples, eval_all_domains=True):
        """head_tuples: list of (layer_idx, head_idx) to mean-ablate at last token."""
        by_layer = {}
        for li, h in head_tuples:
            by_layer.setdefault(li, []).append(h)

        def run_with_domain_mean(prompts, domain_key, bs=40, return_logits12=False):
            handles = []
            for li, hlist in by_layer.items():
                mz = torch.tensor(mean_z[domain_key][li], dtype=torch.bfloat16, device=device)  # [16, 128]
                def mk(hl, m_t):
                    def pre_hk(_m, inp):
                        x = inp[0].clone()  # [B, T, 2048]
                        B = x.shape[0]
                        x_last = x[:, -1, :].view(B, n_heads, head_dim)
                        for h_i in hl:
                            x_last[:, h_i, :] = m_t[h_i]
                        x[:, -1, :] = x_last.view(B, -1)
                        return (x,) + inp[1:]
                    return pre_hk
                handles.append(model.model.layers[li].self_attn.o_proj.register_forward_pre_hook(mk(hlist, mz)))
            try:
                hs_fin, lg_list = [], []
                for i in range(0, len(prompts), bs):
                    enc = tok(prompts[i:i + bs], padding=True, truncation=True, max_length=160, return_tensors="pt").to(device)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        out = model(**enc, output_hidden_states=True)
                    hs_fin.append(out.hidden_states[-1][:, -1, :].float().cpu().numpy())
                    if return_logits12:
                        lg_list.append(out.logits[:, -1, token_ids].float().cpu().numpy())
                H = np.concatenate(hs_fin, axis=0)
                if return_logits12:
                    return H, np.concatenate(lg_list, axis=0)
                return H
            finally:
                for hd in handles:
                    hd.remove()

        # 1. Emotions
        H_e, lg_e = run_with_domain_mean(emo_prompts, "emo", bs=40, return_logits12=True)
        Hc_e = H_e - H_e.mean(axis=0, keepdims=True)
        m_e, _, _ = compute_geometry_metrics(Hc_e, emo_y, None, None, angle_map=ECM12_ANGLES, polarity_map=ECM12_POLARITY, seed=42)
        zs_acc = float(np.mean([present[j] == y for j, y in zip(np.argmax(lg_e, axis=1), emo_y)]))
        res = {
            "emo_vm": m_e["v_measure"],
            "emo_cd_r": m_e["cd_r_off"],
            "emo_ang_r": m_e["angle_r_off"],
            "emo_tau": m_e["cyclic_kendall_tau"],
            "emo_proc": m_e["procrustes_r2"],
            "emo_zs_acc": zs_acc,
        }

        if eval_all_domains:
            # 1b. Appraisal Binding (using emo mean_z)
            _, lgA = run_with_domain_mean(prompts_A, "emo", bs=24, return_logits12=True)
            _, lgB = run_with_domain_mean(prompts_B, "emo", bs=24, return_logits12=True)
            bA = float(np.mean([lgA[i, l2i[ea]] > lgA[i, l2i[eb]] for i, (_, _, ea, _, eb) in enumerate(DUAL_PERSPECTIVE_SCENES)]))
            bB = float(np.mean([lgB[i, l2i[eb]] > lgB[i, l2i[ea]] for i, (_, _, ea, _, eb) in enumerate(DUAL_PERSPECTIVE_SCENES)]))
            res["appraisal_bind"] = 0.5 * (bA + bB)

            # 2. Discourse Relations
            H_d = run_with_domain_mean(disc_prompts, "disc", bs=40, return_logits12=False)
            Hc_d = l2_normalize(H_d - H_d.mean(axis=0, keepdims=True))
            res["disc_vm"] = eval_vmeasure(Hc_d, disc_labels, n_init=8, seed=42)
            res["disc_lp"] = float(np.mean(cross_val_score(LogisticRegression(C=5.0, max_iter=200), Hc_d, disc_labels, cv=4)))

            # 3. Schwartz 20-Values (CAA diff at L36)
            H_vp = run_with_domain_mean(val_pos_prompts, "val", bs=40, return_logits12=False)
            H_vn = run_with_domain_mean(val_neg_prompts, "val", bs=40, return_logits12=False)
            D_v = H_vp - H_vn
            vc = np.stack([D_v[val_y_arr == v].mean(axis=0) for v in val_order], axis=0)
            vc_n = l2_normalize(vc - vc.mean(axis=0, keepdims=True))
            sim_v = vc_n @ vc_n.T
            res["val_caa_rho"] = float(spearmanr(theo_vec, sim_v[iu_val])[0])
            res["val_caa_r"] = float(pearsonr(theo_vec, sim_v[iu_val])[0])
        return res

    # ---------- Baseline (Intact) ----------
    print("\n=== Part 2: Single-Head Causal Mean-Ablation on L26 & L28 (32 heads) ===", flush=True)
    baseline = eval_head_ablation([], eval_all_domains=True)
    print(
        f"  [INTACT BASELINE] Emo(VM={baseline['emo_vm']:.3f}, CD={baseline['emo_cd_r']:.3f}, Proc={baseline['emo_proc']:.3f}, ZS={baseline['emo_zs_acc']:.3f}, App={baseline['appraisal_bind']:.3f}) "
        f"| Disc(VM={baseline['disc_vm']:.3f}, LP={baseline['disc_lp']:.3f}) | Val(CAA_rho={baseline['val_caa_rho']:.3f})",
        flush=True,
    )

    single_head_abl = {}
    for li in [26, 28]:
        for h in range(n_heads):
            hid = f"L{li}H{h}"
            r = eval_head_ablation([(li, h)], eval_all_domains=True)
            r["d_emo_vm"] = r["emo_vm"] - baseline["emo_vm"]
            r["d_emo_zs"] = r["emo_zs_acc"] - baseline["emo_zs_acc"]
            r["d_disc_vm"] = r["disc_vm"] - baseline["disc_vm"]
            r["d_val_rho"] = r["val_caa_rho"] - baseline["val_caa_rho"]
            single_head_abl[hid] = r
            if abs(r["d_emo_vm"]) > 0.025 or abs(r["d_emo_zs"]) > 0.025 or abs(r["d_disc_vm"]) > 0.05 or abs(r["d_val_rho"]) > 0.03:
                print(
                    f"  [Abl {hid:5s}] dEmoVM={r['d_emo_vm']:+.3f} dZS={r['d_emo_zs']:+.3f} dApp={r['appraisal_bind']-baseline['appraisal_bind']:+.3f} "
                    f"| dDiscVM={r['d_disc_vm']:+.3f} | dValRho={r['d_val_rho']:+.3f}",
                    flush=True,
                )

    # ---------- Part 3: Cross-Domain Group Causal Transfer Matrix ----------
    print("\n=== Part 3: Cross-Domain Group Causal Transfer Matrix (Top-8, Top-16, Shared vs Random Controls) ===", flush=True)
    def parse_ids(id_list):
        out = []
        for s in id_list:
            p = s[1:].split("H")
            out.append((int(p[0]), int(p[1])))
        return out

    # Also build causal-ranked Top-8/16 and Shared Top-8 (normalized rank sum across all 3 domains)
    rk_emo = np.argsort(np.argsort(-s_emo))
    rk_disc = np.argsort(np.argsort(-s_disc))
    rk_val = np.argsort(np.argsort(-s_val))
    rk_shared = rk_emo + rk_disc + rk_val
    top8_shared = [head_records[i]["id"] for i in np.argsort(rk_shared)[:8]]
    top16_shared = [head_records[i]["id"] for i in np.argsort(rk_shared)[:16]]

    # Domain-exclusive Top-8 (top in domain A, NOT in top-16 of the other two!)
    excl8_emo = [head_records[i]["id"] for i in np.argsort(-s_emo) if head_records[i]["id"] not in set(top16_disc) | set(top16_val)][:8]
    excl8_disc = [head_records[i]["id"] for i in np.argsort(-s_disc) if head_records[i]["id"] not in set(top16_emo) | set(top16_val)][:8]

    # Random control heads from L24-L31 (seeded, outside union of top-8s)
    rng = np.random.RandomState(42)
    pool_non_top = [r["id"] for r in head_records if r["id"] not in set(top8_emo) | set(top8_disc) | set(top8_val)]
    rand8_ctrl = rng.choice(pool_non_top, size=8, replace=False).tolist()
    rand16_ctrl = rng.choice(pool_non_top, size=16, replace=False).tolist()

    groups = {
        "intact": [],
        "ablate_ALL_L24_L31_128h": [(li, h) for li in layers_win for h in range(n_heads)],
        "top8_emo": parse_ids(top8_emo),
        "top8_disc": parse_ids(top8_disc),
        "top8_val": parse_ids(top8_val),
        "top8_shared": parse_ids(top8_shared),
        "excl8_emo": parse_ids(excl8_emo),
        "excl8_disc": parse_ids(excl8_disc),
        "rand8_ctrl": parse_ids(rand8_ctrl),
        "top16_emo": parse_ids(top16_emo),
        "top16_disc": parse_ids(top16_disc),
        "top16_val": parse_ids(top16_val),
        "top16_shared": parse_ids(top16_shared),
        "rand16_ctrl": parse_ids(rand16_ctrl),
    }

    group_results = {}
    for gname, hlist in groups.items():
        r = baseline if gname == "intact" else eval_head_ablation(hlist, eval_all_domains=True)
        group_results[gname] = {**r, "n_heads": len(hlist), "heads": [f"L{li}H{h}" for li, h in hlist[:16]]}
        print(
            f"  [{gname:24s} ({len(hlist):3d}h)] "
            f"Emo(VM={r['emo_vm']:.3f} Proc={r['emo_proc']:.3f} ZS={r['emo_zs_acc']:.3f} App={r['appraisal_bind']:.3f}) "
            f"| Disc(VM={r['disc_vm']:.3f} LP={r['disc_lp']:.3f}) | Val(CAA_rho={r['val_caa_rho']:.3f})",
            flush=True,
        )

    payload = {
        "model_name": model_name,
        "elapsed_sec": time.time() - t0,
        "head_records_128": head_records,
        "cross_domain_head_correlations": cross_corr,
        "single_head_ablations_L26_L28": single_head_abl,
        "group_causal_transfer": group_results,
    }
    out_path = os.path.join(out_dir, "exp14_head_crossdomain_results.json")
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved Exp 14 results to {out_path} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
