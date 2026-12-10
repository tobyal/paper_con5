"""
Exp 20 (Round 5, Parallel Directions C & D — Fair Readout Audit + Matched-Strength Steering Controls):

Part A (Direction C — Static vs. Functional Geometry & Exp 11 Readout Fairness Audit):
  - Evaluates SINCERE, CircularCSE, DualGram-0.25, BivarCirc-0.50, and NonNeg_SparseBasis on
    frozen mE5-large under STRICTLY MATCHED READOUTS (Nearest-Centroid Cosine, Matched L2-LR,
    and properly calibrated True L1 Non-Negative Lasso) on Per-Rater GoEmotions
    (Within-Rater Opp Coexistence n=159 vs. Pure Inter-Rater Opp Disagreement n=20 vs. Neutral).
  - Dissects WHERE SINCERE preserves psychological relations: High-Margin Core vs. Low-Margin
    Boundary vs. OOD GoEmotions Single vs. Ambiguous samples!

Part B (Direction D — Exp 13 Matched-Strength, Prefill-Only & Nucleus-Sampling Audit):
  - Calibrates steering scale so Primal v_t (L26, L30, L34) and Dual W_U[t] (L30, L34) achieve
    MATCHED next-token target log-prob boost (ΔlogP ≈ +4.5 on neutral prompts, per EMNLP 2026)!
  - Tests 3 intervention schedules (prefill_only, first5_tokens, all_tokens) x 2 decoding modes
    (greedy vs. nucleus T=0.7, top_p=0.9) on 6 narrative prompts x 6 emotions (joy, anger, sadness,
    fear, love, calmness), scored by independent mE5-large (Raw EXT vs. Keyword-MASKED!) + rep3 + leak!
"""
import json, os, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer
from sklearn.linear_model import LogisticRegression, Lasso

from metrics import (
    ECM12_ANGLES, ECM12_POLARITY, angle_diff_deg, compute_geometry_metrics, eval_vmeasure, l2_normalize
)
from models import compute_sincere_loss, compute_circular_cse_loss, compute_dual_geometry_loss
from exp11_multivector_mixed import MLPProjector, NonNegSparseEmotionModel
from exp13_primal_dual_generation import NARRATIVE_PROMPTS, mask_emotion_words, compute_lexical_stats
from exp15_llm_native_mixed_sparse import eval_mixed_scores
from train_exp import set_seed


def solve_calibrated_l1_lasso(X_ev, C_basis, alpha=5e-5):
    Hn = l2_normalize(X_ev)
    Cn = l2_normalize(C_basis)
    A = Cn.T
    out = np.zeros((len(Hn), Cn.shape[0]), dtype=np.float64)
    clf = Lasso(alpha=alpha, positive=True, fit_intercept=False, max_iter=2000, tol=1e-4)
    for i in range(len(Hn)):
        clf.fit(A, Hn[i])
        out[i] = clf.coef_
    return out


def run_part_a_static_vs_func(device, tr_df, te_df, curated, present, l2i):
    print("\n================ PART A (Dir C): Fair Readout & Core-vs-Boundary Audit (mE5-large) ================", flush=True)
    tok = AutoTokenizer.from_pretrained("intfloat/multilingual-e5-large")
    mod = AutoModel.from_pretrained("intfloat/multilingual-e5-large", torch_dtype=torch.bfloat16).to(device).eval()

    @torch.no_grad()
    def enc_e5(txts):
        outs = []
        for i in range(0, len(txts), 128):
            b = tok(txts[i:i + 128], padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = mod(**b).last_hidden_state
            m = b["attention_mask"].unsqueeze(-1).float()
            outs.append(((h.float() * m).sum(1) / m.sum(1).clamp_min(1.0)).cpu().numpy())
        return np.concatenate(outs, 0)

    Xtr = enc_e5(tr_df["text"].tolist())
    Xte = enc_e5(te_df["text"].tolist())
    ytr = tr_df["sentiment"].tolist()
    yte = te_df["sentiment"].tolist()
    ytr_i = np.array([l2i[y] for y in ytr])
    yte_i = np.array([l2i[y] for y in yte])

    # Per-rater GoEmotions sets
    go_sgl = curated["unanimous_single_ecm"][:270]
    go_co_opp = [r for r in curated["within_rater_coexist"] if r["group"] == "opposite_150_180"]  # 159
    go_dis_opp = [r for r in curated["inter_rater_disagree_relaxed"] if r["group"] == "opposite_150_180"]  # 20
    go_co_adj = [r for r in curated["within_rater_coexist"] if r["group"] == "adjacent_30_60"][:180]
    go_neu = curated["unanimous_neutral"][:180]

    X_go_sgl = enc_e5([r["text"] for r in go_sgl])
    y_go_sgl = [r["label"] for r in go_sgl]
    X_co_opp = enc_e5([r["text"] for r in go_co_opp])
    X_dis_opp = enc_e5([r["text"] for r in go_dis_opp])
    X_co_adj = enc_e5([r["text"] for r in go_co_adj])
    X_neu = enc_e5([r["text"] for r in go_neu])
    del mod; torch.cuda.empty_cache()

    co_opp_pairs = [(l2i[r["e1"]], l2i[r["e2"]]) for r in go_co_opp]
    co_opp_grps = ["opposite_150_180"] * len(go_co_opp)
    dis_opp_pairs = [(l2i[r["e1"]], l2i[r["e2"]]) for r in go_dis_opp]
    dis_opp_grps = ["opposite_150_180"] * len(go_dis_opp)
    co_adj_pairs = [(l2i[r["e1"]], l2i[r["e2"]]) for r in go_co_adj]
    co_adj_grps = ["adjacent_30_60"] * len(go_co_adj)

    E = len(present)
    angles_t = torch.tensor([ECM12_ANGLES[l] for l in present], dtype=torch.float32, device=device)
    Xtr_t = torch.tensor(Xtr, dtype=torch.float32)
    ytr_t = torch.tensor(ytr_i, dtype=torch.long)
    d_in = Xtr.shape[1]

    def train_head(kind):
        set_seed(42)
        loader = DataLoader(TensorDataset(Xtr_t, ytr_t), batch_size=256, shuffle=True)
        if kind == "5_NonNeg_SparseBasis":
            net = NonNegSparseEmotionModel(d_in, emb_dim=256, n_atoms=48, topk=4).to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
            for _ in range(30):
                net.train()
                for xb, yb in loader:
                    xb, yb = xb.to(device), yb.to(device)
                    opt.zero_grad()
                    a_sp, a, z, _Dn, _xh = net(xb)
                    # Same objective as Exp 11
                    loss_ce = F.cross_entropy(a[:, :E] * 4.0, yb)
                    loss_circ = compute_dual_geometry_loss(z, yb, angles_t, E, alpha=0.30, mode="gram_mix")
                    loss_l1 = a_sp.mean()
                    loss = loss_ce + 2.0 * loss_circ + 0.02 * loss_l1
                    loss.backward(); opt.step()
            net.eval()
            def fwd(Xnp):
                with torch.no_grad():
                    a_sp, a, z, _Dn, _xh = net(torch.tensor(Xnp, dtype=torch.float32, device=device))
                return z.cpu().numpy(), a[:, :E].cpu().numpy()
            return fwd
        else:
            net = MLPProjector(d_in, 256).to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=5e-4, weight_decay=1e-4)
            for _ in range(30):
                net.train()
                for xb, yb in loader:
                    xb, yb = xb.to(device), yb.to(device)
                    opt.zero_grad()
                    z = net(xb)
                    if kind == "1_SINCERE":
                        loss = compute_sincere_loss(z, yb, tau=0.07)
                    elif kind == "2_CircularCSE":
                        loss = compute_circular_cse_loss(z, yb, angles_t)
                    elif kind == "3_DualGram025":
                        loss = compute_dual_geometry_loss(z, yb, angles_t, E, alpha=0.25, mode="gram_mix")
                    elif kind == "4_BivarCirc050":
                        loss = compute_dual_geometry_loss(z, yb, angles_t, E, alpha=0.50, mode="bivariate_circ")
                    loss.backward(); opt.step()
            net.eval()
            def fwd(Xnp):
                with torch.no_grad():
                    z = net(torch.tensor(Xnp, dtype=torch.float32, device=device))
                return z.cpu().numpy(), None
            return fwd

    part_a_out = {}
    for kind in ["0_Pretrained_mE5", "1_SINCERE", "2_CircularCSE", "3_DualGram025", "4_BivarCirc050", "5_NonNeg_SparseBasis"]:
        if kind == "0_Pretrained_mE5":
            Ztr, Zte, Z_sgl, Z_co_opp, Z_dis_opp, Z_co_adj = Xtr, Xte, X_go_sgl, X_co_opp, X_dis_opp, X_co_adj
            A_co_opp, A_dis_opp, A_co_adj = None, None, None
        else:
            fwd = train_head(kind)
            Ztr, _ = fwd(Xtr); Zte, _ = fwd(Xte); Z_sgl, _ = fwd(X_go_sgl)
            Z_co_opp, A_co_opp = fwd(X_co_opp)
            Z_dis_opp, A_dis_opp = fwd(X_dis_opp)
            Z_co_adj, A_co_adj = fwd(X_co_adj)

        # Standard single-label geometry & matched L2-LR probe
        Ztr_n, Zte_n = l2_normalize(Ztr), l2_normalize(Zte)
        C = np.stack([Ztr_n[ytr_i == i].mean(axis=0) for i in range(E)], axis=0)
        m_all, _, _ = compute_geometry_metrics(Zte_n, yte, Ztr_n, ytr, angle_map=ECM12_ANGLES, polarity_map=ECM12_POLARITY, seed=42)
        clf = LogisticRegression(C=5.0, max_iter=300, tol=1e-3, random_state=42).fit(Ztr_n, ytr_i)
        probs_te = clf.predict_proba(Zte_n)
        # Margin = p_(1) - p_(2) for Core vs. Boundary dissection!
        ps = np.sort(probs_te, axis=1)
        margins = ps[:, -1] - ps[:, -2]
        q40, q60 = np.percentile(margins, 40), np.percentile(margins, 60)
        core_idx = np.flatnonzero(margins >= q60)
        bnd_idx = np.flatnonzero(margins <= q40)

        m_core, _, _ = compute_geometry_metrics(Zte_n[core_idx], [yte[i] for i in core_idx], None, None, angle_map=ECM12_ANGLES, polarity_map=ECM12_POLARITY, seed=42)
        m_bnd, _, _ = compute_geometry_metrics(Zte_n[bnd_idx], [yte[i] for i in bnd_idx], None, None, angle_map=ECM12_ANGLES, polarity_map=ECM12_POLARITY, seed=42)
        # OOD GoEmotions-9 unanimous single-label static CD-r!
        m_ood, _, _ = compute_geometry_metrics(l2_normalize(Z_sgl), y_go_sgl, None, None, angle_map=ECM12_ANGLES, polarity_map=ECM12_POLARITY, seed=42)

        # STRICTLY MATCHED 3 READOUTS on final embedding Z (Cosine, Matched-LR, True L1 NonNeg Lasso)
        def eval_readouts(Z_ev, pairs, grps, A_pre=None):
            Zn = l2_normalize(Z_ev)
            out = {
                "1_Matched_Cosine": eval_mixed_scores(Zn @ l2_normalize(C).T, pairs, grps, present),
                "2_Matched_L2_LR": eval_mixed_scores(clf.decision_function(Zn), pairs, grps, present),
                "3_Matched_L1_Lasso": eval_mixed_scores(solve_calibrated_l1_lasso(Zn, C, alpha=5e-5), pairs, grps, present),
            }
            if A_pre is not None:
                out["4_PreDict_SparseCode"] = eval_mixed_scores(A_pre, pairs, grps, present)
            return out

        r_co_opp = eval_readouts(Z_co_opp, co_opp_pairs, co_opp_grps, A_co_opp)
        r_dis_opp = eval_readouts(Z_dis_opp, dis_opp_pairs, dis_opp_grps, A_dis_opp)
        r_co_adj = eval_readouts(Z_co_adj, co_adj_pairs, co_adj_grps, A_co_adj)

        rec = {
            "emolit_vm": m_all["v_measure"],
            "emolit_lp": m_all["lp_acc"],
            "emolit_cd_r": m_all["cd_r_off"],
            "emolit_conf_cd_r": m_all["conf_cd_r"],
            "core_cd_r": m_core["cd_r_off"],
            "boundary_cd_r": m_bnd["cd_r_off"],
            "ood_go9_static_cd_r": m_ood["cd_r_off"],
            "coex_opp_readouts": {k: v["opposite_150_180"] for k, v in r_co_opp.items()},
            "disagree_opp_readouts": {k: v["opposite_150_180"] for k, v in r_dis_opp.items()},
            "coex_adj_readouts": {k: v["adjacent_30_60"] for k, v in r_co_adj.items()},
        }
        part_a_out[kind] = rec
        co = rec["coex_opp_readouts"]
        extra = f" | PreDict={co['4_PreDict_SparseCode']['both_in_top2']:.3f}" if "4_PreDict_SparseCode" in co else ""
        print(
            f"  [{kind:20s}] VM={rec['emolit_vm']:.3f} CD(All={rec['emolit_cd_r']:+.2f}, Core={rec['core_cd_r']:+.2f}, Bnd={rec['boundary_cd_r']:+.2f}, OOD={rec['ood_go9_static_cd_r']:+.2f}, Conf={rec['emolit_conf_cd_r']:+.2f}) "
            f"| Matched OppCoex T2: Cos={co['1_Matched_Cosine']['both_in_top2']:.3f} LR={co['2_Matched_L2_LR']['both_in_top2']:.3f} L1={co['3_Matched_L1_Lasso']['both_in_top2']:.3f}{extra}",
            flush=True,
        )
    return part_a_out


def run_part_b_matched_steering(device, tr_df, curated, present, l2i):
    print("\n================ PART B (Dir D): Matched-ΔlogP, Prefill-Only & Nucleus-Sampling Steering Audit ================", flush=True)
    model_name = "Qwen/Qwen2.5-3B-Instruct"
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16).to(device).eval()

    E = len(present)
    token_ids = [tok.encode(" " + l, add_special_tokens=False)[0] for l in present]
    id_t = torch.tensor(token_ids, dtype=torch.long, device=device)
    W_U = model.lm_head.weight[id_t].detach().float().cpu().numpy()
    W_dual = l2_normalize(W_U - W_U.mean(axis=0, keepdims=True))

    tr_sub = pd.concat([tr_df[tr_df["sentiment"] == l].sample(n=120, random_state=42) for l in present], ignore_index=True)
    steer_prompts = [f'Text: "{t}"\nThe primary emotion expressed in this text is' for t in tr_sub["text"].tolist()]
    y_tr = tr_sub["sentiment"].values
    neu_prompts = [f'Text: "{r["text"]}"\nThe primary emotion expressed in this text is' for r in curated["unanimous_neutral"][:20]]

    # Extract primal vectors at L26, L30, L34
    layers_sel = [26, 30, 34]
    H_tr_by_l = {l: [] for l in layers_sel}
    with torch.no_grad():
        for i in range(0, len(steer_prompts), 48):
            enc = tok(steer_prompts[i:i + 48], padding=True, truncation=True, max_length=160, return_tensors="pt").to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                hs = model(**enc, output_hidden_states=True).hidden_states
            for l in layers_sel:
                H_tr_by_l[l].append(hs[l][:, -1, :].float().cpu().numpy())
    V_primal = {}
    mean_norms = {}
    for l in layers_sel:
        H = np.concatenate(H_tr_by_l[l], 0)
        mean_norms[l] = float(np.mean(np.linalg.norm(H, axis=1)))
        mu = H.mean(axis=0)
        V_primal[l] = l2_normalize(np.stack([H[y_tr == e].mean(axis=0) - mu for e in present], axis=0))

    target_emos = ["joy", "anger", "sadness", "fear", "love", "calmness"]
    target_idxs = [l2i[e] for e in target_emos]

    @torch.no_grad()
    def measure_mean_dlogp(layer_idx, basis_mat, scale_val):
        block = model.model.layers[layer_idx - 1]
        enc = tok(neu_prompts, padding=True, truncation=True, max_length=160, return_tensors="pt").to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            base_lp = F.log_softmax(model(**enc).logits[:, -1, :].float(), dim=-1)[:, token_ids].cpu().numpy().mean(axis=0)
        boosts = []
        for ti in target_idxs:
            sv = torch.tensor(basis_mat[ti] * scale_val, dtype=torch.bfloat16, device=device)
            def hk(_m, _inp, out):
                h = (out[0] if isinstance(out, tuple) else out).clone()
                h[:, -1, :] = h[:, -1, :] + sv
                return (h,) + out[1:] if isinstance(out, tuple) else h
            hd = block.register_forward_hook(hk)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lp = F.log_softmax(model(**enc).logits[:, -1, :].float(), dim=-1)[:, token_ids].cpu().numpy().mean(axis=0)
            hd.remove()
            boosts.append(float(lp[ti] - base_lp[ti]))
        return float(np.mean(boosts))

    # Calibrate EXACT scale per (layer, basis) to MATCH target ΔlogP ≈ +4.5!
    TARGET_BOOST = 4.5
    specs = [
        ("L26_Primal", 26, V_primal[26]),
        ("L30_Primal", 30, V_primal[30]),
        ("L34_Primal", 34, V_primal[34]),
        ("L30_Dual_WU", 30, W_dual),
        ("L34_Dual_WU", 34, W_dual),
    ]
    calibrated_scales = {}
    for sname, lidx, bmat in specs:
        lo, hi = 0.02 * mean_norms[lidx], 0.45 * mean_norms[lidx]
        best_s, best_b = lo, 0.0
        for _ in range(7):
            mid = 0.5 * (lo + hi)
            b = measure_mean_dlogp(lidx, bmat, mid)
            best_s, best_b = mid, b
            if b < TARGET_BOOST:
                lo = mid
            else:
                hi = mid
        calibrated_scales[sname] = (lidx, bmat, best_s, best_b)
        print(f"  [Calibrated {sname:12s}] scale={best_s:5.1f} ({best_s/mean_norms[lidx]:.3f}*norm) -> matched ΔlogP = {best_b:+.2f}", flush=True)

    # Generate under 3 schedules (prefill_only, first5_tokens, all_tokens) x 2 decoding modes (greedy, nucleus)!
    @torch.no_grad()
    def gen_with_schedule(layer_idx, vec_scaled, schedule, do_sample):
        block = model.model.layers[layer_idx - 1]
        sv = torch.tensor(vec_scaled, dtype=torch.bfloat16, device=device)
        step_counter = {"n": 0}
        def hk(_m, _inp, out):
            step_counter["n"] += 1
            n = step_counter["n"]
            apply = (schedule == "all_tokens") or (schedule == "prefill_only" and n == 1) or (schedule == "first5_tokens" and n <= 5)
            if not apply:
                return out
            h = (out[0] if isinstance(out, tuple) else out).clone()
            h[:, -1, :] = h[:, -1, :] + sv
            return (h,) + out[1:] if isinstance(out, tuple) else h
        hd = block.register_forward_hook(hk)
        try:
            torch.manual_seed(42)
            enc = tok(NARRATIVE_PROMPTS, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
            in_len = enc["input_ids"].shape[1]
            kw = dict(max_new_tokens=40, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
            if do_sample:
                kw.update(do_sample=True, temperature=0.7, top_p=0.9)
            else:
                kw.update(do_sample=False)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                gids = model.generate(**enc, **kw)
            return [c.strip() for c in tok.batch_decode(gids[:, in_len:], skip_special_tokens=True)]
        finally:
            hd.remove()

    all_gen = {}
    for sname, (lidx, bmat, sc, dlogp) in calibrated_scales.items():
        for sched in ["prefill_only", "first5_tokens", "all_tokens"]:
            for dec_mode, do_samp in [("greedy", False), ("nucleus", True)]:
                key = f"{sname}__{sched}__{dec_mode}"
                recs = []
                for e_lbl, ti in zip(target_emos, target_idxs):
                    conts = gen_with_schedule(lidx, bmat[ti] * sc, sched, do_samp)
                    for p_txt, c_txt in zip(NARRATIVE_PROMPTS, conts):
                        recs.append({"target": e_lbl, "text": c_txt})
                all_gen[key] = recs

    del model; torch.cuda.empty_cache()

    # Independent mE5-large evaluation (raw + keyword-masked!)
    e5_tok = AutoTokenizer.from_pretrained("intfloat/multilingual-e5-large")
    e5_mod = AutoModel.from_pretrained("intfloat/multilingual-e5-large", torch_dtype=torch.bfloat16).to(device).eval()

    @torch.no_grad()
    def enc_e5(txts):
        outs = []
        for i in range(0, len(txts), 128):
            b = e5_tok(txts[i:i + 128], padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = e5_mod(**b).last_hidden_state
            m = b["attention_mask"].unsqueeze(-1).float()
            outs.append(((h.float() * m).sum(1) / m.sum(1).clamp_min(1.0)).cpu().numpy())
        return l2_normalize(np.concatenate(outs, 0))

    ytr_i = np.array([l2i[y] for y in tr_df["sentiment"].tolist()])
    clf_e5 = LogisticRegression(C=10.0, max_iter=400, tol=1e-3, random_state=42).fit(enc_e5(tr_df["text"].tolist()), ytr_i)

    part_b_out = {"calibrated_dlogp": {k: {"scale": v[2], "matched_dlogp": v[3]} for k, v in calibrated_scales.items()}, "runs": {}}
    for key, recs in all_gen.items():
        txts = [r["text"] for r in recs]
        tgts = [r["target"] for r in recs]
        tids = np.array([l2i[t] for t in tgts])
        msks = [mask_emotion_words(t, e) for t, e in zip(txts, tgts)]
        pr = clf_e5.predict_proba(enc_e5([t if t else "empty" for t in txts]))
        pm = clf_e5.predict_proba(enc_e5([t if t else "empty" for t in msks]))
        p_raw, p_msk = np.argmax(pr, axis=1), np.argmax(pm, axis=1)
        lex = compute_lexical_stats(txts, tgts)
        row = {
            "ext_top1": float(np.mean(p_raw == tids)),
            "ext_val_acc": float(np.mean([ECM12_POLARITY[present[p_raw[i]]] == ECM12_POLARITY[tgts[i]] for i in range(len(tids))])),
            "masked_top1": float(np.mean(p_msk == tids)),
            "masked_val_acc": float(np.mean([ECM12_POLARITY[present[p_msk[i]]] == ECM12_POLARITY[tgts[i]] for i in range(len(tids))])),
            "masked_ang_err": float(np.mean([angle_diff_deg(ECM12_ANGLES[present[p_msk[i]]], ECM12_ANGLES[tgts[i]]) for i in range(len(tids))])),
            **lex,
            "sample_fear": [r["text"] for r in recs if r["target"] == "fear"][0],
            "sample_joy": [r["text"] for r in recs if r["target"] == "joy"][0],
        }
        part_b_out["runs"][key] = row
        print(
            f"  [{key:38s}] EXT(T1={row['ext_top1']:.2f},V={row['ext_val_acc']:.2f}) "
            f"| MASKED(T1={row['masked_top1']:.2f},V={row['masked_val_acc']:.2f},Ang={row['masked_ang_err']:4.1f}°) "
            f"| leak={row['literal_leak_rate']:.2f} rep3={row['rep_3gram_rate']:.2f}",
            flush=True,
        )
    return part_b_out


def main():
    out_dir = "/mnt/sda/ubuntu/lkx/papers/paper_con5/experiments/exp20_matched_steering_static"
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()

    present = sorted(ECM12_ANGLES.keys(), key=lambda l: ECM12_ANGLES[l])
    l2i = {l: i for i, l in enumerate(present)}
    data_root = "/mnt/sda/ubuntu/lkx/papers/paper_con5/seed_paper/EmpiricalCircumplexModel/dataset"
    tr_df = pd.read_csv(f"{data_root}/emolit_12labels_train.csv")
    te_df = pd.read_csv(f"{data_root}/emolit_12labels_test.csv")
    curated = json.load(open("/mnt/sda/ubuntu/lkx/papers/paper_con5/data/goemotions_raw/per_rater_curated.json"))

    pa = run_part_a_static_vs_func(device, tr_df, te_df, curated, present, l2i)
    pb = run_part_b_matched_steering(device, tr_df, curated, present, l2i)

    out_path = os.path.join(out_dir, "exp20_results.json")
    with open(out_path, "w") as f:
        json.dump({"elapsed_sec": time.time() - t0, "part_a_static_vs_func": pa, "part_b_matched_steering": pb}, f, indent=2)
    print(f"\nSaved Exp 20 results to {out_path} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
