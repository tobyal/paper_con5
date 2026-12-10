"""
Exp 15 (Round 4, Direction 3):
Native Mixed-Emotion Geometry & Non-Negative Sparse Superposition Inside Pretrained LLMs
(Qwen2.5-3B-Instruct, Qwen2.5-3B Base, SmolLM2-1.7B-Instruct).

Tests how natural pretrained LLMs represent real human dual-emotion texts (420 GoEmotions
ECM-12 mixed pairs: 318 Adj, 60 Orth, 42 Opp) and 36 controlled two-clause dual-emotion texts:
  Part A: Antipodal Norm Cancellation in 2D Circumplex Plane (P_2 h) vs Orthogonal Residual (P_perp h).
  Part B: 7 Zero-Shot / Single-Label-Only Decoders on identical frozen LLM residual states:
          (1) 2D_Circumplex_Cos, (2) FullD_Centroid_Cos, (3) Orth_Residual_Cos,
          (4) Linear_Probe_LR, (5) NonNeg_Sparse_NNLS (zero-parameter non-negative decomposition
          onto natural centroids C: min_{a>=0} ||h - C^T a||^2 + lam||a||_1),
          (6) NonNeg_Sparse_SAE (lightweight non-negative sparse encoder trained on single-label only),
          (7) Native_Logit_Readout (the LLM's own W_U next-token log-probabilities!).
  Part C: Layer-wise trajectory (L12..L36 on Qwen2.5-3B-Instruct) of 2D cancellation vs NNLS/W_U recovery.
  Part D: Token-position trajectory on 36 controlled two-clause mixed sentences
          (End of Clause 1 -> End of Clause 2 -> Prompt Final Token).
"""
import json, os, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from scipy.optimize import nnls

from metrics import ECM12_ANGLES, ECM12_POLARITY, angle_diff_deg, l2_normalize
from exp07_mixed_emotions import load_multilabel_goemotions
from exp10_asymmetry_and_svf import get_last_hiddens

# 36 controlled two-clause mixed-emotion sentences (12 Adjacent, 12 Orthogonal, 12 Opposite)
# Format: (clause1, clause2, emo1, emo2, group)
CONTROLLED_MIXED = [
    # 12 Opposite (150-180 deg)
    ("I felt overwhelming joy hearing my sister won the scholarship", "yet deep sadness realizing she was moving across the ocean", "joy", "sadness", "opposite_150_180"),
    ("Seeing my childhood home again filled me with warm love", "while sudden anger flared at how badly it had been neglected", "love", "anger", "opposite_150_180"),
    ("Walking through the quiet pine forest brought gentle calmness", "even as sharp fear crept in when the trail vanished at dusk", "calmness", "fear", "opposite_150_180"),
    ("I breathed a huge sigh of relief when the verdict was read", "though intense disgust lingered over the corruption revealed", "relief", "disgust", "opposite_150_180"),
    ("The opening keynote sparked real excitement for the project", "but numbing boredom took over during the endless spreadsheets", "excitement", "boredom", "opposite_150_180"),
    ("I had complete trust in my mentor's engineering advice", "yet cold fear gripped me as we tested the prototype live", "trust", "fear", "opposite_150_180"),
    ("Holding my newborn niece brought pure joy to my heart", "mixed with quiet sadness thinking of the grandfather she never met", "joy", "sadness", "opposite_150_180"),
    ("The reunion dinner radiated genuine love among old friends", "until bitter anger erupted over an unresolved family betrayal", "love", "anger", "opposite_150_180"),
    ("The steady rhythm of ocean waves gave me deep calmness", "despite lingering disgust at the plastic littering the shoreline", "calmness", "disgust", "opposite_150_180"),
    ("Learning the wildfire had spared our town brought immense relief", "alongside heavy anger that the warnings had arrived so late", "relief", "anger", "opposite_150_180"),
    ("Unpacking the new telescope filled me with eager excitement", "only for heavy sadness to settle in under the overcast sky", "excitement", "sadness", "opposite_150_180"),
    ("I felt deep trust listening to the doctor's honest explanation", "yet raw disgust at how the insurance company had stalled care", "trust", "disgust", "opposite_150_180"),
    # 12 Orthogonal (90-120 deg)
    ("Receiving the unexpected promotion sparked pure joy", "and genuine surprise because I had not even applied", "joy", "surprise", "orthogonal_90_120"),
    ("Watching the reckless driver narrowly miss us triggered sharp anger", "followed by lingering sadness over how careless people have become", "anger", "sadness", "orthogonal_90_120"),
    ("The museum's sudden blackout caused an immediate jolt of fear", "yet total boredom once we sat waiting an hour for the lights", "fear", "boredom", "orthogonal_90_120"),
    ("Stepping into the sunny botanical garden brought deep calmness", "and sudden excitement when I spotted the rare blooming orchid", "calmness", "excitement", "orthogonal_90_120"),
    ("Reading her heartfelt apology restored my quiet trust", "while leaving me in genuine surprise at her sudden candor", "trust", "surprise", "orthogonal_90_120"),
    ("Seeing the moldy kitchen made me recoil in disgust", "even though I felt mild excitement about renovating the house", "disgust", "excitement", "orthogonal_90_120"),
    ("Her thoughtful birthday gift filled me with tender love", "and utter surprise that she remembered a story from years ago", "love", "surprise", "orthogonal_90_120"),
    ("Finding the lost wallet intact gave me instant relief", "though a flash of fear remained about how close I came", "relief", "fear", "orthogonal_90_120"),
    ("Listening to the monotonous lecture induced heavy boredom", "alongside quiet anger that attendance had been made mandatory", "boredom", "anger", "orthogonal_90_120"),
    ("Finishing the marathon brought an incredible rush of joy", "and peaceful calmness as I finally sat down on the grass", "joy", "calmness", "orthogonal_90_120"),
    ("Hearing the harsh criticism left me steeped in sadness", "yet a strange flicker of surprise at how accurate one point was", "sadness", "surprise", "orthogonal_90_120"),
    ("The chef's rude outburst provoked immediate disgust", "yet quiet calmness returned once we decided to walk out", "disgust", "calmness", "orthogonal_90_120"),
    # 12 Adjacent (30-60 deg)
    ("Celebrating our anniversary filled the whole evening with love", "and radiant joy as we toasted to another decade together", "love", "joy", "adjacent_30_60"),
    ("Unwrapping the concert tickets sparked immediate joy", "and electric excitement about seeing our favorite band live", "joy", "excitement", "adjacent_30_60"),
    ("The magician's vanishing trick drew a burst of excitement", "and wide-eyed surprise from every child in the front row", "excitement", "surprise", "adjacent_30_60"),
    ("Being blamed for someone else's mistake triggered fierce anger", "and sudden fear that my position might be in jeopardy", "anger", "fear", "adjacent_30_60"),
    ("Hearing footsteps in the empty alley filled me with cold fear", "and visceral disgust when I realized I was being followed", "fear", "disgust", "adjacent_30_60"),
    ("Inspecting the filthy, abandoned apartment provoked deep disgust", "and heavy sadness for the people who had been forced to live there", "disgust", "sadness", "adjacent_30_60"),
    ("Spending a third rainy day alone indoors brought dull sadness", "and restless boredom as the afternoon dragged on endlessly", "sadness", "boredom", "adjacent_30_60"),
    ("Sitting in the quiet waiting room induced gentle boredom", "yet a surprisingly pleasant calmness away from all notifications", "boredom", "calmness", "adjacent_30_60"),
    ("Hearing the storm pass in the distance restored deep calmness", "and grateful relief that the power lines had held", "calmness", "relief", "adjacent_30_60"),
    ("Receiving the all-clear from the specialist brought huge relief", "and renewed trust in the clinic's careful team", "relief", "trust", "adjacent_30_60"),
    ("Knowing my partner always keeps every promise builds deep trust", "and enduring love that grows steadier every year", "trust", "love", "adjacent_30_60"),
    ("Discovering the secret betrayal ignited blazing anger", "and sickening disgust at how calmly they had lied", "anger", "disgust", "adjacent_30_60"),
]


def eval_mixed_scores(scores_mat, pairs_idx, groups, present):
    """scores_mat: [N, 12]. Computes Top-2, Top-3, Both-Positive, Spurious Top-1 per group."""
    out = {}
    for grp in ["adjacent_30_60", "orthogonal_90_120", "opposite_150_180"]:
        idxs = [i for i, g in enumerate(groups) if g == grp]
        if not idxs:
            continue
        t2, t3, bp, sp, mn = [], [], [], [], []
        for i in idxs:
            s = scores_mat[i]
            e1, e2 = pairs_idx[i]
            rk = np.argsort(-s)
            top2, top3 = set(rk[:2].tolist()), set(rk[:3].tolist())
            t2.append(float(e1 in top2 and e2 in top2))
            t3.append(float(e1 in top3 and e2 in top3))
            bp.append(float(s[e1] > 0.0 and s[e2] > 0.0))
            sp.append(float(int(rk[0]) not in (e1, e2)))
            mn.append(float(min(s[e1], s[e2])))
        out[grp] = {
            "n": len(idxs),
            "both_in_top2": float(np.mean(t2)),
            "both_in_top3": float(np.mean(t3)),
            "both_positive_rate": float(np.mean(bp)),
            "spurious_top1_rate": float(np.mean(sp)),
            "min_pair_score": float(np.mean(mn)),
        }
    return out


class NonNegSparseHead(nn.Module):
    """Lightweight SAE-like non-negative sparse decoder trained ONLY on single-label LLM hidden states."""
    def __init__(self, d_in, n_classes=12):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(d_in, 256),
            nn.GELU(),
            nn.LayerNorm(256),
            nn.Linear(256, n_classes),
        )
    def forward(self, x):
        return F.softplus(self.enc(x))


def fit_nonneg_sparse_head(X_tr, y_tr_idx, device, epochs=35):
    torch.manual_seed(42)
    X_t = torch.tensor(l2_normalize(X_tr), dtype=torch.float32)
    y_t = torch.tensor(y_tr_idx, dtype=torch.long)
    head = NonNegSparseHead(X_t.shape[1], 12).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
    loader = DataLoader(TensorDataset(X_t, y_t), batch_size=128, shuffle=True)
    for _ in range(epochs):
        head.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            a = head(xb)  # [B, 12] >= 0
            # BCE-like + CE + L1 sparsity so single-label activates 1 sparse non-negative atom!
            ce = F.cross_entropy(a * 4.0, yb)
            onehot = F.one_hot(yb, num_classes=12).float()
            mse_sup = F.mse_loss(a, onehot)
            l1 = a.mean()
            loss = ce + 2.0 * mse_sup + 0.05 * l1
            loss.backward(); opt.step()
    head.eval()
    return head


def solve_nnls_batch(H_eval, C_basis, l1_reg=0.05):
    """
    Zero-parameter Non-Negative Sparse Decomposition onto natural LLM centroids C_basis [12, D]:
    min_{a >= 0} ||h - C^T a||_2^2 + l1_reg * ||a||_1  (implemented via augmented NNLS).
    """
    # Normalize both H_eval and C_basis rows to unit norm so geometry is purely directional!
    Hn = l2_normalize(H_eval)
    Cn = l2_normalize(C_basis)  # [12, D]
    # Augmented system: [C^T; sqrt(l1_reg) * 1^T] a ≈ [h; 0]
    A_aug = np.vstack([Cn.T, np.full((1, Cn.shape[0]), np.sqrt(l1_reg), dtype=np.float64)])  # [D+1, 12]
    out = np.zeros((len(Hn), Cn.shape[0]), dtype=np.float64)
    for i in range(len(Hn)):
        b_aug = np.append(Hn[i], 0.0)
        coef, _ = nnls(A_aug, b_aug)
        out[i] = coef
    return out


def analyze_model(model_name, probe_layers, focus_layers, device, tr_df, te_df, dual_rows, present, l2i):
    print(f"\n==================== EXP 15: {model_name} ====================", flush=True)
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16).to(device).eval()

    E = len(present)
    token_ids = [tok.encode(" " + l, add_special_tokens=False)[0] for l in present]

    # Single-label train (150/class = 1800) + test (30/class = 360)
    tr_sub = pd.concat([tr_df[tr_df["sentiment"] == l].sample(n=150, random_state=42) for l in present], ignore_index=True)
    te_sub = pd.concat([te_df[te_df["sentiment"] == l].sample(n=30, random_state=42) for l in present], ignore_index=True)
    tr_prompts = [f'Text: "{t}"\nThe primary emotion expressed in this text is' for t in tr_sub["text"].tolist()]
    te_prompts = [f'Text: "{t}"\nThe primary emotion expressed in this text is' for t in te_sub["text"].tolist()]
    y_tr = tr_sub["sentiment"].tolist()
    y_tr_idx = np.array([l2i[y] for y in y_tr])
    y_te = te_sub["sentiment"].tolist()

    # Real GoEmotions 420 dual-emotion prompts
    go_prompts = [f'Text: "{r["text"]}"\nThe primary emotion expressed in this text is' for r in dual_rows]
    go_pairs = [(l2i[r["e1"]], l2i[r["e2"]]) for r in dual_rows]
    go_groups = [r["group"] for r in dual_rows]

    # Controlled 36 two-clause prompts
    ctrl_prompts = [f'Text: "{c1}, {c2}."\nThe primary emotion expressed in this text is' for (c1, c2, _e1, _e2, _g) in CONTROLLED_MIXED]
    ctrl_pairs = [(l2i[e1], l2i[e2]) for (_c1, _c2, e1, e2, _g) in CONTROLLED_MIXED]
    ctrl_groups = [g for (_c1, _c2, _e1, _e2, g) in CONTROLLED_MIXED]

    @torch.no_grad()
    def extract_layers_and_logits(prompts, layers_sel, bs=40):
        H_dict = {l: [] for l in layers_sel}
        lg_list = []
        for i in range(0, len(prompts), bs):
            enc = tok(prompts[i:i + bs], padding=True, truncation=True, max_length=160, return_tensors="pt").to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(**enc, output_hidden_states=True)
            for l in layers_sel:
                H_dict[l].append(out.hidden_states[l][:, -1, :].float().cpu().numpy())
            lg_list.append(F.log_softmax(out.logits[:, -1, :].float(), dim=-1)[:, token_ids].cpu().numpy())
        return {l: np.concatenate(v, 0) for l, v in H_dict.items()}, np.concatenate(lg_list, 0)

    H_tr_all, _ = extract_layers_and_logits(tr_prompts, probe_layers)
    H_te_all, lg_te = extract_layers_and_logits(te_prompts, probe_layers)
    H_go_all, lg_go = extract_layers_and_logits(go_prompts, probe_layers)
    H_ct_all, lg_ct = extract_layers_and_logits(ctrl_prompts, probe_layers)

    # ---------- PART D: Token-Position Trajectory on 36 Controlled Two-Clause Sentences ----------
    token_traj = {}
    fl_main = focus_layers[0]
    # Fit centroids & NNLS basis at fl_main from single-label train
    mu_main = H_tr_all[fl_main].mean(axis=0)
    H_tr_c_main = H_tr_all[fl_main] - mu_main
    C_main = np.stack([H_tr_c_main[y_tr_idx == i].mean(axis=0) for i in range(E)], axis=0)

    # Extract 3 positions per controlled sentence: end of clause 1, end of clause 2, final prompt token!
    # Run with right-padding / single-sequence to avoid any padding index ambiguity (only 36 sequences -> 0.5s!)
    tok_pos_vecs = {"clause1_end": [], "clause2_end": [], "prompt_final": []}
    with torch.no_grad():
        for (c1, c2, _e1, _e2, _g) in CONTROLLED_MIXED:
            prefix1 = f'Text: "{c1}'
            prefix2 = f'Text: "{c1}, {c2}."'
            full_p = f'Text: "{c1}, {c2}."\nThe primary emotion expressed in this text is'
            id1 = tok.encode(prefix1, add_special_tokens=True)
            id2 = tok.encode(prefix2, add_special_tokens=True)
            idf = tok.encode(full_p, add_special_tokens=True)
            idx1 = min(len(id1) - 1, len(idf) - 1)
            idx2 = min(len(id2) - 1, len(idf) - 1)
            inp = torch.tensor([idf], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                hs = model(inp, output_hidden_states=True).hidden_states[fl_main][0].float().cpu().numpy()
            tok_pos_vecs["clause1_end"].append(hs[idx1])
            tok_pos_vecs["clause2_end"].append(hs[idx2])
            tok_pos_vecs["prompt_final"].append(hs[-1])

    # Also fit an LR probe on H_tr_c_main for clean token-position decoding
    clf_main = LogisticRegression(C=1.0, max_iter=300, tol=1e-3, random_state=42).fit(l2_normalize(H_tr_c_main), y_tr_idx)
    for pos_name, vlist in tok_pos_vecs.items():
        V = np.stack(vlist, axis=0) - mu_main
        S_nnls = solve_nnls_batch(V, C_main, l1_reg=0.05)
        S_cos = l2_normalize(V) @ l2_normalize(C_main).T
        S_lr = clf_main.decision_function(l2_normalize(V))
        # Track e1-rank vs e2-rank (does Clause 2 overwrite Clause 1?) on Opposite pairs!
        opp_idxs = [i for i, g in enumerate(ctrl_groups) if g == "opposite_150_180"]
        e1_top1 = float(np.mean([int(np.argmax(S_nnls[i])) == ctrl_pairs[i][0] for i in opp_idxs]))
        e2_top1 = float(np.mean([int(np.argmax(S_nnls[i])) == ctrl_pairs[i][1] for i in opp_idxs]))
        e1_top2 = float(np.mean([ctrl_pairs[i][0] in np.argsort(-S_nnls[i])[:2] for i in opp_idxs]))
        e2_top2 = float(np.mean([ctrl_pairs[i][1] in np.argsort(-S_nnls[i])[:2] for i in opp_idxs]))
        token_traj[pos_name] = {
            "nnls_mixed": eval_mixed_scores(S_nnls, ctrl_pairs, ctrl_groups, present),
            "cos_mixed": eval_mixed_scores(S_cos, ctrl_pairs, ctrl_groups, present),
            "lr_mixed": eval_mixed_scores(S_lr, ctrl_pairs, ctrl_groups, present),
            "opp_e1_top1_nnls": e1_top1, "opp_e2_top1_nnls": e2_top1,
            "opp_e1_top2_nnls": e1_top2, "opp_e2_top2_nnls": e2_top2,
        }
        mo = token_traj[pos_name]["nnls_mixed"]["opposite_150_180"]
        print(f"  [TokenPos@{fl_main} {pos_name:12s}] CtrlOpp NNLS: T2={mo['both_in_top2']:.3f} T3={mo['both_in_top3']:.3f} | e1_in_T2={e1_top2:.3f}, e2_in_T2={e2_top2:.3f}", flush=True)

    del model; torch.cuda.empty_cache()

    # ---------- PART A, B, C: Layer Trajectory & 7 Decoders ----------
    layer_res = {}
    for l in probe_layers:
        mu = H_tr_all[l].mean(axis=0)
        Xtr = H_tr_all[l] - mu
        Xte = H_te_all[l] - mu
        Xgo = H_go_all[l] - mu
        Xct = H_ct_all[l] - mu
        C = np.stack([Xtr[y_tr_idx == i].mean(axis=0) for i in range(E)], axis=0)  # [12, D]

        # 2D Circumplex Subspace P_2 spanned by top-2 PCs of the 12 emotion centroids C!
        pca2 = PCA(n_components=2, random_state=42).fit(C)
        U2 = pca2.components_  # [2, D], orthonormal rows!

        def split_2d_orth(X):
            Z2 = X @ U2.T            # [N, 2]
            X_2d = Z2 @ U2           # [N, D]
            X_orth = X - X_2d        # [N, D]
            return Z2, X_orth

        Z2_te, Xo_te = split_2d_orth(Xte)
        Z2_go, Xo_go = split_2d_orth(Xgo)
        Z2_ct, Xo_ct = split_2d_orth(Xct)
        C2, Co = split_2d_orth(C)

        # Part A: Norm Cancellation Ratio (Relative to Single-Label Emolit Test!)
        n2_single = float(np.mean(np.linalg.norm(Z2_te, axis=1)))
        no_single = float(np.mean(np.linalg.norm(Xo_te, axis=1)))
        norm_ratios_go = {}
        norm_ratios_ct = {}
        for grp in ["adjacent_30_60", "orthogonal_90_120", "opposite_150_180"]:
            gi = [i for i, g in enumerate(go_groups) if g == grp]
            ci = [i for i, g in enumerate(ctrl_groups) if g == grp]
            norm_ratios_go[grp] = {
                "ratio_2d": float(np.mean(np.linalg.norm(Z2_go[gi], axis=1)) / (n2_single + 1e-12)),
                "ratio_orth": float(np.mean(np.linalg.norm(Xo_go[gi], axis=1)) / (no_single + 1e-12)),
                "frac_2d_energy": float(np.mean((np.linalg.norm(Z2_go[gi], axis=1) ** 2) / (np.linalg.norm(Xgo[gi], axis=1) ** 2 + 1e-12))),
            }
            norm_ratios_ct[grp] = {
                "ratio_2d": float(np.mean(np.linalg.norm(Z2_ct[ci], axis=1)) / (n2_single + 1e-12)),
                "ratio_orth": float(np.mean(np.linalg.norm(Xo_ct[ci], axis=1)) / (no_single + 1e-12)),
            }

        # Part B: 7 Decoders (run full 7 on focus_layers, fast 4 on other layers)
        decoders_go, decoders_ct = {}, {}
        # 1. 2D Circumplex Cosine
        S2_go = l2_normalize(Z2_go) @ l2_normalize(C2).T
        S2_ct = l2_normalize(Z2_ct) @ l2_normalize(C2).T
        decoders_go["1_2D_Circumplex_Cos"] = eval_mixed_scores(S2_go, go_pairs, go_groups, present)
        decoders_ct["1_2D_Circumplex_Cos"] = eval_mixed_scores(S2_ct, ctrl_pairs, ctrl_groups, present)

        # 2. Full-D Centroid Cosine
        Sf_go = l2_normalize(Xgo) @ l2_normalize(C).T
        Sf_ct = l2_normalize(Xct) @ l2_normalize(C).T
        decoders_go["2_FullD_Centroid_Cos"] = eval_mixed_scores(Sf_go, go_pairs, go_groups, present)
        decoders_ct["2_FullD_Centroid_Cos"] = eval_mixed_scores(Sf_ct, ctrl_pairs, ctrl_groups, present)

        # 3. Orthogonal High-D Residual Cosine (2D circle REMOVED!)
        So_go = l2_normalize(Xo_go) @ l2_normalize(Co).T
        So_ct = l2_normalize(Xo_ct) @ l2_normalize(Co).T
        decoders_go["3_Orth_Residual_Cos"] = eval_mixed_scores(So_go, go_pairs, go_groups, present)
        decoders_ct["3_Orth_Residual_Cos"] = eval_mixed_scores(So_ct, ctrl_pairs, ctrl_groups, present)

        # 5. Zero-parameter Non-Negative Sparse NNLS onto natural centroids C!
        Sn_go = solve_nnls_batch(Xgo, C, l1_reg=0.05)
        Sn_ct = solve_nnls_batch(Xct, C, l1_reg=0.05)
        decoders_go["5_NonNeg_Sparse_NNLS"] = eval_mixed_scores(Sn_go, go_pairs, go_groups, present)
        decoders_ct["5_NonNeg_Sparse_NNLS"] = eval_mixed_scores(Sn_ct, ctrl_pairs, ctrl_groups, present)

        if l in focus_layers:
            # 4. Unconstrained Linear Probe (single-label train only)
            clf = LogisticRegression(C=1.0, max_iter=300, tol=1e-3, random_state=42).fit(l2_normalize(Xtr), y_tr_idx)
            decoders_go["4_Linear_Probe_LR"] = eval_mixed_scores(clf.decision_function(l2_normalize(Xgo)), go_pairs, go_groups, present)
            decoders_ct["4_Linear_Probe_LR"] = eval_mixed_scores(clf.decision_function(l2_normalize(Xct)), ctrl_pairs, ctrl_groups, present)

            # 6. Learned Non-Negative Sparse Head (SAE-like, trained on single-label LLM hidden states only!)
            sae = fit_nonneg_sparse_head(Xtr, y_tr_idx, device, epochs=35)
            with torch.no_grad():
                A_go = sae(torch.tensor(l2_normalize(Xgo), dtype=torch.float32, device=device)).cpu().numpy()
                A_ct = sae(torch.tensor(l2_normalize(Xct), dtype=torch.float32, device=device)).cpu().numpy()
            decoders_go["6_NonNeg_Sparse_SAE"] = eval_mixed_scores(A_go, go_pairs, go_groups, present)
            decoders_ct["6_NonNeg_Sparse_SAE"] = eval_mixed_scores(A_ct, ctrl_pairs, ctrl_groups, present)

            # 7. Native LLM Logit Readout (W_U next-token log-probabilities, centered per row for both-pos)
            decoders_go["7_Native_W_U_Logits"] = eval_mixed_scores(lg_go - lg_go.mean(axis=1, keepdims=True), go_pairs, go_groups, present)
            decoders_ct["7_Native_W_U_Logits"] = eval_mixed_scores(lg_ct - lg_ct.mean(axis=1, keepdims=True), ctrl_pairs, ctrl_groups, present)

        layer_res[str(l)] = {
            "pca2_centroid_var_exp": float(np.sum(pca2.explained_variance_ratio_)),
            "norm_ratios_go": norm_ratios_go,
            "norm_ratios_ctrl": norm_ratios_ct,
            "decoders_go": decoders_go,
            "decoders_ctrl": decoders_ct,
        }

        nr_opp = norm_ratios_go["opposite_150_180"]
        nr_adj = norm_ratios_go["adjacent_30_60"]
        print(
            f"  [L{l:02d}] Norm2D(Adj={nr_adj['ratio_2d']:.2f}, Opp={nr_opp['ratio_2d']:.2f}) vs Orth(Opp={nr_opp['ratio_orth']:.2f}) "
            f"| GoOpp T2: 2D={decoders_go['1_2D_Circumplex_Cos']['opposite_150_180']['both_in_top2']:.3f} "
            f"Full={decoders_go['2_FullD_Centroid_Cos']['opposite_150_180']['both_in_top2']:.3f} "
            f"Orth={decoders_go['3_Orth_Residual_Cos']['opposite_150_180']['both_in_top2']:.3f} "
            f"NNLS={decoders_go['5_NonNeg_Sparse_NNLS']['opposite_150_180']['both_in_top2']:.3f}",
            flush=True,
        )
        if l in focus_layers:
            for dk in ["1_2D_Circumplex_Cos", "2_FullD_Centroid_Cos", "3_Orth_Residual_Cos", "4_Linear_Probe_LR", "5_NonNeg_Sparse_NNLS", "6_NonNeg_Sparse_SAE", "7_Native_W_U_Logits"]:
                g_a = decoders_go[dk]["adjacent_30_60"]
                g_o = decoders_go[dk]["orthogonal_90_120"]
                g_p = decoders_go[dk]["opposite_150_180"]
                c_p = decoders_ct[dk]["opposite_150_180"]
                print(
                    f"    [{dk:22s}] Go(AdjT2={g_a['both_in_top2']:.3f} OrthT2={g_o['both_in_top2']:.3f} OppT2={g_p['both_in_top2']:.3f} OppT3={g_p['both_in_top3']:.3f} Spur={g_p['spurious_top1_rate']:.3f}) "
                    f"| CtrlOpp(T2={c_p['both_in_top2']:.3f} T3={c_p['both_in_top3']:.3f})",
                    flush=True,
                )

    return {"model_name": model_name, "layers": layer_res, "token_trajectory": token_traj}


def main():
    out_dir = "/mnt/sda/ubuntu/lkx/papers/paper_con5/experiments/exp15_llm_native_mixed"
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()

    present = sorted(ECM12_ANGLES.keys(), key=lambda l: ECM12_ANGLES[l])
    l2i = {l: i for i, l in enumerate(present)}
    data_root = "/mnt/sda/ubuntu/lkx/papers/paper_con5/seed_paper/EmpiricalCircumplexModel/dataset"
    tr_df = pd.read_csv(f"{data_root}/emolit_12labels_train.csv")
    te_df = pd.read_csv(f"{data_root}/emolit_12labels_test.csv")
    raw_pairs = load_multilabel_goemotions("/mnt/sda/ubuntu/lkx/papers/paper_con5/data/goemotions", set(present))
    dual_rows = []
    for txt, e1, e2 in raw_pairs:
        d_ang = angle_diff_deg(ECM12_ANGLES[e1], ECM12_ANGLES[e2])
        grp = "adjacent_30_60" if d_ang <= 60.0 else ("orthogonal_90_120" if d_ang <= 120.0 else "opposite_150_180")
        dual_rows.append({"text": txt, "e1": e1, "e2": e2, "group": grp})
    print(f"Loaded {len(dual_rows)} real GoEmotions dual-emotion texts + {len(CONTROLLED_MIXED)} controlled mixed texts.", flush=True)

    results = {}
    results["qwen25_3b_inst"] = analyze_model(
        "Qwen/Qwen2.5-3B-Instruct",
        probe_layers=[12, 18, 24, 28, 30, 34, 36],
        focus_layers=[30, 34],
        device=device, tr_df=tr_df, te_df=te_df, dual_rows=dual_rows, present=present, l2i=l2i,
    )
    results["qwen25_3b_base"] = analyze_model(
        "Qwen/Qwen2.5-3B",
        probe_layers=[24, 30, 34],
        focus_layers=[30, 34],
        device=device, tr_df=tr_df, te_df=te_df, dual_rows=dual_rows, present=present, l2i=l2i,
    )
    results["smollm2_1.7b_inst"] = analyze_model(
        "HuggingFaceTB/SmolLM2-1.7B-Instruct",
        probe_layers=[16, 20, 24],
        focus_layers=[24],
        device=device, tr_df=tr_df, te_df=te_df, dual_rows=dual_rows, present=present, l2i=l2i,
    )

    out_path = os.path.join(out_dir, "exp15_llm_native_mixed_results.json")
    with open(out_path, "w") as f:
        json.dump({"elapsed_sec": time.time() - t0, "models": results}, f, indent=2)
    print(f"\nSaved Exp 15 results to {out_path} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
