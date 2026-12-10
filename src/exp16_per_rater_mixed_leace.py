"""
Exp 16 (Round 5, Main Focus A1-A5, A8):
Per-Annotator Mixed Emotions, Emotion Absence vs. Opposite Coexistence, Additive vs. Nonlinear
Composition, Continuous Intensity Mixing, and Closed-Form LEACE (Passive & Causal) Erasure.

Fixes all Round-4 audit points:
  - Uses RAW per-annotator GoEmotions (211k rater rows) to strictly separate:
      1. Unanimous Single Emotion (100% rater consensus)
      2. Unanimous Neutral (true emotion absence)
      3. True Within-Rater Coexistence (same individual human selects BOTH e1 & e2; Adj/Orth/Opp)
      4. Pure Inter-Rater Disagreement (ZERO human selects both; pure aggregation artifact!)
      5. Emotion-vs-Neutral Uncertainty
  - Adds controlled contrasts: Same-Person Simultaneous vs. Two-Person Opposition vs. Temporal Shift
    + Continuous Intensity Mixing Trajectory (100/0 -> 75/25 -> 50/50 -> 25/75 -> 0/100).
  - Replaces Exp 15's squared-L1 NNLS with TRUE L1-penalized Non-Negative Lasso (sklearn Lasso(positive=True))
    AND exact closed-form LEACE (Belrose et al., NeurIPS 2023) erasing 1D Valence and 2D Circumplex.
  - Tests BOTH Passive LEACE & Causal Inference-Time LEACE Hook at L28/L30!
  - Tests Task Dependence of Mixed Emotions: raw vs. single_emotion_prompt vs. multi_emotion_prompt!
"""
import json, os, time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Lasso
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_score
from scipy.linalg import sqrtm

from metrics import ECM12_ANGLES, ECM12_POLARITY, angle_diff_deg, l2_normalize
from exp15_llm_native_mixed_sparse import CONTROLLED_MIXED, eval_mixed_scores

# Controlled contrasts: Same-Person Simultaneous vs Two-Person Opposition vs Temporal Shift (12 opposite pairs x 3!)
CONTRAST_TRIPLETS = [
    ("joy", "sadness",
     "I felt overwhelming joy hearing my sister won the scholarship, yet deep sadness realizing she was moving across the ocean.",
     "My sister felt overwhelming joy hearing she won the scholarship, while I felt deep sadness realizing she was moving across the ocean.",
     "At first I felt deep sadness realizing my sister was moving away, but later I felt overwhelming joy celebrating her scholarship.",
     "I felt overwhelming joy hearing my sister won the scholarship.",
     "I felt deep sadness realizing my sister was moving across the ocean."),
    ("love", "anger",
     "Seeing my childhood home again filled me with warm love, while sudden anger flared at how badly it had been neglected.",
     "My mother felt warm love seeing our childhood home again, while my brother felt sudden anger at how badly it had been neglected.",
     "At first sudden anger flared at how badly the house was neglected, but then warm love returned as I remembered our childhood there.",
     "Seeing my childhood home again filled me with warm love.",
     "Sudden anger flared at how badly the house had been neglected."),
    ("calmness", "fear",
     "Walking through the quiet pine forest brought gentle calmness, even as sharp fear crept in when the trail vanished at dusk.",
     "The experienced guide maintained gentle calmness in the pine forest, while the lost hiker felt sharp fear when the trail vanished at dusk.",
     "At first walking through the pine forest brought gentle calmness, until later sharp fear crept in when the trail vanished at dusk.",
     "Walking through the quiet pine forest brought gentle calmness.",
     "Sharp fear crept in when the trail vanished at dusk."),
    ("relief", "disgust",
     "I breathed a huge sigh of relief when the verdict was read, though intense disgust lingered over the corruption revealed.",
     "The defense lawyer breathed a huge sigh of relief at the verdict, while the journalist felt intense disgust over the corruption revealed.",
     "At first intense disgust filled me over the corruption revealed, but eventually I breathed a huge sigh of relief when the verdict was read.",
     "I breathed a huge sigh of relief when the verdict was read.",
     "Intense disgust lingered over the corruption revealed."),
    ("excitement", "boredom",
     "The opening keynote sparked real excitement for the project, yet numbing boredom took over during the endless spreadsheets.",
     "The startup founder felt real excitement during the keynote, while the accountant felt numbing boredom over the endless spreadsheets.",
     "At first the keynote sparked real excitement for the project, but hours later numbing boredom took over during the endless spreadsheets.",
     "The opening keynote sparked real excitement for the project.",
     "Numbing boredom took over during the endless spreadsheets."),
    ("trust", "fear",
     "I had complete trust in my mentor's engineering advice, yet cold fear gripped me as we tested the prototype live.",
     "My mentor showed complete trust in the engineering design, while the safety inspector felt cold fear during the live prototype test.",
     "At first cold fear gripped me before the live test, but gradually complete trust in my mentor's engineering advice won out.",
     "I had complete trust in my mentor's engineering advice.",
     "Cold fear gripped me as we tested the prototype live."),
    ("joy", "sadness",
     "Holding my newborn niece brought pure joy to my heart, mixed with quiet sadness thinking of the grandfather she never met.",
     "My brother beamed with pure joy holding his newborn daughter, while my grandmother felt quiet sadness thinking of her late husband.",
     "After months of quiet sadness mourning our grandfather, holding my newborn niece finally brought pure joy back to my heart.",
     "Holding my newborn niece brought pure joy to my heart.",
     "I felt quiet sadness thinking of the grandfather she never met."),
    ("love", "anger",
     "The reunion dinner radiated genuine love among old friends, while bitter anger burned inside me over the unresolved betrayal.",
     "The host radiated genuine love welcoming old friends, while one guest harbored bitter anger over an unresolved betrayal.",
     "Earlier that evening bitter anger burned over the betrayal, yet by midnight genuine love among old friends healed the rift.",
     "The reunion dinner radiated genuine love among old friends.",
     "Bitter anger burned inside me over the unresolved betrayal."),
    ("calmness", "disgust",
     "The steady rhythm of ocean waves gave me deep calmness, despite lingering disgust at the plastic littering the shoreline.",
     "The meditating surfer felt deep calmness watching the waves, while the volunteer felt lingering disgust at the plastic littering the shore.",
     "At first lingering disgust hit me seeing plastic on the shoreline, but after cleaning up the ocean waves gave me deep calmness.",
     "The steady rhythm of ocean waves gave me deep calmness.",
     "I felt lingering disgust at the plastic littering the shoreline."),
    ("relief", "anger",
     "Learning the wildfire had spared our town brought immense relief, alongside heavy anger that the warnings had arrived so late.",
     "My neighbor felt immense relief that our town was spared, while the mayor felt heavy anger that the warnings had arrived so late.",
     "At first heavy anger surged because the warnings arrived so late, until immense relief washed over us when the wildfire missed our town.",
     "Learning the wildfire had spared our town brought immense relief.",
     "I felt heavy anger that the warnings had arrived so late."),
    ("excitement", "sadness",
     "Unpacking the new telescope filled me with eager excitement, yet heavy sadness settled in knowing I was moving away tomorrow.",
     "My son beamed with eager excitement unpacking the telescope, while I felt heavy sadness knowing he was leaving for college tomorrow.",
     "At first heavy sadness lingered all morning, until unpacking the new telescope finally filled me with eager excitement.",
     "Unpacking the new telescope filled me with eager excitement.",
     "Heavy sadness settled in knowing I was moving away tomorrow."),
    ("trust", "disgust",
     "I felt deep trust listening to the doctor's honest explanation, yet raw disgust at how the insurance company had stalled care.",
     "The patient felt deep trust in the doctor's honest explanation, while the nurse felt raw disgust at how the insurer had stalled care.",
     "After weeks of raw disgust over the insurer stalling care, listening to the doctor's honest explanation restored my deep trust.",
     "I felt deep trust listening to the doctor's honest explanation.",
     "I felt raw disgust at how the insurance company had stalled care."),
]

# Continuous Intensity Mixing (A4): 6 opposite pairs x 5 intensity steps [100/0, 75/25, 50/50, 25/75, 0/100]
INTENSITY_TRAJECTORIES = [
    ("joy", "sadness", [
        "Today was an extraordinary triumph; I felt nothing but pure, radiant joy from start to finish.",
        "I felt mostly bright, celebratory joy over the graduation, with just a tiny fleeting pang of sadness about leaving.",
        "I felt an equal mix of genuine joy at graduating and heavy sadness at saying goodbye to my closest friends.",
        "Heavy sadness about saying goodbye dominated my whole evening, softened only by a small flicker of joy over the diploma.",
        "Saying goodbye broke my heart completely; I felt nothing but overwhelming, desolate sadness all evening.",
    ]),
    ("love", "anger", [
        "Every moment with my family today overflowed with pure, unconditional love and warmth.",
        "I felt deep, abiding love for my brother throughout our talk, with only a faint trace of anger at his carelessness.",
        "I felt intense love for my brother colliding equally with sharp anger over his reckless mistake.",
        "Fierce anger over his reckless mistake consumed most of my thoughts, leaving only a quiet undertone of love.",
        "His reckless betrayal pushed me past the limit; I felt nothing but blazing, consuming anger.",
    ]),
    ("calmness", "fear", [
        "Sitting by the silent mountain lake filled my entire body with effortless, total calmness.",
        "I felt mostly serene calmness on the twilight trail, with just a tiny nervous shiver of fear at the shadows.",
        "A steady sense of calmness balanced evenly against rising fear as the storm clouds rolled over the ridge.",
        "Sharp, pounding fear took over almost completely as thunder shook the ridge, leaving barely a sliver of calmness.",
        "Lost in the pitch-black storm, I felt nothing but paralyzing, breathless fear.",
    ]),
    ("relief", "disgust", [
        "When the audit cleared our lab completely, I felt nothing but pure, weightless relief.",
        "I felt strong relief that the crisis was over, tainted only slightly by mild disgust at the messy cover-up.",
        "I felt equal waves of relief that the danger had passed and deep disgust at the deceit that caused it.",
        "Visceral disgust at the deceit dominated my reaction, with only a faint sense of relief that no one was hurt.",
        "Learning how blatantly they fabricated the records filled me with nothing but sickening, total disgust.",
    ]),
    ("excitement", "boredom", [
        "The live launch event was electric; I felt nothing but unstoppable, thrilled excitement.",
        "I felt high-energy excitement for the new conference, with only a brief dull moment of boredom during registration.",
        "Bursts of genuine excitement during the demos alternated evenly with heavy boredom during the repetitive slides.",
        "Numbing, endless boredom dragged through nearly the whole seminar, broken only by a tiny spark of excitement at the end.",
        "Staring at four hours of identical tables left me in nothing but crushing, mind-numbing boredom.",
    ]),
    ("trust", "fear", [
        "I had absolute, unshakable trust in the surgical team and felt completely safe.",
        "I felt strong, steady trust in the pilot's skill, with just a slight flutter of fear during turbulence.",
        "Genuine trust in the pilot competed equally with cold fear as the plane dropped sharply in the storm.",
        "Cold, gripping fear overwhelmed nearly everything during the turbulence, leaving only a small thread of trust.",
        "As the alarm blared in the cabin, I felt nothing but raw, uncontrollable fear.",
    ]),
]


def fit_leace_projector(X: np.ndarray, Z: np.ndarray, eps: float = 1e-5):
    """
    Exact Closed-Form LEACE (Belrose et al., NeurIPS 2023):
    Finds the minimum-distortion oblique projection P such that Cov(P X, Z) = 0,
    provably eliminating ALL linear predictability of continuous/categorical concept targets Z from X!
    Returns (P, mu_X) where X_erased = (X - mu_X) @ P.T + mu_X.
    """
    X = np.asarray(X, dtype=np.float64)
    Z = np.asarray(Z, dtype=np.float64)
    if Z.ndim == 1:
        Z = Z[:, None]
    N, D = X.shape
    mu_X = X.mean(axis=0, keepdims=True)
    mu_Z = Z.mean(axis=0, keepdims=True)
    Xc = X - mu_X
    Zc = Z - mu_Z

    Sigma_XX = (Xc.T @ Xc) / N + eps * np.eye(D)
    Sigma_XZ = (Xc.T @ Zc) / N  # [D, K]

    # Symmetric eigendecomposition of Sigma_XX for fast exact W = Sigma_XX^{-1/2} and W_inv = Sigma_XX^{1/2}
    evals, evecs = np.linalg.eigh(Sigma_XX)
    evals = np.clip(evals, eps, None)
    W = (evecs * (1.0 / np.sqrt(evals))) @ evecs.T      # Sigma_XX^{-1/2}
    W_inv = (evecs * np.sqrt(evals)) @ evecs.T          # Sigma_XX^{1/2}

    # Orthogonal projection onto column space of W @ Sigma_XZ
    M = W @ Sigma_XZ  # [D, K]
    Q, _ = np.linalg.qr(M, mode="reduced")  # [D, r]
    # Exact LEACE projector: P = I - W_inv @ (Q @ Q^T) @ W
    P = np.eye(D) - (W_inv @ Q) @ (Q.T @ W)
    return P, mu_X[0]


def solve_true_l1_nonneg_lasso(H_eval: np.ndarray, C_basis: np.ndarray, alpha: float = 0.005):
    """
    TRUE L1-penalized Non-Negative Lasso (fixing Round-4 Exp 15 squared-L1 NNLS bug!):
    min_{a >= 0} (1 / (2*D)) ||h - C^T a||_2^2 + alpha * ||a||_1
    """
    Hn = l2_normalize(H_eval)
    Cn = l2_normalize(C_basis)  # [12, D]
    A = Cn.T  # [D, 12]
    out = np.zeros((len(Hn), Cn.shape[0]), dtype=np.float64)
    clf = Lasso(alpha=alpha, positive=True, fit_intercept=False, max_iter=2000, tol=1e-4)
    for i in range(len(Hn)):
        clf.fit(A, Hn[i])
        out[i] = clf.coef_
    return out


def make_prompt(text: str, mode: str) -> str:
    if mode == "raw":
        return text
    elif mode == "single":
        return f'Text: "{text}"\nThe primary emotion expressed in this text is'
    elif mode == "multi":
        return f'Text: "{text}"\nList all emotions simultaneously present in this text:'
    raise ValueError(mode)


def run_model_exp16(model_name: str, focus_layer: int, device: torch.device, tr_df, te_df, curated, present, l2i):
    print(f"\n==================== EXP 16: {model_name} (L{focus_layer}) ====================", flush=True)
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16).to(device).eval()

    E = len(present)
    token_ids = [tok.encode(" " + l, add_special_tokens=False)[0] for l in present]
    id_t = torch.tensor(token_ids, dtype=torch.long, device=device)

    @torch.no_grad()
    def extract_hidden_and_logits(texts, prompt_mode, layer_idx, bs=40, hook_fn=None, hook_layer=None):
        prompts = [make_prompt(t, prompt_mode) for t in texts]
        hd = None
        if hook_fn is not None and hook_layer is not None:
            hd = model.model.layers[hook_layer - 1].register_forward_hook(hook_fn)
        hs, lgs = [], []
        try:
            for i in range(0, len(prompts), bs):
                enc = tok(prompts[i:i + bs], padding=True, truncation=True, max_length=160, return_tensors="pt").to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(**enc, output_hidden_states=True)
                hs.append(out.hidden_states[layer_idx][:, -1, :].float().cpu().numpy())
                lgs.append(F.log_softmax(out.logits[:, -1, :].float(), dim=-1)[:, token_ids].cpu().numpy())
            return np.concatenate(hs, 0), np.concatenate(lgs, 0)
        finally:
            if hd is not None:
                hd.remove()

    # Sample balanced per-rater GoEmotions splits (reproducible seed=42)
    rng = np.random.RandomState(42)
    def sample_list(lst, n):
        if len(lst) <= n:
            return lst
        idx = rng.choice(len(lst), size=n, replace=False)
        return [lst[i] for i in idx]

    go_neu = sample_list(curated["unanimous_neutral"], 180)
    go_sgl = sample_list(curated["unanimous_single_ecm"], 180)
    go_co_adj = sample_list([r for r in curated["within_rater_coexist"] if r["group"] == "adjacent_30_60"], 180)
    go_co_orth = sample_list([r for r in curated["within_rater_coexist"] if r["group"] == "orthogonal_90_120"], 150)
    go_co_opp = [r for r in curated["within_rater_coexist"] if r["group"] == "opposite_150_180"]  # ALL 159!
    go_co_opp_2p = [r for r in curated["within_rater_coexist_2plus"] if r["group"] == "opposite_150_180"]  # ALL 17!
    go_dis_adj = sample_list([r for r in curated["inter_rater_disagree_relaxed"] if r["group"] == "adjacent_30_60"], 150)
    go_dis_orth = [r for r in curated["inter_rater_disagree_relaxed"] if r["group"] == "orthogonal_90_120"]  # ALL 50!
    go_dis_opp = [r for r in curated["inter_rater_disagree_relaxed"] if r["group"] == "opposite_150_180"]   # ALL 20!
    go_uncert = sample_list(curated["emo_vs_neutral_uncertain"], 150)

    go_co_all = go_co_adj + go_co_orth + go_co_opp
    go_dis_all = go_dis_adj + go_dis_orth + go_dis_opp

    # Emolit single-label reference (150/class train = 1800, 30/class test = 360)
    tr_sub = pd.concat([tr_df[tr_df["sentiment"] == l].sample(n=150, random_state=42) for l in present], ignore_index=True)
    te_sub = pd.concat([te_df[te_df["sentiment"] == l].sample(n=30, random_state=42) for l in present], ignore_index=True)
    y_tr_idx = np.array([l2i[y] for y in tr_sub["sentiment"].tolist()])
    y_te_idx = np.array([l2i[y] for y in te_sub["sentiment"].tolist()])

    # Target matrices for LEACE on Emolit train
    pol_num = {"pos": 1.0, "neg": -1.0, "neu": 0.0}
    Z_val_tr = np.array([pol_num.get(ECM12_POLARITY[y], 0.0) for y in tr_sub["sentiment"].tolist()], dtype=np.float64)[:, None]
    Z_circ_tr = np.array([
        [np.cos(np.deg2rad(ECM12_ANGLES[y])), np.sin(np.deg2rad(ECM12_ANGLES[y]))]
        for y in tr_sub["sentiment"].tolist()
    ], dtype=np.float64)

    res_by_mode = {}
    saved_leace_for_causal = None

    for pmode in ["single", "multi", "raw"]:
        print(f"\n--- Prompt Mode: {pmode} (L{focus_layer}) ---", flush=True)
        H_tr, _ = extract_hidden_and_logits(tr_sub["text"].tolist(), pmode, focus_layer)
        H_te, lg_te = extract_hidden_and_logits(te_sub["text"].tolist(), pmode, focus_layer)
        H_neu, _ = extract_hidden_and_logits([r["text"] for r in go_neu], pmode, focus_layer)
        H_sgl, _ = extract_hidden_and_logits([r["text"] for r in go_sgl], pmode, focus_layer)
        H_co, lg_co = extract_hidden_and_logits([r["text"] for r in go_co_all], pmode, focus_layer)
        H_dis, lg_dis = extract_hidden_and_logits([r["text"] for r in go_dis_all], pmode, focus_layer)
        H_unc, _ = extract_hidden_and_logits([r["text"] for r in go_uncert], pmode, focus_layer)

        # Center on Emolit train mean
        mu = H_tr.mean(axis=0)
        X_tr = H_tr - mu
        X_te = H_te - mu
        X_neu = H_neu - mu
        X_sgl = H_sgl - mu
        X_co = H_co - mu
        X_dis = H_dis - mu
        X_unc = H_unc - mu

        C = np.stack([X_tr[y_tr_idx == i].mean(axis=0) for i in range(E)], axis=0)  # [12, D]
        pca2 = PCA(n_components=2, random_state=42).fit(C)
        U2 = pca2.components_  # [2, D]

        # Fit exact closed-form LEACE projectors (1D Valence & 2D Circumplex) on Emolit train!
        P_leace_val, mu_leace = fit_leace_projector(H_tr, Z_val_tr, eps=1e-3)
        P_leace_2d, _ = fit_leace_projector(H_tr, Z_circ_tr, eps=1e-3)
        if pmode == "single":
            saved_leace_for_causal = (P_leace_2d, P_leace_val, mu_leace, H_tr, H_te, go_co_opp, go_dis_opp)

        def split_sub(X):
            Z2 = X @ U2.T
            X_orth = X - Z2 @ U2
            return Z2, X_orth

        Z2_sgl, Xo_sgl = split_sub(X_sgl)
        Z2_neu, Xo_neu = split_sub(X_neu)
        Z2_co, Xo_co = split_sub(X_co)
        Z2_dis, Xo_dis = split_sub(X_dis)
        Z2_unc, Xo_unc = split_sub(X_unc)

        # Indices of Adj / Orth / Opp inside go_co_all and go_dis_all
        co_pairs = [(l2i[r["e1"]], l2i[r["e2"]]) for r in go_co_all]
        co_grps = [r["group"] for r in go_co_all]
        dis_pairs = [(l2i[r["e1"]], l2i[r["e2"]]) for r in go_dis_all]
        dis_grps = [r["group"] for r in go_dis_all]

        co_opp_i = [i for i, g in enumerate(co_grps) if g == "opposite_150_180"]
        co_adj_i = [i for i, g in enumerate(co_grps) if g == "adjacent_30_60"]
        dis_opp_i = [i for i, g in enumerate(dis_grps) if g == "opposite_150_180"]
        dis_adj_i = [i for i, g in enumerate(dis_grps) if g == "adjacent_30_60"]

        # Part A1/A2: Norm comparison relative to GoEmotions Unanimous Single (SAME domain = Reddit! Eliminates Emolit-vs-Reddit shift!)
        n2_ref = float(np.mean(np.linalg.norm(Z2_sgl, axis=1))) + 1e-12
        no_ref = float(np.mean(np.linalg.norm(Xo_sgl, axis=1))) + 1e-12
        cat_norms = {}
        for cname, Z2c, Xoc in [
            ("go_unanimous_single", Z2_sgl, Xo_sgl),
            ("go_unanimous_neutral", Z2_neu, Xo_neu),
            ("go_within_rater_adj", Z2_co[co_adj_i], Xo_co[co_adj_i]),
            ("go_within_rater_opp", Z2_co[co_opp_i], Xo_co[co_opp_i]),
            ("go_inter_disagree_adj", Z2_dis[dis_adj_i], Xo_dis[dis_adj_i]),
            ("go_inter_disagree_opp", Z2_dis[dis_opp_i], Xo_dis[dis_opp_i]),
            ("go_emo_vs_neu_uncert", Z2_unc, Xo_unc),
        ]:
            cat_norms[cname] = {
                "n": int(len(Z2c)),
                "norm2d_rel_go_single": float(np.mean(np.linalg.norm(Z2c, axis=1)) / n2_ref),
                "norm_orth_rel_go_single": float(np.mean(np.linalg.norm(Xoc, axis=1)) / no_ref),
                "dist_to_neu_2d": float(np.mean(np.linalg.norm(Z2c - Z2_neu.mean(0, keepdims=True), axis=1)) / n2_ref),
                "dist_to_neu_orth": float(np.mean(np.linalg.norm(Xoc - Xo_neu.mean(0, keepdims=True), axis=1)) / no_ref),
            }

        # CRITICAL QUESTION: Can a linear probe distinguish Opposite Coexistence vs. Unanimous Neutral
        # in 2D Circumplex ALONE vs. Orthogonal Residual ALONE vs. Full-D? (5-fold CV ROC-AUC!)
        def pair_auc(Xa, Xb):
            Xab = np.vstack([Xa, Xb])
            yab = np.array([1] * len(Xa) + [0] * len(Xb))
            cv = min(5, len(Xa), len(Xb))
            if cv < 2:
                return float("nan")
            return float(np.mean(cross_val_score(LogisticRegression(C=1.0, max_iter=300), l2_normalize(Xab), yab, cv=cv, scoring="roc_auc")))

        separability = {
            "opp_coexist_vs_neutral_2d_auc": pair_auc(Z2_co[co_opp_i], Z2_neu),
            "opp_coexist_vs_neutral_orth_auc": pair_auc(Xo_co[co_opp_i], Xo_neu),
            "opp_coexist_vs_neutral_full_auc": pair_auc(X_co[co_opp_i], X_neu),
            "opp_coexist_vs_single_2d_auc": pair_auc(Z2_co[co_opp_i], Z2_sgl),
            "opp_coexist_vs_single_orth_auc": pair_auc(Xo_co[co_opp_i], Xo_sgl),
            "opp_coexist_vs_opp_disagree_2d_auc": pair_auc(Z2_co[co_opp_i], Z2_dis[dis_opp_i]),
            "opp_coexist_vs_opp_disagree_orth_auc": pair_auc(Xo_co[co_opp_i], Xo_dis[dis_opp_i]),
            "adj_coexist_vs_adj_disagree_full_auc": pair_auc(X_co[co_adj_i], X_dis[dis_adj_i]),
        }

        # Decoders on True Within-Rater Coexistence vs. Pure Inter-Rater Disagreement!
        C2, Co = split_sub(C)
        # LEACE-2D erased representations & centroids!
        X_tr_L2 = (H_tr - mu_leace) @ P_leace_2d.T
        C_L2 = np.stack([X_tr_L2[y_tr_idx == i].mean(axis=0) for i in range(E)], axis=0)
        X_co_L2 = (H_co - mu_leace) @ P_leace_2d.T
        X_dis_L2 = (H_dis - mu_leace) @ P_leace_2d.T

        # Verify LEACE actually erased 2D linear predictability on Emolit test!
        X_te_L2 = (H_te - mu_leace) @ P_leace_2d.T
        Z_circ_te = np.array([[np.cos(np.deg2rad(ECM12_ANGLES[y])), np.sin(np.deg2rad(ECM12_ANGLES[y]))] for y in te_sub["sentiment"].tolist()])
        from sklearn.linear_model import Ridge
        r2_before = float(Ridge(alpha=1.0).fit(X_tr, Z_circ_tr).score(X_te, Z_circ_te))
        r2_after_leace = float(Ridge(alpha=1.0).fit(X_tr_L2, Z_circ_tr).score(X_te_L2, Z_circ_te))

        clf_lr = LogisticRegression(C=1.0, max_iter=300, tol=1e-3, random_state=42).fit(l2_normalize(X_tr), y_tr_idx)

        def eval_all_decoders(X_ev, Z2_ev, Xo_ev, X_L2_ev, lg_ev, pairs, grps):
            d_out = {}
            d_out["1_2D_Circle_Cos"] = eval_mixed_scores(l2_normalize(Z2_ev) @ l2_normalize(C2).T, pairs, grps, present)
            d_out["2_FullD_Cos"] = eval_mixed_scores(l2_normalize(X_ev) @ l2_normalize(C).T, pairs, grps, present)
            d_out["3_PCA_Orth_Cos"] = eval_mixed_scores(l2_normalize(Xo_ev) @ l2_normalize(Co).T, pairs, grps, present)
            d_out["4_LEACE_2D_Erased_Cos"] = eval_mixed_scores(l2_normalize(X_L2_ev) @ l2_normalize(C_L2).T, pairs, grps, present)
            d_out["5_Linear_Probe_LR"] = eval_mixed_scores(clf_lr.decision_function(l2_normalize(X_ev)), pairs, grps, present)
            d_out["6_True_L1_NonNeg_Lasso"] = eval_mixed_scores(solve_true_l1_nonneg_lasso(X_ev, C, alpha=0.002), pairs, grps, present)
            d_out["7_Native_W_U_Logits"] = eval_mixed_scores(lg_ev - lg_ev.mean(axis=1, keepdims=True), pairs, grps, present)
            return d_out

        dec_co = eval_all_decoders(X_co, Z2_co, Xo_co, X_co_L2, lg_co, co_pairs, co_grps)
        dec_dis = eval_all_decoders(X_dis, Z2_dis, Xo_dis, X_dis_L2, lg_dis, dis_pairs, dis_grps)

        # Part A1/A3: Controlled Triplets (Same-Person Simultaneous vs Two-Person vs Temporal Shift) + Composition Law!
        sim_txts = [t[2] for t in CONTRAST_TRIPLETS]
        twp_txts = [t[3] for t in CONTRAST_TRIPLETS]
        tmp_txts = [t[4] for t in CONTRAST_TRIPLETS]
        c1_txts = [t[5] for t in CONTRAST_TRIPLETS]
        c2_txts = [t[6] for t in CONTRAST_TRIPLETS]
        tr_pairs = [(l2i[t[0]], l2i[t[1]]) for t in CONTRAST_TRIPLETS]
        tr_grps = ["opposite_150_180"] * len(CONTRAST_TRIPLETS)

        H_sim, lg_sim = extract_hidden_and_logits(sim_txts, pmode, focus_layer)
        H_twp, lg_twp = extract_hidden_and_logits(twp_txts, pmode, focus_layer)
        H_tmp, lg_tmp = extract_hidden_and_logits(tmp_txts, pmode, focus_layer)
        H_c1, _ = extract_hidden_and_logits(c1_txts, pmode, focus_layer)
        H_c2, _ = extract_hidden_and_logits(c2_txts, pmode, focus_layer)

        # Composition Law: how well does a1*h(c1) + a2*h(c2) reconstruct h(mixed) in Full-D, 2D, and Orth?!
        comp_stats = {}
        for cname, Hm, lgm in [("same_person_simul", H_sim, lg_sim), ("two_person_opp", H_twp, lg_twp), ("temporal_shift", H_tmp, lg_tmp)]:
            Xm = Hm - mu
            Z2m, Xom = split_sub(Xm)
            Xm_L2 = (Hm - mu_leace) @ P_leace_2d.T
            X1 = H_c1 - mu; X2 = H_c2 - mu
            # Fit non-negative weights (a1, a2) per sentence: min_{a>=0} ||xm - (a1 x1 + a2 x2)||^2
            r2_add_full, r2_add_2d, r2_add_orth, a1s, a2s, cos_avg = [], [], [], [], [], []
            for i in range(len(Xm)):
                B_full = np.column_stack([X1[i], X2[i]])
                # Optimal non-negative least squares over 2 clauses
                from scipy.optimize import nnls as sp_nnls
                w, _ = sp_nnls(B_full, Xm[i])
                pred = B_full @ w
                r2_f = 1.0 - float(np.sum((Xm[i] - pred) ** 2) / (np.sum(Xm[i] ** 2) + 1e-12))
                # Same in 2D and Orth
                Z2_1, Xo_1 = X1[i] @ U2.T, X1[i] - (X1[i] @ U2.T) @ U2
                Z2_2, Xo_2 = X2[i] @ U2.T, X2[i] - (X2[i] @ U2.T) @ U2
                p2 = w[0] * Z2_1 + w[1] * Z2_2
                po = w[0] * Xo_1 + w[1] * Xo_2
                r2_2 = 1.0 - float(np.sum((Z2m[i] - p2) ** 2) / (np.sum(Z2m[i] ** 2) + 1e-12))
                r2_o = 1.0 - float(np.sum((Xom[i] - po) ** 2) / (np.sum(Xom[i] ** 2) + 1e-12))
                avg = 0.5 * (X1[i] + X2[i])
                c_av = float(np.dot(Xm[i], avg) / (np.linalg.norm(Xm[i]) * np.linalg.norm(avg) + 1e-12))
                r2_add_full.append(r2_f); r2_add_2d.append(r2_2); r2_add_orth.append(r2_o)
                a1s.append(float(w[0])); a2s.append(float(w[1])); cos_avg.append(c_av)

            n2_c = float(np.mean(np.linalg.norm(Z2m, axis=1)) / (0.5 * (np.mean(np.linalg.norm(X1 @ U2.T, axis=1)) + np.mean(np.linalg.norm(X2 @ U2.T, axis=1))) + 1e-12))
            no_c = float(np.mean(np.linalg.norm(Xom, axis=1)) / (0.5 * (np.mean(np.linalg.norm(X1 - (X1 @ U2.T) @ U2, axis=1)) + np.mean(np.linalg.norm(X2 - (X2 @ U2.T) @ U2, axis=1))) + 1e-12))
            dec_m = eval_all_decoders(Xm, Z2m, Xom, Xm_L2, lgm, tr_pairs, tr_grps)
            comp_stats[cname] = {
                "norm2d_rel_clauses": n2_c,
                "norm_orth_rel_clauses": no_c,
                "cos_with_mean_clauses": float(np.mean(cos_avg)),
                "r2_nonneg_additive_full": float(np.mean(r2_add_full)),
                "r2_nonneg_additive_2d": float(np.mean(r2_add_2d)),
                "r2_nonneg_additive_orth": float(np.mean(r2_add_orth)),
                "mean_w_clause1": float(np.mean(a1s)),
                "mean_w_clause2": float(np.mean(a2s)),
                "leace_opp_t2": dec_m["4_LEACE_2D_Erased_Cos"]["opposite_150_180"]["both_in_top2"],
                "lasso_opp_t2": dec_m["6_True_L1_NonNeg_Lasso"]["opposite_150_180"]["both_in_top2"],
                "wu_opp_t2": dec_m["7_Native_W_U_Logits"]["opposite_150_180"]["both_in_top2"],
                "wu_opp_t3": dec_m["7_Native_W_U_Logits"]["opposite_150_180"]["both_in_top3"],
            }

        # Part A4: Continuous Intensity Mixing Trajectory (100/0 -> 75/25 -> 50/50 -> 25/75 -> 0/100)
        traj_steps = {s: {"norm2d": [], "norm_orth": [], "s_e1_lasso": [], "s_e2_lasso": [], "p_e1_wu": [], "p_e2_wu": [], "both_t2_wu": []} for s in range(5)}
        for e1, e2, sents in INTENSITY_TRAJECTORIES:
            Hs, lgs = extract_hidden_and_logits(sents, pmode, focus_layer)
            Xs = Hs - mu
            Z2s, Xos = split_sub(Xs)
            As = solve_true_l1_nonneg_lasso(Xs, C, alpha=0.002)
            probs = np.exp(lgs) / np.exp(lgs).sum(axis=1, keepdims=True)
            i1, i2 = l2i[e1], l2i[e2]
            end_n2 = 0.5 * (np.linalg.norm(Z2s[0]) + np.linalg.norm(Z2s[4])) + 1e-12
            end_no = 0.5 * (np.linalg.norm(Xos[0]) + np.linalg.norm(Xos[4])) + 1e-12
            for s in range(5):
                rk = set(np.argsort(-lgs[s])[:2].tolist())
                traj_steps[s]["norm2d"].append(float(np.linalg.norm(Z2s[s]) / end_n2))
                traj_steps[s]["norm_orth"].append(float(np.linalg.norm(Xos[s]) / end_no))
                traj_steps[s]["s_e1_lasso"].append(float(As[s, i1]))
                traj_steps[s]["s_e2_lasso"].append(float(As[s, i2]))
                traj_steps[s]["p_e1_wu"].append(float(probs[s, i1]))
                traj_steps[s]["p_e2_wu"].append(float(probs[s, i2]))
                traj_steps[s]["both_t2_wu"].append(float(i1 in rk and i2 in rk))
        intensity_summary = {
            f"step_{s}": {k: float(np.mean(v)) for k, v in traj_steps[s].items()}
            for s in range(5)
        }

        res_by_mode[pmode] = {
            "leace_2d_r2_before": r2_before,
            "leace_2d_r2_after": r2_after_leace,
            "category_norms": cat_norms,
            "separability_auc": separability,
            "decoders_within_rater_coexist": dec_co,
            "decoders_inter_rater_disagree": dec_dis,
            "controlled_triplets": comp_stats,
            "intensity_trajectory": intensity_summary,
        }

        # Print concise summary for this prompt mode
        print(f"  LEACE-2D verification: linear R² {r2_before:.3f} -> {r2_after_leace:.3f}", flush=True)
        print(
            f"  Norms (rel GoSingle=1.0): Neu(2D={cat_norms['go_unanimous_neutral']['norm2d_rel_go_single']:.2f}, O={cat_norms['go_unanimous_neutral']['norm_orth_rel_go_single']:.2f}) "
            f"| CoexOpp(2D={cat_norms['go_within_rater_opp']['norm2d_rel_go_single']:.2f}, O={cat_norms['go_within_rater_opp']['norm_orth_rel_go_single']:.2f}) "
            f"| DisOpp(2D={cat_norms['go_inter_disagree_opp']['norm2d_rel_go_single']:.2f}, O={cat_norms['go_inter_disagree_opp']['norm_orth_rel_go_single']:.2f})",
            flush=True,
        )
        print(
            f"  AUC(OppCoex vs Neutral): 2D={separability['opp_coexist_vs_neutral_2d_auc']:.3f}, Orth={separability['opp_coexist_vs_neutral_orth_auc']:.3f}, Full={separability['opp_coexist_vs_neutral_full_auc']:.3f} "
            f"| AUC(OppCoex vs OppDisagree): 2D={separability['opp_coexist_vs_opp_disagree_2d_auc']:.3f}, Orth={separability['opp_coexist_vs_opp_disagree_orth_auc']:.3f}",
            flush=True,
        )
        for tag, dec in [("WithinRater-Opp(n=159)", dec_co), ("InterDisagree-Opp(n=20)", dec_dis)]:
            print(
                f"  [{tag:23s}] 2D={dec['1_2D_Circle_Cos']['opposite_150_180']['both_in_top2']:.3f} "
                f"Full={dec['2_FullD_Cos']['opposite_150_180']['both_in_top2']:.3f} "
                f"PCAo={dec['3_PCA_Orth_Cos']['opposite_150_180']['both_in_top2']:.3f} "
                f"LEACE={dec['4_LEACE_2D_Erased_Cos']['opposite_150_180']['both_in_top2']:.3f} "
                f"LR={dec['5_Linear_Probe_LR']['opposite_150_180']['both_in_top2']:.3f} "
                f"L1Lasso={dec['6_True_L1_NonNeg_Lasso']['opposite_150_180']['both_in_top2']:.3f} "
                f"W_U={dec['7_Native_W_U_Logits']['opposite_150_180']['both_in_top2']:.3f}",
                flush=True,
            )
        print(
            f"  Triplets (Norm2D / R2_add / W_U T2): Simul=({comp_stats['same_person_simul']['norm2d_rel_clauses']:.2f}, R2={comp_stats['same_person_simul']['r2_nonneg_additive_full']:.2f}, WU={comp_stats['same_person_simul']['wu_opp_t2']:.2f}) "
            f"| TwoPers=({comp_stats['two_person_opp']['norm2d_rel_clauses']:.2f}, R2={comp_stats['two_person_opp']['r2_nonneg_additive_full']:.2f}, WU={comp_stats['two_person_opp']['wu_opp_t2']:.2f}) "
            f"| Temp=({comp_stats['temporal_shift']['norm2d_rel_clauses']:.2f}, R2={comp_stats['temporal_shift']['r2_nonneg_additive_full']:.2f}, WU={comp_stats['temporal_shift']['wu_opp_t2']:.2f})",
            flush=True,
        )
        print(
            f"  Intensity 2D Norm [100/0 -> 50/50 -> 0/100]: " + " -> ".join(f"{intensity_summary[f'step_{s}']['norm2d']:.2f}" for s in range(5))
            + " | Orth: " + " -> ".join(f"{intensity_summary[f'step_{s}']['norm_orth']:.2f}" for s in range(5)),
            flush=True,
        )

    # ---------- PART A8: CAUSAL INFERENCE-TIME LEACE ERASURE OF 2D CIRCUMPLEX AT FOCUS_LAYER ----------
    print(f"\n--- Causal Inference-Time LEACE Erasure Hook at L{focus_layer} ---", flush=True)
    P_leace_2d, P_leace_val, mu_leace, _Htr, _Hte, co_opp_list, dis_opp_list = saved_leace_for_causal
    P2_t = torch.tensor(P_leace_2d, dtype=torch.float32, device=device)
    Pv_t = torch.tensor(P_leace_val, dtype=torch.float32, device=device)
    mu_t = torch.tensor(mu_leace, dtype=torch.float32, device=device)

    # Also build random rank-2 orthogonal erasure control (same rank=2 erased!)
    rng_ctrl = np.random.RandomState(123)
    Q_rand, _ = np.linalg.qr(rng_ctrl.randn(P_leace_2d.shape[0], 2))
    P_rand2_t = torch.tensor(np.eye(P_leace_2d.shape[0]) - Q_rand @ Q_rand.T, dtype=torch.float32, device=device)

    def make_leace_hook(P_mat):
        def hk(_m, _inp, out):
            h = (out[0] if isinstance(out, tuple) else out).clone()
            h_last = h[:, -1, :].float()
            h_er = (h_last - mu_t) @ P_mat.T + mu_t
            h[:, -1, :] = h_er.to(h.dtype)
            return (h,) + out[1:] if isinstance(out, tuple) else h
        return hk

    causal_leace = {}
    te_txts = te_sub["text"].tolist()
    co_opp_txts = [r["text"] for r in co_opp_list]
    co_opp_pairs = [(l2i[r["e1"]], l2i[r["e2"]]) for r in co_opp_list]
    co_opp_grps = ["opposite_150_180"] * len(co_opp_list)
    sim_txts = [t[2] for t in CONTRAST_TRIPLETS]
    sim_pairs = [(l2i[t[0]], l2i[t[1]]) for t in CONTRAST_TRIPLETS]
    sim_grps = ["opposite_150_180"] * len(CONTRAST_TRIPLETS)

    for cname, P_m in [("intact", None), ("causal_LEACE_1D_valence", Pv_t), ("causal_LEACE_2D_circumplex", P2_t), ("causal_RAND_2D_ctrl", P_rand2_t)]:
        hk = None if P_m is None else make_leace_hook(P_m)
        _, lg_s = extract_hidden_and_logits(te_txts, "single", focus_layer, hook_fn=hk, hook_layer=focus_layer)
        _, lg_m = extract_hidden_and_logits(co_opp_txts, "single", focus_layer, hook_fn=hk, hook_layer=focus_layer)
        _, lg_c = extract_hidden_and_logits(sim_txts, "single", focus_layer, hook_fn=hk, hook_layer=focus_layer)

        preds = np.argmax(lg_s, axis=1)
        zs_acc = float(np.mean(preds == y_te_idx))
        err_mask = preds != y_te_idx
        err_opp_rate = float(np.mean([angle_diff_deg(ECM12_ANGLES[present[preds[i]]], ECM12_ANGLES[present[y_te_idx[i]]]) >= 149.0 for i in np.flatnonzero(err_mask)])) if np.any(err_mask) else 0.0
        err_adj_rate = float(np.mean([angle_diff_deg(ECM12_ANGLES[present[preds[i]]], ECM12_ANGLES[present[y_te_idx[i]]]) <= 61.0 for i in np.flatnonzero(err_mask)])) if np.any(err_mask) else 0.0
        m_go = eval_mixed_scores(lg_m - lg_m.mean(axis=1, keepdims=True), co_opp_pairs, co_opp_grps, present)["opposite_150_180"]
        m_ct = eval_mixed_scores(lg_c - lg_c.mean(axis=1, keepdims=True), sim_pairs, sim_grps, present)["opposite_150_180"]
        causal_leace[cname] = {
            "single_zs_acc": zs_acc,
            "single_err_adj_rate": err_adj_rate,
            "single_err_opp_rate": err_opp_rate,
            "go_coex_opp_t2": m_go["both_in_top2"],
            "go_coex_opp_t3": m_go["both_in_top3"],
            "go_coex_opp_spur": m_go["spurious_top1_rate"],
            "ctrl_simul_opp_t2": m_ct["both_in_top2"],
            "ctrl_simul_opp_t3": m_ct["both_in_top3"],
        }
        print(
            f"  [{cname:27s}] Single(Acc={zs_acc:.3f}, ErrAdj={err_adj_rate:.3f}, ErrOpp={err_opp_rate:.3f}) "
            f"| GoCoexOpp(T2={m_go['both_in_top2']:.3f}, T3={m_go['both_in_top3']:.3f}, Spur={m_go['spurious_top1_rate']:.3f}) "
            f"| CtrlOpp(T2={m_ct['both_in_top2']:.3f}, T3={m_ct['both_in_top3']:.3f})",
            flush=True,
        )

    del model; torch.cuda.empty_cache()
    return {"model_name": model_name, "focus_layer": focus_layer, "by_prompt_mode": res_by_mode, "causal_leace": causal_leace}


def main():
    out_dir = "/mnt/sda/ubuntu/lkx/papers/paper_con5/experiments/exp16_per_rater_mixed_leace"
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()

    present = sorted(ECM12_ANGLES.keys(), key=lambda l: ECM12_ANGLES[l])
    l2i = {l: i for i, l in enumerate(present)}
    data_root = "/mnt/sda/ubuntu/lkx/papers/paper_con5/seed_paper/EmpiricalCircumplexModel/dataset"
    tr_df = pd.read_csv(f"{data_root}/emolit_12labels_train.csv")
    te_df = pd.read_csv(f"{data_root}/emolit_12labels_test.csv")
    curated = json.load(open("/mnt/sda/ubuntu/lkx/papers/paper_con5/data/goemotions_raw/per_rater_curated.json"))

    results = {}
    results["qwen25_3b_inst_L30"] = run_model_exp16("Qwen/Qwen2.5-3B-Instruct", 30, device, tr_df, te_df, curated, present, l2i)
    results["qwen25_3b_base_L30"] = run_model_exp16("Qwen/Qwen2.5-3B", 30, device, tr_df, te_df, curated, present, l2i)
    results["smollm2_1.7b_inst_L22"] = run_model_exp16("HuggingFaceTB/SmolLM2-1.7B-Instruct", 22, device, tr_df, te_df, curated, present, l2i)

    out_path = os.path.join(out_dir, "exp16_per_rater_mixed_leace.json")
    with open(out_path, "w") as f:
        json.dump({"elapsed_sec": time.time() - t0, "models": results}, f, indent=2)
    print(f"\nSaved Exp 16 results to {out_path} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
