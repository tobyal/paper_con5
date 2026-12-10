"""
Exp 22 (Round 6, Main Focus A3/A8 — Solving F20's Two-Person Non-Additivity Mystery):
Geometric & Circuit Mechanism of Multi-Entity Emotion Binding
(Inspired by ACL 2026 'Cell-Based Representation of Relational Binding' & EMNLP 2026 'Chiaroscuro').

Why did Two-Person Opposition break non-negative additive composition in Exp 16 (R^2 = 0.26-0.35
vs. Same-Person Simultaneous 0.47-0.59)?

Tests 3 mechanistic hypotheses across BOTH Explicit & Implicit/Appraisal two-entity scenarios:
  1. Part 1 (Spatial-Temporal Localization): Where are Entity-1 and Entity-2's emotions stored
     before the query (Clause-1 end, Clause-2 end) vs. after the query (Final readout token)?
  2. Part 2 (Role-Factorized Geometry): At Clause-2 end (pre-query!), do Role-1 and Role-2 occupy
     distinct orthogonal/rotated subspaces (Slot1(E1) + Slot2(E2)) rather than a single Bag-of-Emotions
     subspace? Does EACH role preserve its own 2D Circumplex? Does Role-Factorized decomposition
     explain away Exp 16's additive drop?
  3. Part 3 (Query-Swap Causal Activation Patching — 100% IDENTICAL story tokens!):
     Keep the story [Alice=E1, Bob=E2] 100% IDENTICAL and patch Attention vs. MLP (all layers)
     and every GQA KV-group (L18..L33) at the final readout token from Query=Bob into Query=Alice.
     Directly isolates the exact causal circuit that retrieves bound entity emotions and tests
     whether it overlaps with Exp 19's L28 KV-1 / Shared Top-16 heads!
"""
import json, os, time
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import StratifiedKFold
from sklearn.decomposition import PCA
from scipy.linalg import subspace_angles

from metrics import ECM12_ANGLES, ECM12_POLARITY, l2_normalize, compute_geometry_metrics

# 12 emotions with BOTH explicit and purely situational/appraisal descriptions (no literal emotion label!)
EMO_CLUES = {
    "joy": (
        "felt radiant joy celebrating the big victory",
        "jumped up beaming and cheering at the wonderful news",
    ),
    "sadness": (
        "felt heavy sadness mourning the painful loss",
        "slumped quietly with tears rolling down their face after the goodbye",
    ),
    "anger": (
        "felt blazing anger over the blatant betrayal",
        "slammed the desk shouting furiously about the unfair cheat",
    ),
    "calmness": (
        "felt deep calmness breathing steadily by the quiet lake",
        "sat serenely with relaxed shoulders listening to the gentle rain",
    ),
    "fear": (
        "felt cold fear trembling at the sudden danger",
        "froze in terror with a racing heart as footsteps echoed in the dark",
    ),
    "relief": (
        "felt huge relief learning the crisis had safely passed",
        "exhaled a long breath with shoulders dropping when the all-clear arrived",
    ),
    "love": (
        "felt warm love embracing their dearest companion",
        "held their partner tightly with tender devotion and heartfelt gratitude",
    ),
    "disgust": (
        "felt intense disgust recoiling from the filthy mess",
        "gagged and turned away sickened by the rotting garbage stench",
    ),
    "excitement": (
        "felt electric excitement waiting for the concert to begin",
        "bounced impatiently on their heels eager for the adventure ahead",
    ),
    "boredom": (
        "felt numbing boredom staring through the endless dull lecture",
        "yawned repeatedly watching the clock tick through the monotonous meeting",
    ),
    "trust": (
        "felt complete trust relying fully on the seasoned captain",
        "handed over the keys with total confidence knowing their friend would keep every promise",
    ),
    "surprise": (
        "felt sudden surprise gasping at the unexpected twist",
        "froze with wide eyes and jaw dropped at the completely unannounced arrival",
    ),
}

# 6 exact opposite pairs (180°/150° apart) -> 12 ordered pairs (e1, e2)
OPP_PAIRS_6 = [
    ("joy", "sadness"),
    ("anger", "calmness"),
    ("fear", "relief"),
    ("love", "disgust"),
    ("excitement", "boredom"),
    ("trust", "fear"),
]

# Also include ALL 12 emotions paired with 3 distinct non-identical partners for full 12-class role probing!
NAME_PAIRS = [("Alice", "Bob"), ("Maya", "Liam"), ("Elena", "Noah")]


def build_two_entity_dataset():
    """
    Build two clean benchmarks:
      A. Full 12x4 balanced Role-Binding benchmark (N = 288 stories, 24 per Role-1 emotion and 24 per Role-2 emotion,
         using BOTH explicit and implicit clues, 3 name pairs) for Role-1 vs Role-2 geometry & cross-role transfer.
      B. Opposite-Pair Query-Swap benchmark (N = 144 stories: 6 opp pairs x 2 orders x 3 name pairs x 2 clue types x 2 queries)
         for zero-shot accuracy & Query-Swap causal patching!
    """
    emos = sorted(ECM12_ANGLES.keys(), key=lambda l: ECM12_ANGLES[l])
    # A: Full 12-emotion balanced role dataset (each emotion appears as E1 with 4 diverse E2 partners, across 3 name pairs x 2 clue types = 288)
    role_rows = []
    for i, e1 in enumerate(emos):
        # Pick 4 partners around the circle (adj, orth, opp, opp2) so E1 and E2 are statistically independent!
        partners = [emos[(i + off) % 12] for off in [3, 5, 6, 9]]
        for p_idx, e2 in enumerate(partners):
            n1, n2 = NAME_PAIRS[(i + p_idx) % len(NAME_PAIRS)]
            for ctype_idx, ctype in enumerate(["explicit", "implicit"]):
                c1 = EMO_CLUES[e1][ctype_idx]
                c2 = EMO_CLUES[e2][ctype_idx]
                story = f"During the evening, {n1} {c1}, whereas {n2} {c2}."
                role_rows.append({
                    "e1": e1, "e2": e2, "n1": n1, "n2": n2, "clue_type": ctype,
                    "story": story,
                    "q_e1": f"Story: {story}\nQuestion: Choose one word for the emotion felt by {n1}.\nEmotion:",
                    "q_e2": f"Story: {story}\nQuestion: Choose one word for the emotion felt by {n2}.\nEmotion:",
                    "clause1_prefix": f"During the evening, {n1} {c1}",
                    "clause2_prefix": story,
                })

    # B: Opposite-pair Query-Swap minimal pairs (72 stories -> 144 query prompts, 72 pairs of (q_e1, q_e2) on IDENTICAL stories!)
    opp_rows = []
    for e_a, e_b in OPP_PAIRS_6:
        for e1, e2 in [(e_a, e_b), (e_b, e_a)]:
            for n1, n2 in NAME_PAIRS:
                for ctype_idx, ctype in enumerate(["explicit", "implicit"]):
                    c1 = EMO_CLUES[e1][ctype_idx]
                    c2 = EMO_CLUES[e2][ctype_idx]
                    story = f"During the evening, {n1} {c1}, whereas {n2} {c2}."
                    opp_rows.append({
                        "e1": e1, "e2": e2, "n1": n1, "n2": n2, "clue_type": ctype,
                        "story": story,
                        "q_e1": f"Story: {story}\nQuestion: Choose one word for the emotion felt by {n1}.\nEmotion:",
                        "q_e2": f"Story: {story}\nQuestion: Choose one word for the emotion felt by {n2}.\nEmotion:",
                    })
    return emos, role_rows, opp_rows


def get_emo_token_ids(tok, emos):
    ids = []
    for e in emos:
        t = tok.encode(" " + e, add_special_tokens=False)
        ids.append(t[0])
    return ids


@torch.no_grad()
def extract_positions_layers(model, tok, texts, layers, device, batch_size=32):
    """Extract last-token hidden states at specified layers."""
    out = {l: [] for l in layers}
    for i in range(0, len(texts), batch_size):
        b = tok(texts[i:i + batch_size], padding=True, truncation=True, max_length=160, return_tensors="pt").to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            res = model(**b, output_hidden_states=True)
        for l in layers:
            out[l].append(res.hidden_states[l][:, -1, :].float().cpu().numpy())
    return {l: np.concatenate(v, 0) for l, v in out.items()}


def cv_probe_acc(X, y, n_splits=4):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    accs = []
    for tr, te in skf.split(X, y):
        clf = LogisticRegression(C=1.0, max_iter=300, random_state=42).fit(X[tr], y[tr])
        accs.append(clf.score(X[te], y[te]))
    return float(np.mean(accs))


def cross_role_transfer(X, y1, y2):
    """Train emotion probe on Role-1, test on Role-2 (and vice versa). Uses 4-fold CV over samples to avoid memorization."""
    skf = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
    t12, t21 = [], []
    for tr, te in skf.split(X, y1):
        c1 = LogisticRegression(C=1.0, max_iter=300, random_state=42).fit(X[tr], y1[tr])
        t12.append(c1.score(X[te], y2[te]))
        c2 = LogisticRegression(C=1.0, max_iter=300, random_state=42).fit(X[tr], y2[tr])
        t21.append(c2.score(X[te], y1[te]))
    return float(0.5 * (np.mean(t12) + np.mean(t21)))


def role_geometry_analysis(X, y1, y2, emos):
    """
    Analyze Role-1 vs Role-2 centroid geometry at a given representation matrix X (N x D):
      - Role-1 and Role-2 within-role Circumplex CD-r & Procrustes R^2
      - Principal angles between Role-1 2D/4D emotion subspace and Role-2 2D/4D emotion subspace
      - Centroid cosine alignment between Role-1 and Role-2 (same emotion across roles!)
      - Factorized decomposition R^2: Bag-of-Emotions (symmetric) vs Role-Factorized (slot1 + slot2)
    """
    K = len(emos)
    Xn = l2_normalize(X - X.mean(0, keepdims=True))
    C1 = np.array([Xn[y1 == i].mean(0) for i in range(K)])
    C2 = np.array([Xn[y2 == i].mean(0) for i in range(K)])
    C1_c = C1 - C1.mean(0, keepdims=True)
    C2_c = C2 - C2.mean(0, keepdims=True)

    # Circumplex alignment of each role's centroids
    y1_str = [emos[i] for i in y1]
    y2_str = [emos[i] for i in y2]
    m1, _, _ = compute_geometry_metrics(Xn, y1_str, None, None, angle_map=ECM12_ANGLES, polarity_map=ECM12_POLARITY, seed=42)
    m2, _, _ = compute_geometry_metrics(Xn, y2_str, None, None, angle_map=ECM12_ANGLES, polarity_map=ECM12_POLARITY, seed=42)

    # Subspace principal angles (2D & 4D)
    U1_2 = PCA(n_components=2).fit(C1_c).components_.T
    U2_2 = PCA(n_components=2).fit(C2_c).components_.T
    ang2 = np.degrees(subspace_angles(U1_2, U2_2))
    U1_4 = PCA(n_components=4).fit(C1_c).components_.T
    U2_4 = PCA(n_components=4).fit(C2_c).components_.T
    ang4 = np.degrees(subspace_angles(U1_4, U2_4))

    # Mean cosine between Role-1 centroid of emotion k and Role-2 centroid of SAME emotion k
    same_emo_cos = float(np.mean([
        np.dot(C1_c[k], C2_c[k]) / (np.linalg.norm(C1_c[k]) * np.linalg.norm(C2_c[k]) + 1e-8)
        for k in range(K)
    ]))

    # Cross-validated Factorized Decomposition R^2 (4-fold CV):
    #   Model A (Bag-of-Emotions): X ~ W_sym (one_hot(y1) + one_hot(y2))  [12 features]
    #   Model B (Role-Factorized): X ~ W_1 one_hot(y1) + W_2 one_hot(y2)  [24 features]
    N = len(X)
    O1 = np.eye(K)[y1]
    O2 = np.eye(K)[y2]
    F_bag = O1 + O2
    F_role = np.concatenate([O1, O2], axis=1)
    skf = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
    r2_bag_list, r2_role_list = [], []
    # Also compute variance explained inside top-24 PCA subspace of Xn (removes surface noise!)
    Z = PCA(n_components=24).fit_transform(Xn)
    for tr, te in skf.split(Z, y1):
        mb = Ridge(alpha=1.0).fit(F_bag[tr], Z[tr])
        pb = mb.predict(F_bag[te])
        mr = Ridge(alpha=1.0).fit(F_role[tr], Z[tr])
        pr = mr.predict(F_role[te])
        ss_tot = np.sum((Z[te] - Z[te].mean(0, keepdims=True)) ** 2)
        r2_bag_list.append(1.0 - np.sum((Z[te] - pb) ** 2) / (ss_tot + 1e-8))
        r2_role_list.append(1.0 - np.sum((Z[te] - pr) ** 2) / (ss_tot + 1e-8))

    return {
        "role1_cd_r": float(m1["cd_r_off"]),
        "role1_proc": float(m1["procrustes_r2"]),
        "role2_cd_r": float(m2["cd_r_off"]),
        "role2_proc": float(m2["procrustes_r2"]),
        "same_emo_cross_role_cos": same_emo_cos,
        "subspace_2d_angles_deg": [float(a) for a in ang2],
        "subspace_4d_mean_angle_deg": float(np.mean(ang4)),
        "cv_r2_bag_of_emotions_top24": float(np.mean(r2_bag_list)),
        "cv_r2_role_factorized_top24": float(np.mean(r2_role_list)),
        "factorized_r2_gain": float(np.mean(r2_role_list) - np.mean(r2_bag_list)),
    }


def run_model_geometry_and_patching(model_id, short_name, device, emos, role_rows, opp_rows, do_patching=True):
    print(f"\n================ EXP 22: {short_name} ({model_id}) ================", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16).to(device).eval()
    n_layers = model.config.num_hidden_layers
    emo_tids = get_emo_token_ids(tok, emos)
    l2i = {e: i for i, e in enumerate(emos)}

    # Sample layers spanning depth
    probe_layers = sorted(list(set([
        max(1, n_layers // 4),
        n_layers // 2,
        int(0.67 * n_layers),
        int(0.78 * n_layers),
        int(0.84 * n_layers),
        n_layers - 2,
        n_layers,
    ])))

    y1 = np.array([l2i[r["e1"]] for r in role_rows])
    y2 = np.array([l2i[r["e2"]] for r in role_rows])
    is_imp = np.array([r["clue_type"] == "implicit" for r in role_rows])

    # Extract 3 critical token positions:
    #   pos1: end of Clause 1 (before Entity 2 appears)
    #   pos2: end of Story / Clause 2 (BOTH entities present, NO query yet!)
    #   posQ1: final readout token when querying Entity 1
    #   posQ2: final readout token when querying Entity 2
    H_c2 = extract_positions_layers(model, tok, [r["clause2_prefix"] for r in role_rows], probe_layers, device)
    H_q1 = extract_positions_layers(model, tok, [r["q_e1"] for r in role_rows], probe_layers, device)
    H_q2 = extract_positions_layers(model, tok, [r["q_e2"] for r in role_rows], probe_layers, device)

    layer_results = {}
    for l in probe_layers:
        X_c2 = l2_normalize(H_c2[l])
        X_q1 = l2_normalize(H_q1[l])
        X_q2 = l2_normalize(H_q2[l])

        # Pre-query decoding at Story End (Clause 2 end)
        acc_c2_e1 = cv_probe_acc(X_c2, y1)
        acc_c2_e2 = cv_probe_acc(X_c2, y2)
        xfer_c2 = cross_role_transfer(X_c2, y1, y2)
        geom_c2 = role_geometry_analysis(H_c2[l], y1, y2, emos)

        # Post-query decoding at Final Readout Token (Query=E1 vs Query=E2)
        acc_q1_queried = cv_probe_acc(X_q1, y1)
        acc_q1_unqueried = cv_probe_acc(X_q1, y2)
        acc_q2_queried = cv_probe_acc(X_q2, y2)
        acc_q2_unqueried = cv_probe_acc(X_q2, y1)

        # Cross-query readout alignment: train probe on (Q1 -> E1), test on (Q2 -> E2)!
        # If the model routes BOTH queries into the SAME final emotion readout subspace, this transfer will be ~0.95+!
        skf = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
        q_xfer = []
        for tr, te in skf.split(X_q1, y1):
            clf = LogisticRegression(C=1.0, max_iter=300, random_state=42).fit(X_q1[tr], y1[tr])
            q_xfer.append(clf.score(X_q2[te], y2[te]))
        q_readout_xfer = float(np.mean(q_xfer))

        # Implicit-only subset check at pre-query & post-query
        acc_q1_imp = cv_probe_acc(X_q1[is_imp], y1[is_imp], n_splits=3)
        acc_q2_imp = cv_probe_acc(X_q2[is_imp], y2[is_imp], n_splits=3)

        layer_results[str(l)] = {
            "pre_query_e1_acc": acc_c2_e1,
            "pre_query_e2_acc": acc_c2_e2,
            "pre_query_cross_role_xfer": xfer_c2,
            "pre_query_role_geom": geom_c2,
            "post_q1_queried_acc": acc_q1_queried,
            "post_q1_unqueried_acc": acc_q1_unqueried,
            "post_q2_queried_acc": acc_q2_queried,
            "post_q2_unqueried_acc": acc_q2_unqueried,
            "post_query_shared_readout_xfer": q_readout_xfer,
            "post_query_implicit_mean_acc": float(0.5 * (acc_q1_imp + acc_q2_imp)),
        }
        print(
            f"  [L{l:02d}] PreQuery(E1={acc_c2_e1:.2f}, E2={acc_c2_e2:.2f}, Xfer={xfer_c2:.2f}, "
            f"Cos={geom_c2['same_emo_cross_role_cos']:+.2f}, θ2D={geom_c2['subspace_2d_angles_deg'][0]:.0f}°/{geom_c2['subspace_2d_angles_deg'][1]:.0f}°, "
            f"BagR2={geom_c2['cv_r2_bag_of_emotions_top24']:.2f}->RoleR2={geom_c2['cv_r2_role_factorized_top24']:.2f}) | "
            f"PostQuery(Q={0.5*(acc_q1_queried+acc_q2_queried):.2f}, UnQ={0.5*(acc_q1_unqueried+acc_q2_unqueried):.2f}, Q-Xfer={q_readout_xfer:.2f}, Imp={0.5*(acc_q1_imp+acc_q2_imp):.2f})",
            flush=True,
        )

    # Zero-shot binding accuracy on Opposite-Pair benchmark (Explicit vs Implicit)
    zs_stats = {}
    for ctype_filter in ["all", "explicit", "implicit"]:
        sub = [r for r in opp_rows if ctype_filter == "all" or r["clue_type"] == ctype_filter]
        q_txts = [r["q_e1"] for r in sub] + [r["q_e2"] for r in sub]
        tgt_ids = [l2i[r["e1"]] for r in sub] + [l2i[r["e2"]] for r in sub]
        foil_ids = [l2i[r["e2"]] for r in sub] + [l2i[r["e1"]] for r in sub]
        correct_12, beat_foil = [], []
        for i in range(0, len(q_txts), 32):
            b = tok(q_txts[i:i + 32], padding=True, truncation=True, max_length=160, return_tensors="pt").to(device)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(**b).logits[:, -1, emo_tids].float().cpu().numpy()
            for j in range(len(logits)):
                ti, fi = tgt_ids[i + j], foil_ids[i + j]
                correct_12.append(int(np.argmax(logits[j]) == ti))
                beat_foil.append(int(logits[j, ti] > logits[j, fi]))
        zs_stats[ctype_filter] = {
            "n_queries": len(q_txts),
            "zs_12way_acc": float(np.mean(correct_12)),
            "zs_target_gt_foil": float(np.mean(beat_foil)),
        }
    print(f"  [Opp-Pair Zero-Shot Binding] All: 12way={zs_stats['all']['zs_12way_acc']:.3f} (>Foil={zs_stats['all']['zs_target_gt_foil']:.3f}) | "
          f"Exp: {zs_stats['explicit']['zs_12way_acc']:.3f} ({zs_stats['explicit']['zs_target_gt_foil']:.3f}) | "
          f"Imp: {zs_stats['implicit']['zs_12way_acc']:.3f} ({zs_stats['implicit']['zs_target_gt_foil']:.3f})", flush=True)

    # Part 3: Query-Swap Causal Activation Patching on 100% IDENTICAL stories!
    patching_res = {}
    if do_patching:
        print(f"  --- Running Part 3: Query-Swap Causal Patching (Identical Story, Patch Q2 -> Q1 at Final Token) ---", flush=True)
        # Use all 72 opposite-pair stories (both explicit & implicit!)
        q1_texts = [r["q_e1"] for r in opp_rows]
        q2_texts = [r["q_e2"] for r in opp_rows]
        t1_idx = np.array([l2i[r["e1"]] for r in opp_rows])
        t2_idx = np.array([l2i[r["e2"]] for r in opp_rows])

        enc_q1 = tok(q1_texts, padding=True, truncation=True, max_length=160, return_tensors="pt").to(device)
        enc_q2 = tok(q2_texts, padding=True, truncation=True, max_length=160, return_tensors="pt").to(device)

        @torch.no_grad()
        def get_margin(enc):
            """Logit(E2) - Logit(E1) for each story. Clean Q1 has negative margin; Clean Q2 has positive margin."""
            margins = []
            for i in range(0, len(q1_texts), 24):
                sub_b = {k: v[i:i + 24] for k, v in enc.items()}
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lg = model(**sub_b).logits[:, -1, emo_tids].float().cpu().numpy()
                for j in range(len(lg)):
                    margins.append(float(lg[j, t2_idx[i + j]] - lg[j, t1_idx[i + j]]))
            return np.array(margins)

        m_clean_q1 = get_margin(enc_q1)
        m_clean_q2 = get_margin(enc_q2)
        denom = float(np.mean(m_clean_q2 - m_clean_q1))
        print(f"    Clean margin E2-E1: Q1={np.mean(m_clean_q1):+.2f}, Q2={np.mean(m_clean_q2):+.2f}, full swing={denom:+.2f}", flush=True)

        # Cache Q2 attention outputs and MLP outputs at last token across all layers!
        cache_attn, cache_mlp, cache_resid = {}, {}, {}
        hooks = []
        for li in range(n_layers):
            blk = model.model.layers[li]
            cache_attn[li], cache_mlp[li], cache_resid[li] = [], [], []
            def make_attn_cap(idx):
                def _hk(_m, _inp, out):
                    h = out[0] if isinstance(out, tuple) else out
                    cache_attn[idx].append(h[:, -1, :].detach().cpu())
                return _hk
            def make_mlp_cap(idx):
                def _hk(_m, _inp, out):
                    h = out[0] if isinstance(out, tuple) else out
                    cache_mlp[idx].append(h[:, -1, :].detach().cpu())
                return _hk
            def make_res_cap(idx):
                def _hk(_m, _inp, out):
                    h = out[0] if isinstance(out, tuple) else out
                    cache_resid[idx].append(h[:, -1, :].detach().cpu())
                return _hk
            hooks.append(blk.self_attn.register_forward_hook(make_attn_cap(li)))
            hooks.append(blk.mlp.register_forward_hook(make_mlp_cap(li)))
            hooks.append(blk.register_forward_hook(make_res_cap(li)))
        with torch.no_grad():
            for i in range(0, len(q2_texts), 24):
                sub_b = {k: v[i:i + 24] for k, v in enc_q2.items()}
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _ = model(**sub_b)
        for h in hooks:
            h.remove()
        for li in range(n_layers):
            cache_attn[li] = torch.cat(cache_attn[li], 0)
            cache_mlp[li] = torch.cat(cache_mlp[li], 0)
            cache_resid[li] = torch.cat(cache_resid[li], 0)

        # Patch per-layer Attention vs MLP vs Residual at final token!
        attn_flip, mlp_flip, resid_flip = {}, {}, {}
        for li in range(n_layers):
            blk = model.model.layers[li]
            for cname, mod, ctensor, store in [
                ("attn", blk.self_attn, cache_attn[li], attn_flip),
                ("mlp", blk.mlp, cache_mlp[li], mlp_flip),
                ("resid", blk, cache_resid[li], resid_flip),
            ]:
                margins = []
                for i in range(0, len(q1_texts), 24):
                    sub_b = {k: v[i:i + 24] for k, v in enc_q1.items()}
                    patch_v = ctensor[i:i + 24].to(device)
                    def _patch(_m, _inp, out, pv=patch_v):
                        h = (out[0] if isinstance(out, tuple) else out).clone()
                        h[:, -1, :] = pv.to(h.dtype)
                        return (h,) + out[1:] if isinstance(out, tuple) else h
                    hd = mod.register_forward_hook(_patch)
                    try:
                        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            lg = model(**sub_b).logits[:, -1, emo_tids].float().cpu().numpy()
                    finally:
                        hd.remove()
                    for j in range(len(lg)):
                        margins.append(float(lg[j, t2_idx[i + j]] - lg[j, t1_idx[i + j]]))
                flip = float(np.mean(np.array(margins) - m_clean_q1) / (denom + 1e-8))
                store[str(li)] = flip
            if li % 4 == 0 or (16 <= li <= 32):
                print(f"    Layer {li:02d}: AttnFlip={attn_flip[str(li)]:+.3f} | MlpFlip={mlp_flip[str(li)]:+.3f} | ResidFlip={resid_flip[str(li)]:+.3f}", flush=True)

        # Fine-grained GQA KV-Group Query-Swap Patching across peak binding layers (L14..L33)!
        n_q = model.config.num_attention_heads
        n_kv = model.config.num_key_value_heads
        head_dim = model.config.hidden_size // n_q
        gqa_group_size = n_q // n_kv
        peak_layers = list(range(max(0, n_layers // 2 - 4), min(n_layers, n_layers - 2)))

        # Capture o_proj pre-inputs for Q2 across peak_layers
        cache_oproj = {li: [] for li in peak_layers}
        phooks = []
        for li in peak_layers:
            def make_pre(idx):
                def _hk(_m, inp):
                    cache_oproj[idx].append(inp[0][:, -1, :].detach().cpu())
                return _hk
            phooks.append(model.model.layers[li].self_attn.o_proj.register_forward_pre_hook(make_pre(li)))
        with torch.no_grad():
            for i in range(0, len(q2_texts), 24):
                sub_b = {k: v[i:i + 24] for k, v in enc_q2.items()}
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _ = model(**sub_b)
        for h in phooks:
            h.remove()
        for li in peak_layers:
            cache_oproj[li] = torch.cat(cache_oproj[li], 0)

        gqa_flips = {}
        for li in peak_layers:
            for kv_g in range(n_kv):
                h_start = kv_g * gqa_group_size * head_dim
                h_end = (kv_g + 1) * gqa_group_size * head_dim
                margins = []
                for i in range(0, len(q1_texts), 24):
                    sub_b = {k: v[i:i + 24] for k, v in enc_q1.items()}
                    pv = cache_oproj[li][i:i + 24, h_start:h_end].to(device)
                    def _pre(_m, inp, pv=pv, hs=h_start, he=h_end):
                        x = inp[0].clone()
                        x[:, -1, hs:he] = pv.to(x.dtype)
                        return (x,)
                    hd = model.model.layers[li].self_attn.o_proj.register_forward_pre_hook(_pre)
                    try:
                        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            lg = model(**sub_b).logits[:, -1, emo_tids].float().cpu().numpy()
                    finally:
                        hd.remove()
                    for j in range(len(lg)):
                        margins.append(float(lg[j, t2_idx[i + j]] - lg[j, t1_idx[i + j]]))
                gqa_flips[f"L{li}_KV{kv_g}"] = float(np.mean(np.array(margins) - m_clean_q1) / (denom + 1e-8))
        top_gqa = sorted(gqa_flips.items(), key=lambda kv: kv[1], reverse=True)[:10]
        print("    Top-10 GQA KV-Groups for Entity-Emotion Binding Flip:", [(k, round(v, 3)) for k, v in top_gqa], flush=True)

        patching_res = {
            "clean_q1_margin": float(np.mean(m_clean_q1)),
            "clean_q2_margin": float(np.mean(m_clean_q2)),
            "full_swing": denom,
            "attn_flip_by_layer": attn_flip,
            "mlp_flip_by_layer": mlp_flip,
            "resid_flip_by_layer": resid_flip,
            "gqa_kv_group_flips": gqa_flips,
            "top10_gqa_kv_groups": top_gqa,
        }

    del model
    torch.cuda.empty_cache()
    return {
        "model_id": model_id,
        "n_layers": n_layers,
        "layer_geometry": layer_results,
        "opp_pair_zero_shot": zs_stats,
        "query_swap_patching": patching_res,
    }


def main():
    t0 = time.time()
    out_dir = "/mnt/sda/ubuntu/lkx/papers/paper_con5/experiments/exp22_entity_binding"
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    emos, role_rows, opp_rows = build_two_entity_dataset()
    results = {"elapsed_sec": 0.0, "models": {}}

    results["models"]["qwen25_3b_inst"] = run_model_geometry_and_patching(
        "Qwen/Qwen2.5-3B-Instruct", "Qwen2.5-3B-Instruct", device, emos, role_rows, opp_rows, do_patching=True
    )
    results["models"]["smollm2_1.7b_inst"] = run_model_geometry_and_patching(
        "HuggingFaceTB/SmolLM2-1.7B-Instruct", "SmolLM2-1.7B-Instruct", device, emos, role_rows, opp_rows, do_patching=True
    )

    results["elapsed_sec"] = time.time() - t0
    out_path = os.path.join(out_dir, "exp22_entity_binding_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved Exp 22 results to {out_path} in {results['elapsed_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
