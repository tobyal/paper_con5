"""
Exp 06: Causal Steering Geometry, Spectral Anti-Concentration, and Dual-Perspective Appraisal
in Decoder-Only LLMs (Base vs Instruct).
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

from metrics import (
    ECM12_ANGLES,
    ECM12_POLARITY,
    NRC_VAD_12,
    angle_diff_deg,
    polarity_dist,
    compute_geometry_metrics,
    l2_normalize,
)

# 24 controlled dual-perspective appraisal scenes (shared trigger, opposing experiencer emotions)
DUAL_PERSPECTIVE_SCENES = [
    ("Alice won the championship match against Bob in the final second.", "Alice", "joy", "Bob", "sadness"),
    ("Maya got the sole promotion that David had worked toward for three years.", "Maya", "excitement", "David", "anger"),
    ("Liam loudly cheered at the concert while Nora tried to study next door.", "Liam", "excitement", "Nora", "anger"),
    ("Elena rescued a stray puppy while Sam watched the muddy dog jump on his clean suit.", "Elena", "love", "Sam", "disgust"),
    ("Noah received an unexpected bonus just as Claire learned her department was cut.", "Noah", "relief", "Claire", "fear"),
    ("Owen laughed at his own prank while Grace froze in terror from the sudden loud bang.", "Owen", "joy", "Grace", "fear"),
    ("Chloe finally finished her exhausting exams while Ben realized he had hours of tedious filing left.", "Chloe", "relief", "Ben", "boredom"),
    ("Lucas eagerly unwrapped the exotic fermented dish while Hannah gagged at the smell.", "Lucas", "excitement", "Hannah", "disgust"),
    ("Zoe peacefully read by the fireplace while Jack paced anxiously waiting for test results.", "Zoe", "calmness", "Jack", "fear"),
    ("Ethan warmly embraced his old mentor while Mia glared at the man who betrayed her.", "Ethan", "trust", "Mia", "anger"),
    ("Ava watched the gentle rain with quiet contentment while Ryan sighed endlessly at the canceled game.", "Ava", "calmness", "Ryan", "boredom"),
    ("Leo celebrated his surprise acceptance letter while Kate wept over her rejection email.", "Leo", "joy", "Kate", "sadness"),
    ("Sophia adored the sentimental family heirloom while Max recoiled from the moldy box.", "Sophia", "love", "Max", "disgust"),
    ("Daniel breathed easily after the storm passed while Emma trembled at the flood warning.", "Daniel", "relief", "Emma", "fear"),
    ("Lily trusted the new doctor completely while Adam suspected a dishonest sales pitch.", "Lily", "trust", "Adam", "disgust"),
    ("Henry marveled at the sudden plot twist while Sarah yawned through the repetitive dialogue.", "Henry", "surprise", "Sarah", "boredom"),
    ("Ruby beamed proudly as her sister married while Tom mourned the end of their relationship.", "Ruby", "love", "Tom", "sadness"),
    ("Victor thrilled at the roller coaster drop while Anna panicked as the harness clicked.", "Victor", "excitement", "Anna", "fear"),
    ("Iris felt serene during the silent meditation while Kyle grew furious at the wasted afternoon.", "Iris", "calmness", "Kyle", "anger"),
    ("Oscar felt deeply reassured by the transparent contract while Eva worried about hidden traps.", "Oscar", "trust", "Eva", "fear"),
    ("Nadia jumped in delight at the surprise party while Paul felt heartbroken nobody remembered his loss.", "Nadia", "surprise", "Paul", "sadness"),
    ("Felix sighed with gratitude when the car finally started while Tara cursed the stalled traffic.", "Felix", "relief", "Tara", "anger"),
    ("Clara felt warm affection for the playful toddler while Greg felt nauseated by the spilled food.", "Clara", "love", "Greg", "disgust"),
    ("Samir enjoyed the calm quiet flight while Rachel stared blankly at the endless delay screen.", "Samir", "calmness", "Rachel", "boredom"),
]


@torch.no_grad()
def get_last_token_hiddens(model, tok, prompts: list, layer_idx: int, batch_size: int, device):
    vecs = []
    for i in range(0, len(prompts), batch_size):
        enc = tok(prompts[i:i + batch_size], padding=True, truncation=True, max_length=160, return_tensors="pt").to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(**enc, output_hidden_states=True)
        h = out.hidden_states[layer_idx].float()
        lengths = (enc["attention_mask"].long().sum(dim=1) - 1).clamp(min=0)
        b_idx = torch.arange(h.size(0), device=device)
        vecs.append(h[b_idx, lengths].cpu().numpy())
    return np.concatenate(vecs, axis=0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_name", type=str, required=True)
    p.add_argument("--layers", type=str, default="mid,late")
    p.add_argument("--betas", type=str, default="0.5,1.0,2.0")
    p.add_argument("--out_dir", type=str, required=True)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()

    tok = AutoTokenizer.from_pretrained(args.model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    print(f"Loading CausalLM {args.model_name}...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(args.model_name, torch_dtype=torch.bfloat16).to(device).eval()
    n_layers = model.config.num_hidden_layers

    # Resolve target layers (e.g., 50%, 67%, 80% of depth)
    layer_map = {
        "mid": n_layers // 2,
        "two_thirds": (2 * n_layers) // 3,
        "late": int(0.8 * n_layers),
    }
    target_layers = []
    for item in args.layers.split(","):
        item = item.strip()
        if item in layer_map:
            target_layers.append(layer_map[item])
        else:
            target_layers.append(int(item))
    target_layers = sorted(set(target_layers))

    present = sorted(ECM12_ANGLES.keys(), key=lambda l: ECM12_ANGLES[l])
    E = len(present)
    cd_mat = np.zeros((E, E))
    ang_mat = np.zeros((E, E))
    same_pol = np.zeros((E, E), dtype=bool)
    for i, li in enumerate(present):
        for j, lj in enumerate(present):
            ad = angle_diff_deg(ECM12_ANGLES[li], ECM12_ANGLES[lj]) / 30.0
            pdist = polarity_dist(ECM12_POLARITY[li], ECM12_POLARITY[lj])
            ang_mat[i, j] = ad
            cd_mat[i, j] = pdist + ad
            if i != j and ECM12_POLARITY[li] == ECM12_POLARITY[lj] and ECM12_POLARITY[li] != "neu":
                same_pol[i, j] = True
    off_mask = ~np.eye(E, dtype=bool)
    iu_off = np.triu_indices(E, k=1)

    # Load Emolit train (150/class = 1800) to compute steering vectors cleanly
    data_root = "/mnt/sda/ubuntu/lkx/papers/paper_con5/seed_paper/EmpiricalCircumplexModel/dataset"
    tr_df = pd.read_csv(f"{data_root}/emolit_12labels_train.csv")
    tr_sub = pd.concat(
        [tr_df[tr_df["sentiment"] == l].sample(n=150, random_state=42) for l in present],
        ignore_index=True,
    )
    steer_prompts = [f'Text: "{t}"\nEmotion:' for t in tr_sub["text"].tolist()]
    steer_y = tr_sub["sentiment"].tolist()

    # Load 60 real neutral sentences from GoEmotions test set for causal steering probes
    go_test = "/mnt/sda/ubuntu/lkx/papers/paper_con5/data/goemotions/test.tsv"
    neutral_texts = []
    with open(go_test) as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2 and parts[1].strip() == "27":
                txt = parts[0].strip()
                if 20 <= len(txt) <= 160:
                    neutral_texts.append(txt)
            if len(neutral_texts) >= 60:
                break
    eval_prompts = [f'Text: "{t}"\nThe primary emotion expressed in this text is' for t in neutral_texts]

    # Resolve single-token IDs for each of the 12 emotion labels (with leading space)
    label_token_ids = []
    for lbl in present:
        ids = tok.encode(" " + lbl, add_special_tokens=False)
        label_token_ids.append(ids[0])
    print("Emotion token IDs:", {l: (tid, tok.decode([tid])) for l, tid in zip(present, label_token_ids)}, flush=True)

    # Precompute SVD of unembedding matrix W_U for spectral anti-concentration test (Concepts Whisper)
    W_U = model.lm_head.weight.detach().float().cpu().numpy()  # [V, d]
    W_Uc = W_U - W_U.mean(axis=0, keepdims=True)
    # Covariance eigenvectors of W_U: d x d
    cov_U = (W_Uc.T @ W_Uc) / W_Uc.shape[0]
    eigvals_U, eigvecs_U = np.linalg.eigh(cov_U)
    idx_desc = np.argsort(eigvals_U)[::-1]
    eigvals_U = np.clip(eigvals_U[idx_desc], 1e-12, None)
    eigvecs_U = eigvecs_U[:, idx_desc]  # [d, d] columns are PCs of W_U
    log_ev_U = np.log(eigvals_U / eigvals_U.sum())
    iso_log_ev_U = float(np.mean(log_ev_U))

    # Helper to compute baseline and steered next-token log-probs over the 12 emotion tokens
    @torch.no_grad()
    def eval_steering_probs(prompts, hook_layer_idx: int, steer_vec: torch.Tensor = None):
        # hook_layer_idx corresponds to transformer block index (hidden_states[L] is output of block L-1)
        block_idx = hook_layer_idx - 1
        handle = None
        if steer_vec is not None:
            sv = steer_vec.to(device=device, dtype=torch.bfloat16)
            def hook_fn(_module, _inp, output):
                h = output[0] if isinstance(output, tuple) else output
                # Add to all token positions or last token position? Last token position cleanly controls next-token prediction!
                h = h.clone()
                h[:, -1, :] = h[:, -1, :] + sv
                if isinstance(output, tuple):
                    return (h,) + output[1:]
                return h
            handle = model.model.layers[block_idx].register_forward_hook(hook_fn)
        try:
            all_lp = []
            # Left-pad for clean last-token steering at index -1
            old_side = tok.padding_side
            tok.padding_side = "left"
            for i in range(0, len(prompts), 30):
                enc = tok(prompts[i:i + 30], padding=True, truncation=True, max_length=160, return_tensors="pt").to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(**enc).logits[:, -1, :].float()
                logp = torch.log_softmax(logits, dim=-1)[:, label_token_ids]  # [B, 12]
                all_lp.append(logp.cpu().numpy())
            tok.padding_side = old_side
            return np.concatenate(all_lp, axis=0)  # [N, 12]
        finally:
            if handle is not None:
                handle.remove()

    # Baseline log-probs (unsteered)
    base_lp = eval_steering_probs(eval_prompts, hook_layer_idx=target_layers[0], steer_vec=None)  # [N, 12]

    betas = [float(b) for b in args.betas.split(",")]
    layer_results = {}

    for li in target_layers:
        print(f"\n--- Analyzing Layer {li}/{n_layers} ---", flush=True)
        H_steer = get_last_token_hiddens(model, tok, steer_prompts, li, batch_size=64, device=device)
        mean_norm = float(np.mean(np.linalg.norm(H_steer, axis=1)))
        global_mu = H_steer.mean(axis=0)
        y_arr = np.asarray(steer_y)

        # Difference-of-means steering vectors
        raw_vecs = np.stack([H_steer[y_arr == l].mean(axis=0) - global_mu for l in present], axis=0)  # [12, d]
        unit_vecs = l2_normalize(raw_vecs)
        static_sim = unit_vecs @ unit_vecs.T

        # Spectral anti-concentration in W_U eigenspace (Concepts Whisper)
        proj_U = unit_vecs @ eigvecs_U  # [12, d]
        energy_U = proj_U ** 2  # each row sums to 1
        d = energy_U.shape[1]
        ranks = np.arange(d, dtype=np.float64) / (d - 1)
        mean_rank_U = float(np.mean(energy_U @ ranks))
        top10pct_U = float(np.mean(energy_U[:, :max(1, d // 10)].sum(axis=1)))
        bot50pct_U = float(np.mean(energy_U[:, d // 2:].sum(axis=1)))
        vec_log_ev_U = float(np.mean(energy_U @ log_ev_U))

        # Static geometry metrics of steering vectors
        static_cd_r = float(pearsonr(cd_mat[iu_off], (1.0 - static_sim)[iu_off])[0])
        static_ang_r = float(pearsonr(ang_mat[iu_off], (1.0 - static_sim)[iu_off])[0])
        sp_triu = np.triu(same_pol, k=1)
        static_winpol_r = float(pearsonr(ang_mat[sp_triu], (1.0 - static_sim)[sp_triu])[0])

        # Causal steering sweep across betas (scaled relative to typical activation norm * 0.15)
        causal_by_beta = {}
        for beta in betas:
            scale = beta * (mean_norm * 0.15)
            T_mat = np.zeros((E, E), dtype=np.float64)  # T[a, b] = mean delta logP(b) when steering a
            for a_idx in range(E):
                sv = torch.tensor(unit_vecs[a_idx] * scale, dtype=torch.float32)
                steered_lp = eval_steering_probs(eval_prompts, hook_layer_idx=li, steer_vec=sv)
                T_mat[a_idx] = (steered_lp - base_lp).mean(axis=0)

            # Column-centered & raw causal transfer analysis
            self_boost = float(np.mean(np.diag(T_mat)))
            self_top1 = float(np.mean(np.argmax(T_mat, axis=1) == np.arange(E)))
            # Off-diagonal transfer correlation with -CD and -Angle (higher transfer = closer on circumplex!)
            causal_cd_r = float(pearsonr(cd_mat[off_mask], -T_mat[off_mask])[0])
            causal_ang_r = float(pearsonr(ang_mat[off_mask], -T_mat[off_mask])[0])
            causal_winpol_r = float(pearsonr(ang_mat[same_pol], -T_mat[same_pol])[0])
            static_vs_causal_r = float(pearsonr(static_sim[off_mask], T_mat[off_mask])[0])
            # Asymmetry index: ||T - T^T||_F / ||T||_F (off-diagonal)
            T_off = T_mat * off_mask
            asym = float(np.linalg.norm(T_off - T_off.T) / max(np.linalg.norm(T_off), 1e-12))

            # Symmetrized transfer matrix CD-r
            T_sym = 0.5 * (T_mat + T_mat.T)
            causal_sym_cd_r = float(pearsonr(cd_mat[iu_off], -T_sym[iu_off])[0])

            # Adjacent (+-30 deg) vs Opposite (180 deg) causal transfer!
            adj_m = (ang_mat == 1.0) & off_mask
            opp_m = (ang_mat == 6.0) & off_mask
            adj_shift = float(np.mean(T_mat[adj_m]))
            opp_shift = float(np.mean(T_mat[opp_m]))

            causal_by_beta[str(beta)] = {
                "scale": scale,
                "self_boost": self_boost,
                "self_top1_rate": self_top1,
                "causal_cd_r": causal_cd_r,
                "causal_sym_cd_r": causal_sym_cd_r,
                "causal_ang_r": causal_ang_r,
                "causal_winpol_r": causal_winpol_r,
                "static_vs_causal_r": static_vs_causal_r,
                "asymmetry_ratio": asym,
                "adj_shift": adj_shift,
                "opp_shift": opp_shift,
                "T_mat": T_mat.tolist(),
            }
            print(
                f"  L{li} beta={beta}: self_top1={self_top1:.2f} self_boost={self_boost:+.2f} "
                f"| causal_CD-r={causal_cd_r:.3f} (sym={causal_sym_cd_r:.3f}) causal_Ang-r={causal_ang_r:.3f} "
                f"causal_WinPol={causal_winpol_r:.3f} | static_vs_causal={static_vs_causal_r:.3f} "
                f"| adj={adj_shift:+.2f} opp={opp_shift:+.2f} asym={asym:.3f}",
                flush=True,
            )

        # Part B2: Dual-Perspective Appraisal Minimal Pairs (same trigger, Person A vs Person B!)
        prompts_A = [f'Scene: "{s}"\nThe emotion felt by {a} is' for s, a, _, _, _ in DUAL_PERSPECTIVE_SCENES]
        prompts_B = [f'Scene: "{s}"\nThe emotion felt by {b} is' for s, _, _, b, _ in DUAL_PERSPECTIVE_SCENES]
        H_A = get_last_token_hiddens(model, tok, prompts_A, li, batch_size=32, device=device)
        H_B = get_last_token_hiddens(model, tok, prompts_B, li, batch_size=32, device=device)
        # Project onto centered emotion centroids (unit_vecs)
        HA_c = l2_normalize(H_A - global_mu)
        HB_c = l2_normalize(H_B - global_mu)
        # Check whether (H_A - H_B) aligns with (v_{emoA} - v_{emoB})!
        delta_h = l2_normalize(H_A - H_B)
        label2i = {l: idx for idx, l in enumerate(present)}
        delta_v = l2_normalize(np.stack([unit_vecs[label2i[ea]] - unit_vecs[label2i[eb]] for _, _, ea, _, eb in DUAL_PERSPECTIVE_SCENES], axis=0))
        pair_cos = np.sum(delta_h * delta_v, axis=1)
        # Check nearest-centroid accuracy on Person A and Person B + polarity flip accuracy
        sim_A = HA_c @ unit_vecs.T
        sim_B = HB_c @ unit_vecs.T
        acc_A = float(np.mean([present[np.argmax(sim_A[i])] == DUAL_PERSPECTIVE_SCENES[i][2] for i in range(len(DUAL_PERSPECTIVE_SCENES))]))
        acc_B = float(np.mean([present[np.argmax(sim_B[i])] == DUAL_PERSPECTIVE_SCENES[i][4] for i in range(len(DUAL_PERSPECTIVE_SCENES))]))
        # Polarity accuracy (is Person A closer to their emotion than Person B's emotion, and vice versa?)
        correct_bind_A = float(np.mean([sim_A[i, label2i[ea]] > sim_A[i, label2i[eb]] for i, (_, _, ea, _, eb) in enumerate(DUAL_PERSPECTIVE_SCENES)]))
        correct_bind_B = float(np.mean([sim_B[i, label2i[eb]] > sim_B[i, label2i[ea]] for i, (_, _, ea, _, eb) in enumerate(DUAL_PERSPECTIVE_SCENES)]))
        # Cosine similarity between H_A and H_B BEFORE vs AFTER centering (measures how much shared trigger dominates!)
        raw_ab_cos = float(np.mean(np.sum(l2_normalize(H_A) * l2_normalize(H_B), axis=1)))
        cen_ab_cos = float(np.mean(np.sum(HA_c * HB_c, axis=1)))
        # Next-token prediction accuracy on Person A vs Person B (behavioral binding!)
        lp_A = eval_steering_probs(prompts_A, hook_layer_idx=li, steer_vec=None)
        lp_B = eval_steering_probs(prompts_B, hook_layer_idx=li, steer_vec=None)
        beh_bind_A = float(np.mean([lp_A[i, label2i[ea]] > lp_A[i, label2i[eb]] for i, (_, _, ea, _, eb) in enumerate(DUAL_PERSPECTIVE_SCENES)]))
        beh_bind_B = float(np.mean([lp_B[i, label2i[eb]] > lp_B[i, label2i[ea]] for i, (_, _, ea, _, eb) in enumerate(DUAL_PERSPECTIVE_SCENES)]))

        appraisal_res = {
            "delta_h_vs_delta_v_cos": float(np.mean(pair_cos)),
            "nc_acc_A": acc_A,
            "nc_acc_B": acc_B,
            "rep_bind_A": correct_bind_A,
            "rep_bind_B": correct_bind_B,
            "beh_bind_A": beh_bind_A,
            "beh_bind_B": beh_bind_B,
            "raw_AB_cos": raw_ab_cos,
            "cen_AB_cos": cen_ab_cos,
        }
        print(
            f"  [Dual-Appraisal L{li}] delta_cos={appraisal_res['delta_h_vs_delta_v_cos']:.3f} "
            f"| rep_bind=({correct_bind_A:.2f},{correct_bind_B:.2f}) beh_bind=({beh_bind_A:.2f},{beh_bind_B:.2f}) "
            f"| cen_AB_cos={cen_ab_cos:+.3f} | W_U_spec_rank={mean_rank_U:.3f} (bot50%={bot50pct_U:.3f})",
            flush=True,
        )

        layer_results[str(li)] = {
            "mean_norm": mean_norm,
            "static_cd_r": static_cd_r,
            "static_ang_r": static_ang_r,
            "static_winpol_r": static_winpol_r,
            "static_sim": static_sim.tolist(),
            "spectral_W_U": {
                "mean_pc_rank": mean_rank_U,
                "top10pct_energy": top10pct_U,
                "bot50pct_energy": bot50pct_U,
                "log_ev_diff_vs_iso": vec_log_ev_U - iso_log_ev_U,
            },
            "causal_by_beta": causal_by_beta,
            "dual_appraisal": appraisal_res,
        }

    out = {
        "model_name": args.model_name,
        "num_layers": n_layers,
        "label_order": present,
        "elapsed_sec": time.time() - t0,
        "layers": layer_results,
    }
    with open(os.path.join(args.out_dir, "causal_appraisal_results.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved causal & appraisal results to {args.out_dir} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
