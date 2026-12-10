"""
Exp 18 (Round 5, Parallel Direction B — Task-Dependent Concept Geometry Audit):
Rigorously disentangles true task-driven conceptual geometry reorganization from
prompt-format / readout-position / per-condition-PCA confounders (auditing Exp 02!).

Evaluates the EXACT SAME 600 Emolit-12 test sentences (50/class) across 10 controlled
task/prompt conditions on Qwen2.5-3B-Instruct (L24, L30, L34) and SmolLM2-1.7B-Instruct (L18, L24):
  1. raw_text_end        (raw sentence, last token)
  2. ctrl_topic          (IDENTICAL scaffold & readout slot, non-emotion topic task!)
  3. ctrl_syntax         (IDENTICAL scaffold & readout slot, syntactic tense task!)
  4. task_single_emo     (primary emotion)
  5. task_multi_emo      (all simultaneous emotions — does PR_c expand?)
  6. task_valence        (sentiment polarity pos/neg — does 2D circle collapse to 1D line?)
  7. task_arousal        (emotional intensity calm/intense — does arousal rotate to PC1?)
  8. persp_experience    (writer's internal felt emotion — EMNLP 2026!)
  9. persp_expression    (writer's outward expressed emotion — EMNLP 2026!)
 10. persp_perception    (reader's perceived emotion — EMNLP 2026!)

Evaluates EVERY condition in:
  - Native centered / ABTT-3 / ABTT-10 coordinates (VM, CD-r, Ang-r, WinPol, Tau, Proc R², PR_c, PC1%, Val/Aro LOO-R²)
  - FIXED SHARED COORDINATE BASIS fit on task_single_emo (shared 2D energy fraction, shared 2D CD-r & Proc R²)
  - Full 10x10 Centroid Linear CKA & 2D Subspace Principal Angles (deg) across all 10 conditions!
"""
import json, os, time
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from scipy.linalg import subspace_angles

from metrics import (
    ECM12_ANGLES, ECM12_POLARITY, NRC_VAD_12, compute_geometry_metrics, l2_normalize
)
from sklearn.linear_model import Ridge
from exp02_pretrained_probe import apply_transform

TASK_TEMPLATES = {
    "raw_text_end": lambda t: t,
    "ctrl_topic": lambda t: f'Text: "{t}"\nThe main topic discussed in this text is',
    "ctrl_syntax": lambda t: f'Text: "{t}"\nThe grammatical tense used in this text is',
    "task_single_emo": lambda t: f'Text: "{t}"\nThe primary emotion expressed in this text is',
    "task_multi_emo": lambda t: f'Text: "{t}"\nList all emotions simultaneously present in this text:',
    "task_valence": lambda t: f'Text: "{t}"\nThe overall sentiment polarity (positive or negative) is',
    "task_arousal": lambda t: f'Text: "{t}"\nThe emotional arousal intensity (calm or intense) is',
    "persp_experience": lambda t: f'Text: "{t}"\nThe internal emotion actually felt by the writer is',
    "persp_expression": lambda t: f'Text: "{t}"\nThe outward emotion explicitly expressed in the text is',
    "persp_perception": lambda t: f'Text: "{t}"\nThe emotion that a reader would feel reading this text is',
}


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    K = Xc @ Xc.T
    L = Yc @ Yc.T
    num = np.sum(K * L)
    den = np.sqrt(np.sum(K * K) * np.sum(L * L)) + 1e-12
    return float(num / den)


def run_model_exp18(model_name: str, probe_layers: list, main_layer: int, device: torch.device, texts, labels, present):
    print(f"\n==================== EXP 18: {model_name} (layers={probe_layers}, main=L{main_layer}) ====================", flush=True)
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16).to(device).eval()

    y_arr = np.asarray(labels)
    task_names = list(TASK_TEMPLATES.keys())

    @torch.no_grad()
    def extract_all_layers(prompts, bs=48):
        out_d = {l: [] for l in probe_layers}
        for i in range(0, len(prompts), bs):
            enc = tok(prompts[i:i + bs], padding=True, truncation=True, max_length=160, return_tensors="pt").to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                hs = model(**enc, output_hidden_states=True).hidden_states
            for l in probe_layers:
                out_d[l].append(hs[l][:, -1, :].float().cpu().numpy())
        return {l: np.concatenate(v, 0) for l, v in out_d.items()}

    H_tasks = {}
    for tname, tmpl in TASK_TEMPLATES.items():
        prompts = [tmpl(t) for t in texts]
        H_tasks[tname] = extract_all_layers(prompts)

    del model; torch.cuda.empty_cache()

    results_by_layer = {}
    for l in probe_layers:
        print(f"\n--- Layer L{l:02d} ---", flush=True)
        # Fit FIXED SHARED BASIS on task_single_emo centered representations!
        H_ref = H_tasks["task_single_emo"][l]
        mu_ref = H_ref.mean(axis=0, keepdims=True)
        X_ref = H_ref - mu_ref
        C_ref = np.stack([X_ref[y_arr == e].mean(axis=0) for e in present], axis=0)
        U2_ref = PCA(n_components=2, random_state=42).fit(C_ref).components_  # [2, D]
        U3_ref = PCA(n_components=3, random_state=42).fit(X_ref).components_  # [3, D]

        layer_out = {"tasks": {}, "cka_centroids": {}, "principal_angles_deg": {}}
        centroids_map = {}
        u2_map = {}

        for tname in task_names:
            Ht = H_tasks[tname][l]
            Xc = Ht - Ht.mean(axis=0, keepdims=True)
            C = np.stack([Xc[y_arr == e].mean(axis=0) for e in present], axis=0)
            centroids_map[tname] = C
            pca_c = PCA(n_components=min(11, len(present) - 1), random_state=42).fit(C)
            u2_map[tname] = pca_c.components_[:2]
            pc1_frac = float(pca_c.explained_variance_ratio_[0])
            pc2_frac = float(pca_c.explained_variance_ratio_[1])

            # 1. Native centered metrics
            m_cen, _, _ = compute_geometry_metrics(Xc, labels, None, None, angle_map=ECM12_ANGLES, polarity_map=ECM12_POLARITY, seed=42)
            # 2. Native ABTT-3 & ABTT-10 CD-r
            X_a3 = apply_transform(Ht, Ht, "abtt_3")
            X_a10 = apply_transform(Ht, Ht, "abtt_10")
            m_a3, _, _ = compute_geometry_metrics(X_a3, labels, None, None, angle_map=ECM12_ANGLES, polarity_map=ECM12_POLARITY, seed=42)
            m_a10, _, _ = compute_geometry_metrics(X_a10, labels, None, None, angle_map=ECM12_ANGLES, polarity_map=ECM12_POLARITY, seed=42)

            # 3. 4-fold linear probe accuracy (fast L2-LR)
            lp_acc = float(np.mean(cross_val_score(LogisticRegression(C=1.0, max_iter=200), l2_normalize(Xc), labels, cv=4)))

            # 4. FIXED SHARED BASIS projection (project THIS task's centered activations into task_single_emo's U2_ref!)
            Z2_shared = Xc @ U2_ref.T  # [N, 2]
            C2_shared = C @ U2_ref.T   # [12, 2]
            shared_2d_var_frac = float(np.sum(C2_shared ** 2) / (np.sum(C ** 2) + 1e-12))
            m_sh, _, _ = compute_geometry_metrics(Z2_shared, labels, None, None, angle_map=ECM12_ANGLES, polarity_map=ECM12_POLARITY, seed=42)

            # Also check FIXED SHARED ABTT-3 (removing task_single_emo's Top-3 PCs U3_ref from THIS task!)
            X_sh_a3 = Xc - (Xc @ U3_ref.T) @ U3_ref
            m_sh_a3, _, _ = compute_geometry_metrics(X_sh_a3, labels, None, None, angle_map=ECM12_ANGLES, polarity_map=ECM12_POLARITY, seed=42)

            # Principal angles between this task's 2D centroid plane and task_single_emo's 2D plane
            p_ang = np.rad2deg(subspace_angles(u2_map[tname].T, U2_ref.T))

            # Centroid LOO Ridge R² for Valence & Arousal (from NRC_VAD_12)
            Cn = l2_normalize(C)
            val_y_c = np.array([NRC_VAD_12[e][0] for e in present], dtype=np.float64)
            aro_y_c = np.array([NRC_VAD_12[e][1] for e in present], dtype=np.float64)
            def loo_r2(X_c, y_c):
                preds = []
                for i_l in range(len(y_c)):
                    m = np.arange(len(y_c)) != i_l
                    preds.append(float(Ridge(alpha=1.0).fit(X_c[m], y_c[m]).predict(X_c[i_l:i_l+1])[0]))
                preds = np.array(preds)
                return float(1.0 - np.sum((y_c - preds) ** 2) / (np.sum((y_c - y_c.mean()) ** 2) + 1e-12))
            val_loo_r2 = loo_r2(Cn, val_y_c)
            aro_loo_r2 = loo_r2(Cn, aro_y_c)
            # Also check correlation of PC1 of centroids with Valence vs Arousal!
            pc1_coords = pca_c.transform(C)[:, 0]
            pc1_val_abs_r = float(abs(np.corrcoef(pc1_coords, val_y_c)[0, 1]))
            pc1_aro_abs_r = float(abs(np.corrcoef(pc1_coords, aro_y_c)[0, 1]))

            rec = {
                "vm": m_cen["v_measure"],
                "lp_acc": lp_acc,
                "cd_r": m_cen["cd_r_off"],
                "ang_r": m_cen["angle_r_off"],
                "winpol_r": m_cen["within_pol_angle_r"],
                "tau": m_cen["cyclic_kendall_tau"],
                "proc_r2": m_cen["procrustes_r2"],
                "pr_c": m_cen["pr_centroids"],
                "pc1_frac": pc1_frac,
                "pc2_frac": pc2_frac,
                "val_loo_r2": val_loo_r2,
                "aro_loo_r2": aro_loo_r2,
                "pc1_val_abs_r": pc1_val_abs_r,
                "pc1_aro_abs_r": pc1_aro_abs_r,
                "abtt3_cd_r": m_a3["cd_r_off"],
                "abtt10_cd_r": m_a10["cd_r_off"],
                "shared_2d_energy_frac": shared_2d_var_frac,
                "shared_2d_cd_r": m_sh["cd_r_off"],
                "shared_2d_proc_r2": m_sh["procrustes_r2"],
                "shared_abtt3_cd_r": m_sh_a3["cd_r_off"],
                "p_angle1_deg": float(p_ang[0]),
                "p_angle2_deg": float(p_ang[1]),
            }
            layer_out["tasks"][tname] = rec
            if l == main_layer:
                print(
                    f"  [{tname:16s}] VM={rec['vm']:.3f} LP={rec['lp_acc']:.3f} | CD={rec['cd_r']:+.3f} WinP={rec['winpol_r']:+.3f} Tau={rec['tau']:.2f} Proc={rec['proc_r2']:.2f} "
                    f"| PRc={rec['pr_c']:.2f} PC1={rec['pc1_frac']:.2f} (V={rec['val_loo_r2']:.2f},A={rec['aro_loo_r2']:.2f}) "
                    f"| A3={rec['abtt3_cd_r']:+.2f} A10={rec['abtt10_cd_r']:+.2f} | Shared2D(E={rec['shared_2d_energy_frac']:.2f},CD={rec['shared_2d_cd_r']:+.2f},θ={rec['p_angle1_deg']:4.1f}°/{rec['p_angle2_deg']:4.1f}°)",
                    flush=True,
                )

        # Full 10x10 CKA & mean principal angle matrix at main_layer
        if l == main_layer:
            cka_mat = np.zeros((len(task_names), len(task_names)))
            ang_mat = np.zeros((len(task_names), len(task_names)))
            for i, ti in enumerate(task_names):
                for j, tj in enumerate(task_names):
                    cka_mat[i, j] = linear_cka(centroids_map[ti], centroids_map[tj])
                    ang_mat[i, j] = float(np.mean(np.rad2deg(subspace_angles(u2_map[ti].T, u2_map[tj].T))))
            layer_out["cka_centroids"] = cka_mat.tolist()
            layer_out["principal_angles_deg"] = ang_mat.tolist()
            layer_out["task_order"] = task_names

        results_by_layer[str(l)] = layer_out

    return {"model_name": model_name, "main_layer": main_layer, "layers": results_by_layer}


def main():
    out_dir = "/mnt/sda/ubuntu/lkx/papers/paper_con5/experiments/exp18_task_controlled_geom"
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()

    present = sorted(ECM12_ANGLES.keys(), key=lambda l: ECM12_ANGLES[l])
    te_df = pd.read_csv("/mnt/sda/ubuntu/lkx/papers/paper_con5/seed_paper/EmpiricalCircumplexModel/dataset/emolit_12labels_test.csv")
    sub = pd.concat([te_df[te_df["sentiment"] == l].sample(n=50, random_state=42) for l in present], ignore_index=True)
    texts = sub["text"].tolist()
    labels = sub["sentiment"].tolist()

    out = {
        "qwen25_3b_inst": run_model_exp18("Qwen/Qwen2.5-3B-Instruct", [24, 30, 34, 36], 30, device, texts, labels, present),
        "smollm2_1.7b_inst": run_model_exp18("HuggingFaceTB/SmolLM2-1.7B-Instruct", [18, 22, 24], 24, device, texts, labels, present),
    }
    path = os.path.join(out_dir, "exp18_task_controlled_geom.json")
    with open(path, "w") as f:
        json.dump({"elapsed_sec": time.time() - t0, "models": out}, f, indent=2)
    print(f"\nSaved Exp 18 results to {path} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
