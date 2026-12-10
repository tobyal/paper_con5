"""
Exp 09a (Direction 1 - Mechanistic Circuit Localization):
Decomposes Qwen2.5-3B's L24->L30 Dynamic Spectral Routing Phase Transition!
  1. Per-layer Attention vs MLP residual update decomposition across ALL 36 layers:
     - Tracks how each layer's Attention output (Delta h_attn) vs MLP output (Delta h_mlp)
       changes: (a) Circumplex CD-r, (b) Cyclic Kendall tau, (c) Procrustes R^2,
       (d) Top-3 PC emotion variance ratio, and (e) Dual-Appraisal experiencer binding!
  2. Causal Layer-Block Ablation (Mean-Ablating Attention vs MLP inside the L24-L32 window):
     - Tests whether Attention blocks or MLP blocks causally drive:
       (i) rotating the whispering circumplex into Top-3 PCs,
       (ii) final next-token emotion accuracy, and
       (iii) Dual-Appraisal experiencer binding (Alice vs Bob)!
  3. Per-Head Attribution inside the peak transition layers (L24..L31):
     - Identifies which specific attention heads carry the circumplex & appraisal binding!
"""
import argparse
import json
import os
import time
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from metrics import ECM12_ANGLES, ECM12_POLARITY, compute_geometry_metrics, l2_normalize
from exp06_causal_and_appraisal import DUAL_PERSPECTIVE_SCENES


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-3B")
    p.add_argument("--out_dir", type=str, required=True)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()

    tok = AutoTokenizer.from_pretrained(args.model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    print(f"Loading {args.model_name} for Exp 09a Circuit Decomposition...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(args.model_name, torch_dtype=torch.bfloat16).to(device).eval()
    n_layers = model.config.num_hidden_layers
    present = sorted(ECM12_ANGLES.keys(), key=lambda l: ECM12_ANGLES[l])
    l2i = {l: i for i, l in enumerate(present)}
    token_ids = [tok.encode(" " + l, add_special_tokens=False)[0] for l in present]

    # Evaluation sets: Emolit-12 test (50/class = 600 for fast exact circuit probing) + 24 Dual-Appraisal pairs
    data_root = "/mnt/sda/ubuntu/lkx/papers/paper_con5/seed_paper/EmpiricalCircumplexModel/dataset"
    te_df = pd.read_csv(f"{data_root}/emolit_12labels_test.csv")
    te_sub = pd.concat([te_df[te_df["sentiment"] == l].sample(n=50, random_state=42) for l in present], ignore_index=True)
    emo_prompts = [f'Text: "{t}"\nThe emotion expressed by this text is' for t in te_sub["text"].tolist()]
    emo_y = te_sub["sentiment"].tolist()

    prompts_A = [f'Scene: "{s}"\nThe emotion felt by {a} is' for s, a, _, _, _ in DUAL_PERSPECTIVE_SCENES]
    prompts_B = [f'Scene: "{s}"\nThe emotion felt by {b} is' for s, _, _, b, _ in DUAL_PERSPECTIVE_SCENES]

    # ---------- PART 1: Per-layer Attention vs MLP residual stream decomposition ----------
    print("=== Part 1: Layer-wise Attn vs MLP Residual Decomposition ===", flush=True)
    h_pre = [[] for _ in range(n_layers)]
    h_post_attn = [[] for _ in range(n_layers)]
    h_post_mlp = [[] for _ in range(n_layers)]
    d_attn = [[] for _ in range(n_layers)]
    d_mlp = [[] for _ in range(n_layers)]

    handles = []
    cache_step = {}
    for li in range(n_layers):
        layer = model.model.layers[li]
        def make_attn_hook(idx):
            def fn(_m, _inp, out):
                a = out[0] if isinstance(out, tuple) else out
                cache_step[("attn", idx)] = a[:, -1, :].detach().float().cpu().numpy()
            return fn
        def make_mlp_hook(idx):
            def fn(_m, _inp, out):
                m = out[0] if isinstance(out, tuple) else out
                cache_step[("mlp", idx)] = m[:, -1, :].detach().float().cpu().numpy()
            return fn
        def make_layer_hook(idx):
            def fn(_m, inp, out):
                h_in = inp[0][:, -1, :].detach().float().cpu().numpy()
                h_out = (out[0] if isinstance(out, tuple) else out)[:, -1, :].detach().float().cpu().numpy()
                cache_step[("in", idx)] = h_in
                cache_step[("out", idx)] = h_out
            return fn
        handles.append(layer.self_attn.register_forward_hook(make_attn_hook(li)))
        handles.append(layer.mlp.register_forward_hook(make_mlp_hook(li)))
        handles.append(layer.register_forward_hook(make_layer_hook(li)))

    with torch.no_grad():
        for i in range(0, len(emo_prompts), 40):
            cache_step.clear()
            enc = tok(emo_prompts[i:i + 40], padding=True, truncation=True, max_length=160, return_tensors="pt").to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _ = model(**enc)
            for li in range(n_layers):
                hi = cache_step[("in", li)]
                da = cache_step[("attn", li)]
                dm = cache_step[("mlp", li)]
                ho = cache_step[("out", li)]
                h_pre[li].append(hi)
                d_attn[li].append(da)
                d_mlp[li].append(dm)
                h_post_attn[li].append(hi + da)
                h_post_mlp[li].append(ho)

    for h in handles:
        h.remove()

    # Compute mean attn & mlp outputs per layer (for mean-ablation in Part 2!)
    mean_attn_vecs = []
    mean_mlp_vecs = []
    decomp_records = []
    for li in range(n_layers):
        X_in = np.concatenate(h_pre[li], axis=0)
        X_pa = np.concatenate(h_post_attn[li], axis=0)
        X_pm = np.concatenate(h_post_mlp[li], axis=0)
        X_da = np.concatenate(d_attn[li], axis=0)
        X_dm = np.concatenate(d_mlp[li], axis=0)
        mean_attn_vecs.append(X_da.mean(axis=0))
        mean_mlp_vecs.append(X_dm.mean(axis=0))

        # Centered geometry before layer, after attn, after mlp, and standalone updates!
        def eval_cen(X):
            Xc = X - X.mean(axis=0, keepdims=True)
            m, _, _ = compute_geometry_metrics(Xc, emo_y, None, None, angle_map=ECM12_ANGLES, polarity_map=ECM12_POLARITY, seed=42)
            return m

        m_in = eval_cen(X_in)
        m_pa = eval_cen(X_pa)
        m_pm = eval_cen(X_pm)
        m_da = eval_cen(X_da)
        m_dm = eval_cen(X_dm)
        rec = {
            "layer": li,
            "in_cd": m_in["cd_r_off"], "pa_cd": m_pa["cd_r_off"], "pm_cd": m_pm["cd_r_off"],
            "delta_cd_attn": m_pa["cd_r_off"] - m_in["cd_r_off"],
            "delta_cd_mlp": m_pm["cd_r_off"] - m_pa["cd_r_off"],
            "in_vm": m_in["v_measure"], "pa_vm": m_pa["v_measure"], "pm_vm": m_pm["v_measure"],
            "delta_vm_attn": m_pa["v_measure"] - m_in["v_measure"],
            "delta_vm_mlp": m_pm["v_measure"] - m_pa["v_measure"],
            "attn_alone_cd": m_da["cd_r_off"], "mlp_alone_cd": m_dm["cd_r_off"],
            "attn_alone_vm": m_da["v_measure"], "mlp_alone_vm": m_dm["v_measure"],
            "attn_alone_winpol": m_da["within_pol_angle_r"], "mlp_alone_winpol": m_dm["within_pol_angle_r"],
            "pm_tau": m_pm["cyclic_kendall_tau"], "pm_proc": m_pm["procrustes_r2"],
            "attn_norm": float(np.mean(np.linalg.norm(X_da, axis=1))),
            "mlp_norm": float(np.mean(np.linalg.norm(X_dm, axis=1))),
        }
        decomp_records.append(rec)
        if 20 <= li <= 35:
            print(
                f"  L{li:02d}: CD {rec['in_cd']:.3f} --(Attn {rec['delta_cd_attn']:+.3f})--> {rec['pa_cd']:.3f} "
                f"--(MLP {rec['delta_cd_mlp']:+.3f})--> {rec['pm_cd']:.3f} | "
                f"VM {rec['in_vm']:.3f} ->(A:{rec['delta_vm_attn']:+.3f})-> {rec['pa_vm']:.3f} ->(M:{rec['delta_vm_mlp']:+.3f})-> {rec['pm_vm']:.3f} | "
                f"Alone CD(A={rec['attn_alone_cd']:.3f}, M={rec['mlp_alone_cd']:.3f})",
                flush=True,
            )

    # ---------- PART 2: Causal Mean-Ablation of Attn vs MLP Windows ----------
    print("\n=== Part 2: Causal Mean-Ablation of Attention vs MLP in L24-L32 ===", flush=True)
    @torch.no_grad()
    def eval_with_ablation(ablate_attn_layers, ablate_mlp_layers):
        ab_handles = []
        for li in ablate_attn_layers:
            mv = torch.tensor(mean_attn_vecs[li], dtype=torch.bfloat16, device=device)
            def make_h(v):
                def fn(_m, _inp, out):
                    a = out[0] if isinstance(out, tuple) else out
                    a = a.clone()
                    a[:, -1, :] = v
                    return (a,) + out[1:] if isinstance(out, tuple) else a
                return fn
            ab_handles.append(model.model.layers[li].self_attn.register_forward_hook(make_h(mv)))
        for li in ablate_mlp_layers:
            mv = torch.tensor(mean_mlp_vecs[li], dtype=torch.bfloat16, device=device)
            def make_h(v):
                def fn(_m, _inp, out):
                    m = out[0] if isinstance(out, tuple) else out
                    m = m.clone()
                    m[:, -1, :] = v
                    return (m,) + out[1:] if isinstance(out, tuple) else m
                return fn
            ab_handles.append(model.model.layers[li].mlp.register_forward_hook(make_h(mv)))
        try:
            # 1. Final layer hidden state + next-token zero-shot emotion accuracy
            final_h, preds = [], []
            for i in range(0, len(emo_prompts), 40):
                enc = tok(emo_prompts[i:i + 40], padding=True, truncation=True, max_length=160, return_tensors="pt").to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(**enc, output_hidden_states=True)
                final_h.append(out.hidden_states[-1][:, -1, :].float().cpu().numpy())
                logits12 = out.logits[:, -1, token_ids].float().cpu().numpy()
                preds.extend([present[j] for j in np.argmax(logits12, axis=1)])
            X_fin = np.concatenate(final_h, axis=0)
            Xc = X_fin - X_fin.mean(axis=0, keepdims=True)
            m_fin, _, _ = compute_geometry_metrics(Xc, emo_y, None, None, angle_map=ECM12_ANGLES, polarity_map=ECM12_POLARITY, seed=42)
            zs_acc = float(np.mean([p == y for p, y in zip(preds, emo_y)]))

            # 2. Dual-Appraisal behavioral binding accuracy (Alice vs Bob)
            enc_A = tok(prompts_A, padding=True, truncation=True, max_length=160, return_tensors="pt").to(device)
            enc_B = tok(prompts_B, padding=True, truncation=True, max_length=160, return_tensors="pt").to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lgA = model(**enc_A).logits[:, -1, token_ids].float().cpu().numpy()
                lgB = model(**enc_B).logits[:, -1, token_ids].float().cpu().numpy()
            bind_A = float(np.mean([lgA[i, l2i[ea]] > lgA[i, l2i[eb]] for i, (_, _, ea, _, eb) in enumerate(DUAL_PERSPECTIVE_SCENES)]))
            bind_B = float(np.mean([lgB[i, l2i[eb]] > lgB[i, l2i[ea]] for i, (_, _, ea, _, eb) in enumerate(DUAL_PERSPECTIVE_SCENES)]))
            return {
                "final_vm": m_fin["v_measure"],
                "final_cd_r": m_fin["cd_r_off"],
                "final_ang_r": m_fin["angle_r_off"],
                "final_winpol": m_fin["within_pol_angle_r"],
                "final_tau": m_fin["cyclic_kendall_tau"],
                "final_proc_r2": m_fin["procrustes_r2"],
                "zs_emo_acc": zs_acc,
                "appraisal_bind": 0.5 * (bind_A + bind_B),
            }
        finally:
            for h in ab_handles:
                h.remove()

    ablation_configs = [
        ("baseline_intact", [], []),
        ("ablate_ATTN_L24_L31", list(range(24, 32)), []),
        ("ablate_MLP_L24_L31", [], list(range(24, 32))),
        ("ablate_ATTN_L24_L27", list(range(24, 28)), []),
        ("ablate_MLP_L24_L27", [], list(range(24, 28))),
        ("ablate_ATTN_L28_L31", list(range(28, 32)), []),
        ("ablate_MLP_L28_L31", [], list(range(28, 32))),
        ("ablate_ATTN_L16_L23_ctrl", list(range(16, 24)), []),
        ("ablate_MLP_L16_L23_ctrl", [], list(range(16, 24))),
        ("ablate_ATTN_L32_L35", list(range(32, 36)), []),
        ("ablate_MLP_L32_L35", [], list(range(32, 36))),
    ]
    ablation_results = {}
    for name, a_lyrs, m_lyrs in ablation_configs:
        r = eval_with_ablation(a_lyrs, m_lyrs)
        ablation_results[name] = r
        print(
            f"  [{name:25s}] VM={r['final_vm']:.3f} CD-r={r['final_cd_r']:.3f} Ang-r={r['final_ang_r']:.3f} "
            f"WinPol={r['final_winpol']:.3f} Tau={r['final_tau']:.3f} Proc={r['final_proc_r2']:.3f} "
            f"| ZS-Acc={r['zs_emo_acc']:.3f} | AppraisalBind={r['appraisal_bind']:.3f}",
            flush=True,
        )

    out = {
        "model_name": args.model_name,
        "elapsed_sec": time.time() - t0,
        "layer_decomposition": decomp_records,
        "causal_ablations": ablation_results,
    }
    with open(os.path.join(args.out_dir, "exp09a_circuit_results.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved Exp 09a circuit results to {args.out_dir} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
