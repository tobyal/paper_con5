"""
Exp 24 (Round 6, Parallel Dir B x Dir E — Coupling Exp 18's 85° Task Rotation with Exp 19's Circuit):
Are Exp 18's Task-Driven 85° Subspace Rotation and Exp 19's Shared Top-16 / L28 KV-1 Heads the SAME Circuit?

Uses the EXACT Split-A selected head sets saved by Exp 19 (ZERO data leakage) and evaluates strictly on
held-out Split-B Emolit-12 sentences (300 sentences, 25/class) on Qwen2.5-3B-Instruct:

Part A — Causal Ablation of Shared Heads & L28 KV-1 Across 5 Tasks:
  Ablate {Intact, Energy-Matched 16h, NormFree Top-16, SplitA Top-16 Shared, L28 KV0, L28 KV1,
  GQA Bus 24h, GQA Anti-Bus 24h} across:
    {task_single_emo, task_valence, task_arousal, task_multi_emo, persp_experience}.
  Tests whether Top-16 Shared / L28 KV-1 specifically drive Valence 1D collapse, Arousal 85° rotation,
  Multi-Emo rank expansion, and Experience-vs-Expression perspective separation!

Part B — Cross-Task Activation Patching (Attention vs. MLP across all 36 layers + GQA KV-Groups L20..L33):
  On the EXACT SAME 60 held-out Split-B sentences:
    1. Pair 1 (Arousal -> Valence): Patch final-token Attn vs MLP from task_arousal into task_valence
       and measure BOTH L30 Geometric Rotation Transfer (towards Arousal's 85°-rotated subspace)
       AND Behavioral Readout Flip (arousal vs valence next-token logits).
    2. Pair 2 (Expression -> Experience): Patch final-token Attn vs MLP from persp_expression into
       persp_experience and measure L30 Circumplex Recovery & Perspective-Geometry Transfer!
"""
import json, os, time
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from scipy.linalg import subspace_angles

from metrics import ECM12_ANGLES, ECM12_POLARITY, NRC_VAD_12, compute_geometry_metrics, l2_normalize

TASKS_5 = {
    "task_single_emo": lambda t: f'Text: "{t}"\nThe primary emotion expressed in this text is',
    "task_valence": lambda t: f'Text: "{t}"\nThe overall sentiment polarity (positive or negative) of this text is',
    "task_arousal": lambda t: f'Text: "{t}"\nThe emotional intensity level (calm or intense) of this text is',
    "task_multi_emo": lambda t: f'Text: "{t}"\nList all emotions simultaneously present in this text:',
    "persp_experience": lambda t: f'Text: "{t}"\nThe actual internal emotion personally felt by the author of this text is',
    "persp_expression": lambda t: f'Text: "{t}"\nThe outward emotion explicitly expressed in the wording of this text is',
}


def compute_task_metrics(H, y_str, present, U2_ref, l2i):
    Xc = H - H.mean(0, keepdims=True)
    y_arr = np.array(y_str)
    C = np.stack([Xc[y_arr == e].mean(0) for e in present], axis=0)
    pca_c = PCA(n_components=min(11, len(present) - 1), random_state=42).fit(C)
    u2 = pca_c.components_[:2]
    ev = pca_c.explained_variance_
    pr_c = float((ev.sum() ** 2) / (np.sum(ev ** 2) + 1e-12))
    pc1_frac = float(pca_c.explained_variance_ratio_[0])

    m_cen, _, _ = compute_geometry_metrics(Xc, y_str, None, None, angle_map=ECM12_ANGLES, polarity_map=ECM12_POLARITY, seed=42)

    # Fixed shared 2D energy fraction in intact task_single_emo's basis
    C2_sh = C @ U2_ref.T
    sh2d_frac = float(np.sum(C2_sh ** 2) / (np.sum(C ** 2) + 1e-12))
    p_ang = np.rad2deg(subspace_angles(u2.T, U2_ref.T))

    # Centroid LOO-Ridge Valence & Arousal R^2
    Cn = l2_normalize(C)
    val_y = np.array([NRC_VAD_12[e][0] for e in present], dtype=np.float64)
    aro_y = np.array([NRC_VAD_12[e][1] for e in present], dtype=np.float64)
    vp, ap = [], []
    for k in range(len(present)):
        msk = np.arange(len(present)) != k
        vp.append(Ridge(alpha=1.0).fit(Cn[msk], val_y[msk]).predict(Cn[k:k + 1])[0])
        ap.append(Ridge(alpha=1.0).fit(Cn[msk], aro_y[msk]).predict(Cn[k:k + 1])[0])
    vp, ap = np.array(vp), np.array(ap)
    val_r2 = float(1.0 - np.sum((val_y - vp) ** 2) / (np.sum((val_y - val_y.mean()) ** 2) + 1e-12))
    aro_r2 = float(1.0 - np.sum((aro_y - ap) ** 2) / (np.sum((aro_y - aro_y.mean()) ** 2) + 1e-12))

    return {
        "vm": float(m_cen["v_measure"]),
        "cd_r": float(m_cen["cd_r_off"]),
        "proc_r2": float(m_cen["procrustes_r2"]),
        "winpol_r": float(m_cen["within_pol_angle_r"]),
        "pr_c": pr_c,
        "pc1_frac": pc1_frac,
        "val_loo_r2": val_r2,
        "aro_loo_r2": aro_r2,
        "shared_2d_energy": sh2d_frac,
        "angle1_to_ref_deg": float(p_ang[0]),
        "angle2_to_ref_deg": float(p_ang[1]),
    }


def make_ablation_hooks(model, head_list, head_dim):
    by_layer = {}
    for li, hi in head_list:
        by_layer.setdefault(li, []).append(hi)
    hooks = []
    for li, hlist in by_layer.items():
        def make_pre(hl):
            def _hk(_m, inp):
                x = inp[0].clone()
                for hi in hl:
                    x[:, :, hi * head_dim:(hi + 1) * head_dim] = 0.0
                return (x,)
            return _hk
        hooks.append(model.model.layers[li].self_attn.o_proj.register_forward_pre_hook(make_pre(hlist)))
    return hooks


@torch.no_grad()
def extract_l30(model, tok, prompts, focus_layer, device, batch_size=32):
    outs = []
    for i in range(0, len(prompts), batch_size):
        b = tok(prompts[i:i + batch_size], padding=True, truncation=True, max_length=160, return_tensors="pt").to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            hs = model(**b, output_hidden_states=True).hidden_states[focus_layer]
        outs.append(hs[:, -1, :].float().cpu().numpy())
    return np.concatenate(outs, 0)


def main():
    t0 = time.time()
    out_dir = "/mnt/sda/ubuntu/lkx/papers/paper_con5/experiments/exp24_task_rotation_circuit"
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load exact Split-A head sets from Exp 19 (ZERO leakage!)
    exp19_path = "/mnt/sda/ubuntu/lkx/papers/paper_con5/experiments/exp19_head_specificity_audit/exp19_head_specificity_results.json"
    d19 = json.load(open(exp19_path))
    def parse_lh(s):
        l_part, h_part = s[1:].split("H")
        return (int(l_part), int(h_part))
    top16_shared = [parse_lh(x) for x in d19["splitA_top16_shared"]]
    energy_matched = [parse_lh(x) for x in d19["splitA_energy_matched_16h"]]
    normfree_shared = [parse_lh(x) for x in d19["splitA_top16_normfree"]]

    # Build strict held-out Split-B Emolit-12 (EXACT same split rule as Exp 19: second 25 per class = 300 sentences!)
    present = sorted(ECM12_ANGLES.keys(), key=lambda l: ECM12_ANGLES[l])
    l2i = {e: i for i, e in enumerate(present)}
    te_df = pd.read_csv("/mnt/sda/ubuntu/lkx/papers/paper_con5/seed_paper/EmpiricalCircumplexModel/dataset/emolit_12labels_test.csv")
    split_b_rows = []
    for e in present:
        sub = te_df[te_df["sentiment"] == e].iloc[25:50]  # Strict Split B!
        split_b_rows.append(sub)
    df_b = pd.concat(split_b_rows, ignore_index=True)
    texts_b = df_b["text"].tolist()
    labels_b = df_b["sentiment"].tolist()

    model_id = "Qwen/Qwen2.5-3B-Instruct"
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16).to(device).eval()
    n_layers = model.config.num_hidden_layers
    n_q = model.config.num_attention_heads
    n_kv = model.config.num_key_value_heads
    head_dim = model.config.hidden_size // n_q
    gqa_sz = n_q // n_kv
    FOCUS_LAYER = 30

    def gqa_heads(li, kv_g):
        return [(li, kv_g * gqa_sz + h) for h in range(gqa_sz)]

    ablation_sets = {
        "1_intact": [],
        "3_energy_matched_16h": energy_matched,
        "5_top16_normfree_shared": normfree_shared,
        "6_top16_shared_splitA": top16_shared,
        "9_GQA_L28_KV0_8h": gqa_heads(28, 0),
        "10_GQA_L28_KV1_8h": gqa_heads(28, 1),
        "13_GQA_BUS_24h": gqa_heads(26, 0) + gqa_heads(28, 1) + gqa_heads(30, 0),
        "14_GQA_ANTIBUS_24h": gqa_heads(26, 1) + gqa_heads(28, 0) + gqa_heads(30, 1),
    }

    print("================ PART A: Causal Ablation of Shared Heads Across 5 Tasks (Held-Out Split B, N=300) ================", flush=True)
    task_list_a = ["task_single_emo", "task_valence", "task_arousal", "task_multi_emo", "persp_experience"]
    prompts_by_task = {tn: [TASKS_5[tn](t) for t in texts_b] for tn in task_list_a}

    # First extract intact task_single_emo to lock the shared 2D coordinate frame U2_ref!
    H_ref = extract_l30(model, tok, prompts_by_task["task_single_emo"], FOCUS_LAYER, device)
    Xc_ref = H_ref - H_ref.mean(0, keepdims=True)
    y_arr = np.array(labels_b)
    C_ref = np.stack([Xc_ref[y_arr == e].mean(0) for e in present], axis=0)
    U2_ref = PCA(n_components=2, random_state=42).fit(C_ref).components_  # [2, D]

    part_a = {}
    for aname, hlist in ablation_sets.items():
        part_a[aname] = {}
        hooks = make_ablation_hooks(model, hlist, head_dim)
        try:
            for tn in task_list_a:
                H = extract_l30(model, tok, prompts_by_task[tn], FOCUS_LAYER, device)
                m = compute_task_metrics(H, labels_b, present, U2_ref, l2i)
                part_a[aname][tn] = m
        finally:
            for h in hooks:
                h.remove()
        s = part_a[aname]["task_single_emo"]
        v = part_a[aname]["task_valence"]
        a = part_a[aname]["task_arousal"]
        mu = part_a[aname]["task_multi_emo"]
        ex = part_a[aname]["persp_experience"]
        print(
            f"  [{aname:24s}] Single(Proc={s['proc_r2']:.2f},Sh2D={s['shared_2d_energy']:.2f}) | "
            f"Val(VR2={v['val_loo_r2']:+.2f},PR={v['pr_c']:.2f},θ={v['angle1_to_ref_deg']:.0f}°) | "
            f"Aro(AR2={a['aro_loo_r2']:+.2f},VR2={a['val_loo_r2']:+.2f},θ={a['angle1_to_ref_deg']:.0f}°) | "
            f"Multi(PR={mu['pr_c']:.2f}) | Exp(Sh2D={ex['shared_2d_energy']:.2f},θ={ex['angle1_to_ref_deg']:.0f}°)",
            flush=True,
        )

    print("\n================ PART B: Cross-Task Activation Patching (Attn vs MLP all 36L + GQA KV-Groups L20..L31) ================", flush=True)
    # 60 held-out Split-B sentences (5 per class)
    sub_idx = []
    for i_e in range(len(present)):
        sub_idx.extend(list(range(i_e * 25, i_e * 25 + 5)))
    texts_60 = [texts_b[i] for i in sub_idx]
    labels_60 = [labels_b[i] for i in sub_idx]

    def run_cross_task_patching(pair_name, src_task, tgt_task, src_words, tgt_words):
        print(f"\n  --- Patching Pair: {pair_name} ({src_task} -> {tgt_task}, N=60 identical sentences) ---", flush=True)
        src_prompts = [TASKS_5[src_task](t) for t in texts_60]
        tgt_prompts = [TASKS_5[tgt_task](t) for t in texts_60]
        enc_src = tok(src_prompts, padding=True, truncation=True, max_length=160, return_tensors="pt").to(device)
        enc_tgt = tok(tgt_prompts, padding=True, truncation=True, max_length=160, return_tensors="pt").to(device)

        src_tids = [tok.encode(" " + w, add_special_tokens=False)[0] for w in src_words]
        tgt_tids = [tok.encode(" " + w, add_special_tokens=False)[0] for w in tgt_words]

        # Capture clean L30 representations & behavioral margins for Source and Target
        @torch.no_grad()
        def forward_l30_and_margin(enc):
            l30s, margins = [], []
            for i in range(0, len(texts_60), 20):
                sb = {k: v[i:i + 20] for k, v in enc.items()}
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(**sb, output_hidden_states=True)
                l30s.append(out.hidden_states[FOCUS_LAYER][:, -1, :].float().cpu().numpy())
                lg = out.logits[:, -1, :].float().cpu().numpy()
                m = lg[:, src_tids].mean(1) - lg[:, tgt_tids].mean(1)
                margins.append(m)
            return np.concatenate(l30s, 0), np.concatenate(margins, 0)

        H_src, m_src = forward_l30_and_margin(enc_src)
        H_tgt, m_tgt = forward_l30_and_margin(enc_tgt)
        # Task-rotation direction per sample (normalized projection from tgt -> src at L30!)
        # Also measure mean task-geometry transfer: dot(H_patched - H_tgt, H_src - H_tgt) / ||H_src - H_tgt||^2
        # AND centroid-level subspace transfer (removes shared prompt-mean offset, keeping purely conceptual rotation!)
        diff_vec = H_src - H_tgt
        diff_norm2 = np.sum(diff_vec ** 2, axis=1) + 1e-8
        H_src_c = H_src - H_src.mean(0, keepdims=True)
        H_tgt_c = H_tgt - H_tgt.mean(0, keepdims=True)
        cdiff = H_src_c - H_tgt_c
        cdiff_norm2 = np.sum(cdiff ** 2, axis=1) + 1e-8
        beh_denom = float(np.mean(m_src - m_tgt))
        print(f"    Clean behavior margin (src-tgt): src={np.mean(m_src):+.2f}, tgt={np.mean(m_tgt):+.2f}, swing={beh_denom:+.2f}", flush=True)

        # Cache Source final-token Attn output, MLP output (all layers < FOCUS_LAYER), and o_proj pre-input (L20..L29)
        patch_layers = list(range(FOCUS_LAYER))  # L0..L29 feed directly into L30!
        cache_attn = {li: [] for li in patch_layers}
        cache_mlp = {li: [] for li in patch_layers}
        gqa_layers = list(range(20, FOCUS_LAYER))
        cache_oproj = {li: [] for li in gqa_layers}
        hooks = []
        for li in patch_layers:
            blk = model.model.layers[li]
            def ma(idx):
                def _hk(_m, _inp, out):
                    h = out[0] if isinstance(out, tuple) else out
                    cache_attn[idx].append(h[:, -1, :].detach().cpu())
                return _hk
            def mm(idx):
                def _hk(_m, _inp, out):
                    h = out[0] if isinstance(out, tuple) else out
                    cache_mlp[idx].append(h[:, -1, :].detach().cpu())
                return _hk
            hooks.append(blk.self_attn.register_forward_hook(ma(li)))
            hooks.append(blk.mlp.register_forward_hook(mm(li)))
        for li in gqa_layers:
            def mp(idx):
                def _hk(_m, inp):
                    cache_oproj[idx].append(inp[0][:, -1, :].detach().cpu())
                return _hk
            hooks.append(model.model.layers[li].self_attn.o_proj.register_forward_pre_hook(mp(li)))
        with torch.no_grad():
            for i in range(0, len(texts_60), 20):
                sb = {k: v[i:i + 20] for k, v in enc_src.items()}
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _ = model(**sb)
        for h in hooks:
            h.remove()
        for li in patch_layers:
            cache_attn[li] = torch.cat(cache_attn[li], 0)
            cache_mlp[li] = torch.cat(cache_mlp[li], 0)
        for li in gqa_layers:
            cache_oproj[li] = torch.cat(cache_oproj[li], 0)

        def eval_patch(mod, ctensor, pre_slice=None):
            l30s, margins = [], []
            for i in range(0, len(texts_60), 20):
                sb = {k: v[i:i + 20] for k, v in enc_tgt.items()}
                if pre_slice is None:
                    pv = ctensor[i:i + 20].to(device)
                    def _hk(_m, _inp, out, pv=pv):
                        h = (out[0] if isinstance(out, tuple) else out).clone()
                        h[:, -1, :] = pv.to(h.dtype)
                        return (h,) + out[1:] if isinstance(out, tuple) else h
                    hd = mod.register_forward_hook(_hk)
                else:
                    hs, he = pre_slice
                    pv = ctensor[i:i + 20, hs:he].to(device)
                    def _pre(_m, inp, pv=pv, hs=hs, he=he):
                        x = inp[0].clone()
                        x[:, -1, hs:he] = pv.to(x.dtype)
                        return (x,)
                    hd = mod.register_forward_pre_hook(_pre)
                try:
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        out = model(**sb, output_hidden_states=True)
                    l30s.append(out.hidden_states[FOCUS_LAYER][:, -1, :].float().cpu().numpy())
                    lg = out.logits[:, -1, :].float().cpu().numpy()
                    margins.append(lg[:, src_tids].mean(1) - lg[:, tgt_tids].mean(1))
                finally:
                    hd.remove()
            Hp = np.concatenate(l30s, 0)
            mp = np.concatenate(margins, 0)
            Hp_c = Hp - Hp.mean(0, keepdims=True)
            # Centered concept-rotation transfer (pure geometry, strips mean prompt offset!)
            geom_xfer = float(np.mean(np.sum((Hp_c - H_tgt_c) * cdiff, axis=1) / cdiff_norm2))
            full_xfer = float(np.mean(np.sum((Hp - H_tgt) * diff_vec, axis=1) / diff_norm2))
            beh_flip = float(np.mean(mp - m_tgt) / (beh_denom + 1e-8)) if abs(beh_denom) > 0.1 else 0.0
            return {"concept_geom_xfer": geom_xfer, "full_state_xfer": full_xfer, "behavior_flip": beh_flip}

        attn_by_l, mlp_by_l = {}, {}
        for li in patch_layers:
            blk = model.model.layers[li]
            attn_by_l[str(li)] = eval_patch(blk.self_attn, cache_attn[li])
            mlp_by_l[str(li)] = eval_patch(blk.mlp, cache_mlp[li])
            if li % 4 == 0 or li >= 22:
                ra, rm = attn_by_l[str(li)], mlp_by_l[str(li)]
                print(
                    f"    L{li:02d}: Attn(Geom={ra['concept_geom_xfer']:+.3f}, Beh={ra['behavior_flip']:+.3f}) | "
                    f"MLP(Geom={rm['concept_geom_xfer']:+.3f}, Beh={rm['behavior_flip']:+.3f})",
                    flush=True,
                )

        gqa_by_grp = {}
        for li in gqa_layers:
            for kv_g in range(n_kv):
                hs = kv_g * gqa_sz * head_dim
                he = (kv_g + 1) * gqa_sz * head_dim
                gqa_by_grp[f"L{li}_KV{kv_g}"] = eval_patch(model.model.layers[li].self_attn.o_proj, cache_oproj[li], pre_slice=(hs, he))
        top_gqa = sorted(gqa_by_grp.items(), key=lambda kv: kv[1]["concept_geom_xfer"], reverse=True)[:8]
        print("    Top-8 GQA KV-Groups by Concept-Geometry Rotation Transfer:",
              [(k, round(v["concept_geom_xfer"], 3), round(v["behavior_flip"], 3)) for k, v in top_gqa], flush=True)

        return {
            "clean_beh_swing": beh_denom,
            "attn_by_layer": attn_by_l,
            "mlp_by_layer": mlp_by_l,
            "gqa_kv_groups": gqa_by_grp,
            "top8_gqa_by_geom": [(k, v["concept_geom_xfer"], v["behavior_flip"]) for k, v in top_gqa],
        }

    part_b = {
        "arousal_to_valence": run_cross_task_patching(
            "Arousal -> Valence", "task_arousal", "task_valence",
            ["intense", "calm", "high", "low"], ["positive", "negative"],
        ),
        "expression_to_experience": run_cross_task_patching(
            "Expression -> Experience", "persp_expression", "persp_experience",
            ["joy", "sadness", "anger", "fear"], ["neutral", "none", "unknown"],
        ),
    }

    out = {"model_id": model_id, "focus_layer": FOCUS_LAYER, "elapsed_sec": time.time() - t0,
           "part_a_ablation_across_tasks": part_a, "part_b_cross_task_patching": part_b}
    out_path = os.path.join(out_dir, "exp24_task_rotation_circuit.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved Exp 24 results to {out_path} in {out['elapsed_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
