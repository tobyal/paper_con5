"""
Exp 27 (Round 7, Direction 3 — Pretraining Emergence vs. Post-Training Carving):
Paired Base -> Instruct Causal Anatomy Across BOTH Qwen2.5-3B and SmolLM2-1.7B!

Directly tests whether our core discoveries emerge natively during Next-Token Prediction pretraining
(Base) or are newly carved/amplified by Instruction Tuning & Alignment (Instruct):
  Part A — Exp 18 Controlled Task Rotation (8 conditions on same 300 Split-B sentences):
    Does Base ALREADY exhibit 1D Valence collapse, 85° Arousal rotation, Multi-Emo rank expansion,
    and Experience-vs-Expression perspective separation?
  Part B — Exp 22 Multi-Entity Binding & Query-Swap Causal Patching (100% identical stories):
    Does Qwen2.5-3B-Base ALREADY possess the exact L26_KV0 (69%) single-group entity-binding switch,
    and does SmolLM2-1.7B-Base ALREADY possess L16_KV7?
  Part C — Exp 24 L28_KV1 Ablation Dissociation & L27_KV0 / L28_KV1 Cross-Task Rotation Patching
    on Qwen2.5-3B-Base (direct apples-to-apples match against Qwen2.5-3B-Instruct!).
"""
import json, os, time
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from sklearn.decomposition import PCA

from metrics import ECM12_ANGLES, ECM12_POLARITY, l2_normalize
from exp22_entity_binding_geometry import build_two_entity_dataset, get_emo_token_ids
from exp24_task_rotation_causal_circuit import TASKS_5, compute_task_metrics, make_ablation_hooks, extract_l30


TASKS_8 = {
    "raw_text_end": lambda t: t,
    "ctrl_syntax": lambda t: f'Text: "{t}"\nThe grammatical tense used in this text is',
    **TASKS_5,
}


def run_paired_model(model_id, short_name, focus_layer, device, texts_b, labels_b, present, l2i, emos, opp_rows, do_part_c=False):
    print(f"\n================ EXP 27: {short_name} ({model_id}, L{focus_layer}) ================", flush=True)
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
    emo_tids = get_emo_token_ids(tok, emos)

    # ==================== PART A: 8-Task Controlled Geometry (Same 300 Split-B sentences) ====================
    H_ref = extract_l30(model, tok, [TASKS_8["task_single_emo"](t) for t in texts_b], focus_layer, device)
    Xc_ref = H_ref - H_ref.mean(0, keepdims=True)
    y_arr = np.array(labels_b)
    C_ref = np.stack([Xc_ref[y_arr == e].mean(0) for e in present], axis=0)
    U2_ref = PCA(n_components=2, random_state=42).fit(C_ref).components_

    part_a = {}
    for tname, tfn in TASKS_8.items():
        H = H_ref if tname == "task_single_emo" else extract_l30(model, tok, [tfn(t) for t in texts_b], focus_layer, device)
        m = compute_task_metrics(H, labels_b, present, U2_ref, l2i)
        part_a[tname] = m
        print(
            f"  [Part A {tname:16s}] VM={m['vm']:.3f} Proc={m['proc_r2']:.2f} PRc={m['pr_c']:.2f} "
            f"VR2={m['val_loo_r2']:+.2f} AR2={m['aro_loo_r2']:+.2f} Sh2D={m['shared_2d_energy']:.2f} "
            f"θ=({m['angle1_to_ref_deg']:4.1f}°,{m['angle2_to_ref_deg']:4.1f}°)",
            flush=True,
        )

    # ==================== PART B: Multi-Entity Binding Zero-Shot + Query-Swap GQA Patching ====================
    zs_stats = {}
    for ctype_f in ["all", "explicit", "implicit"]:
        sub = [r for r in opp_rows if ctype_f == "all" or r["clue_type"] == ctype_f]
        q_txts = [r["q_e1"] for r in sub] + [r["q_e2"] for r in sub]
        t_ids = [l2i[r["e1"]] for r in sub] + [l2i[r["e2"]] for r in sub]
        f_ids = [l2i[r["e2"]] for r in sub] + [l2i[r["e1"]] for r in sub]
        c12, bf = [], []
        for i in range(0, len(q_txts), 32):
            b = tok(q_txts[i:i + 32], padding=True, truncation=True, max_length=160, return_tensors="pt").to(device)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg = model(**b).logits[:, -1, emo_tids].float().cpu().numpy()
            for j in range(len(lg)):
                c12.append(int(np.argmax(lg[j]) == t_ids[i + j]))
                bf.append(int(lg[j, t_ids[i + j]] > lg[j, f_ids[i + j]]))
        zs_stats[ctype_f] = {"zs_12way": float(np.mean(c12)), "gt_foil": float(np.mean(bf))}
    print(f"  [Part B Binding ZS] All={zs_stats['all']['zs_12way']:.3f} (>Foil={zs_stats['all']['gt_foil']:.3f}) | "
          f"Exp={zs_stats['explicit']['zs_12way']:.3f} | Imp={zs_stats['implicit']['zs_12way']:.3f} ({zs_stats['implicit']['gt_foil']:.3f})", flush=True)

    # Query-Swap Patching across peak GQA layers!
    q1_txts = [r["q_e1"] for r in opp_rows]
    q2_txts = [r["q_e2"] for r in opp_rows]
    t1_idx = np.array([l2i[r["e1"]] for r in opp_rows])
    t2_idx = np.array([l2i[r["e2"]] for r in opp_rows])
    enc_q1 = tok(q1_txts, padding=True, truncation=True, max_length=160, return_tensors="pt").to(device)
    enc_q2 = tok(q2_txts, padding=True, truncation=True, max_length=160, return_tensors="pt").to(device)

    @torch.no_grad()
    def get_margin(enc):
        ms = []
        for i in range(0, len(q1_txts), 24):
            sb = {k: v[i:i + 24] for k, v in enc.items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg = model(**sb).logits[:, -1, emo_tids].float().cpu().numpy()
            for j in range(len(lg)):
                ms.append(float(lg[j, t2_idx[i + j]] - lg[j, t1_idx[i + j]]))
        return np.array(ms)

    m1, m2 = get_margin(enc_q1), get_margin(enc_q2)
    swing = float(np.mean(m2 - m1))

    # Capture Q2 o_proj pre-inputs across peak layers (mid-to-late)
    peak_layers = list(range(max(0, n_layers // 2 + 2), n_layers - 2))
    cache_oproj = {li: [] for li in peak_layers}
    phks = []
    for li in peak_layers:
        def mp(idx):
            def _hk(_m, inp):
                cache_oproj[idx].append(inp[0][:, -1, :].detach().cpu())
            return _hk
        phks.append(model.model.layers[li].self_attn.o_proj.register_forward_pre_hook(mp(li)))
    with torch.no_grad():
        for i in range(0, len(q2_txts), 24):
            sb = {k: v[i:i + 24] for k, v in enc_q2.items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _ = model(**sb)
    for h in phks:
        h.remove()
    for li in peak_layers:
        cache_oproj[li] = torch.cat(cache_oproj[li], 0)

    gqa_flips = {}
    for li in peak_layers:
        for kv_g in range(n_kv):
            hs_i = kv_g * gqa_sz * head_dim
            he_i = (kv_g + 1) * gqa_sz * head_dim
            ms = []
            for i in range(0, len(q1_txts), 24):
                sb = {k: v[i:i + 24] for k, v in enc_q1.items()}
                pv = cache_oproj[li][i:i + 24, hs_i:he_i].to(device)
                def _pre(_m, inp, pv=pv, a=hs_i, b=he_i):
                    x = inp[0].clone()
                    x[:, -1, a:b] = pv.to(x.dtype)
                    return (x,)
                hd = model.model.layers[li].self_attn.o_proj.register_forward_pre_hook(_pre)
                try:
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        lg = model(**sb).logits[:, -1, emo_tids].float().cpu().numpy()
                finally:
                    hd.remove()
                for j in range(len(lg)):
                    ms.append(float(lg[j, t2_idx[i + j]] - lg[j, t1_idx[i + j]]))
            gqa_flips[f"L{li}_KV{kv_g}"] = float(np.mean(np.array(ms) - m1) / (swing + 1e-8))
    top8_gqa = sorted(gqa_flips.items(), key=lambda kv: kv[1], reverse=True)[:8]
    print(f"  [Part B Query-Swap GQA] swing={swing:+.2f} | Top-6: {[(k, round(v, 3)) for k, v in top8_gqa[:6]]}", flush=True)

    # ==================== PART C (Qwen2.5-3B-Base vs Inst): L28_KV1 Ablation & L27_KV0 Rotation Patching ====================
    part_c = {}
    if do_part_c:
        def gqa_heads(li, kv_g):
            return [(li, kv_g * gqa_sz + h) for h in range(gqa_sz)]

        ab_res = {}
        for aname, hlist in [
            ("1_intact", []),
            ("2_GQA_L28_KV0_8h", gqa_heads(28, 0)),
            ("3_GQA_L28_KV1_8h", gqa_heads(28, 1)),
            ("4_GQA_BUS_24h", gqa_heads(26, 0) + gqa_heads(28, 1) + gqa_heads(30, 0)),
            ("5_GQA_ANTIBUS_24h", gqa_heads(26, 1) + gqa_heads(28, 0) + gqa_heads(30, 1)),
        ]:
            ab_res[aname] = {}
            hks = make_ablation_hooks(model, hlist, head_dim)
            try:
                for tn in ["task_single_emo", "task_valence", "task_arousal", "task_multi_emo"]:
                    H = extract_l30(model, tok, [TASKS_5[tn](t) for t in texts_b], focus_layer, device)
                    ab_res[aname][tn] = compute_task_metrics(H, labels_b, present, U2_ref, l2i)
            finally:
                for h in hks:
                    h.remove()
            s = ab_res[aname]["task_single_emo"]
            v = ab_res[aname]["task_valence"]
            a = ab_res[aname]["task_arousal"]
            mu = ab_res[aname]["task_multi_emo"]
            print(f"  [Part C Abl {aname:18s}] Sgl(Proc={s['proc_r2']:.2f},Sh2D={s['shared_2d_energy']:.2f}) | "
                  f"Multi(PR={mu['pr_c']:.2f}) | Val(VR2={v['val_loo_r2']:+.2f}) | Aro(AR2={a['aro_loo_r2']:+.2f},θ={a['angle1_to_ref_deg']:.0f}°)", flush=True)

        # Quick Cross-Task Rotation Patching (Arousal -> Valence & Expression -> Experience) across GQA L24..L29!
        sub60 = [texts_b[i_e * 25 + j] for i_e in range(len(present)) for j in range(5)]
        patch_c = {}
        for pname, st, tt in [("arousal_to_valence", "task_arousal", "task_valence"),
                              ("expression_to_experience", "persp_expression", "persp_experience")]:
            esrc = tok([TASKS_5[st](t) for t in sub60], padding=True, truncation=True, max_length=160, return_tensors="pt").to(device)
            etgt = tok([TASKS_5[tt](t) for t in sub60], padding=True, truncation=True, max_length=160, return_tensors="pt").to(device)
            H_s = extract_l30(model, tok, [TASKS_5[st](t) for t in sub60], focus_layer, device)
            H_t = extract_l30(model, tok, [TASKS_5[tt](t) for t in sub60], focus_layer, device)
            H_sc, H_tc = H_s - H_s.mean(0, keepdims=True), H_t - H_t.mean(0, keepdims=True)
            cdiff = H_sc - H_tc
            cn2 = np.sum(cdiff ** 2, axis=1) + 1e-8

            g_ls = list(range(24, focus_layer))
            c_op = {li: [] for li in g_ls}
            hks2 = []
            for li in g_ls:
                def mp2(idx):
                    def _hk(_m, inp):
                        c_op[idx].append(inp[0][:, -1, :].detach().cpu())
                    return _hk
                hks2.append(model.model.layers[li].self_attn.o_proj.register_forward_pre_hook(mp2(li)))
            with torch.no_grad():
                for i in range(0, len(sub60), 20):
                    sb = {k: v[i:i + 20] for k, v in esrc.items()}
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        _ = model(**sb)
            for h in hks2:
                h.remove()
            for li in g_ls:
                c_op[li] = torch.cat(c_op[li], 0)

            gmap = {}
            for li in g_ls:
                for kv_g in range(n_kv):
                    hs_i, he_i = kv_g * gqa_sz * head_dim, (kv_g + 1) * gqa_sz * head_dim
                    l30s = []
                    for i in range(0, len(sub60), 20):
                        sb = {k: v[i:i + 20] for k, v in etgt.items()}
                        pv = c_op[li][i:i + 20, hs_i:he_i].to(device)
                        def _pre(_m, inp, pv=pv, a=hs_i, b=he_i):
                            x = inp[0].clone()
                            x[:, -1, a:b] = pv.to(x.dtype)
                            return (x,)
                        hd = model.model.layers[li].self_attn.o_proj.register_forward_pre_hook(_pre)
                        try:
                            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                                out = model(**sb, output_hidden_states=True)
                            l30s.append(out.hidden_states[focus_layer][:, -1, :].float().cpu().numpy())
                        finally:
                            hd.remove()
                    Hp = np.concatenate(l30s, 0)
                    Hp_c = Hp - Hp.mean(0, keepdims=True)
                    gmap[f"L{li}_KV{kv_g}"] = float(np.mean(np.sum((Hp_c - H_tc) * cdiff, axis=1) / cn2))
            top5 = sorted(gmap.items(), key=lambda kv: kv[1], reverse=True)[:5]
            print(f"  [Part C Patch {pname:24s}] Top-5 GQA: {[(k, round(v, 3)) for k, v in top5]}", flush=True)
            patch_c[pname] = {"gqa_geom_xfer": gmap, "top5": top5}
        part_c = {"ablation_across_tasks": ab_res, "cross_task_gqa_patching": patch_c}

    del model
    torch.cuda.empty_cache()
    return {
        "model_id": model_id, "focus_layer": focus_layer,
        "part_a_task_geometry": part_a,
        "part_b_binding": {"zero_shot": zs_stats, "query_swap_swing": swing, "gqa_flips": gqa_flips, "top8_gqa": top8_gqa},
        "part_c_circuit": part_c,
    }


def main():
    t0 = time.time()
    out_dir = "/mnt/sda/ubuntu/lkx/papers/paper_con5/experiments/exp27_base_vs_instruct"
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    present = sorted(ECM12_ANGLES.keys(), key=lambda l: ECM12_ANGLES[l])
    l2i = {e: i for i, e in enumerate(present)}
    te_df = pd.read_csv("/mnt/sda/ubuntu/lkx/papers/paper_con5/seed_paper/EmpiricalCircumplexModel/dataset/emolit_12labels_test.csv")
    df_b = pd.concat([te_df[te_df["sentiment"] == e].iloc[25:50] for e in present], ignore_index=True)
    texts_b, labels_b = df_b["text"].tolist(), df_b["sentiment"].tolist()
    emos, _, opp_rows = build_two_entity_dataset()

    res = {"elapsed_sec": 0.0, "models": {}}
    # Run BOTH Base models + Qwen2.5-3B-Instruct (for direct apples-to-apples paired contrast!)
    res["models"]["qwen25_3b_base"] = run_paired_model(
        "Qwen/Qwen2.5-3B", "Qwen2.5-3B-BASE", 30, device, texts_b, labels_b, present, l2i, emos, opp_rows, do_part_c=True
    )
    res["models"]["smollm2_1.7b_base"] = run_paired_model(
        "HuggingFaceTB/SmolLM2-1.7B", "SmolLM2-1.7B-BASE", 22, device, texts_b, labels_b, present, l2i, emos, opp_rows, do_part_c=False
    )

    res["elapsed_sec"] = time.time() - t0
    out_path = os.path.join(out_dir, "exp27_base_vs_instruct_results.json")
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nSaved Exp 27 results to {out_path} in {res['elapsed_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
