"""
Exp 25 (Round 7, Direction 1 — Mechanistic Unification of Unsupervised SAE & 4-Stage GQA Circuits):
How Do the L26-L28 GQA Switches (L26_KV0, L27_KV0, L28_KV1, Top-16 Shared) Causally Interact with
L30 Unsupervised Top-K SAE Sparse Emotion Modules?

Part 1 — GQA Head Ablation -> L30 Unsupervised SAE Modules (Held-Out Split B + Per-Rater OppCoex):
  When ablating L28_KV1 (8h) or Split-A Top-16 Shared (vs. Energy-Matched 16h & L28_KV0 controls),
  do the 12 discrete L30 SAE emotion modules TURN OFF (silenced), or stay active while losing
  macroscopic circumplex alignment? What happens to Within-Rater OppCoex dual-module coactivation?

Part 2 — L26_KV0 Query-Swap Patching -> L30 Unsupervised SAE Modules (Identical 72 Two-Entity Stories):
  When patching ONLY L26_KV0 (8h) from Query=Bob into Query=Alice on identical stories, does L26_KV0
  BOTH extinguish Entity-1's SAE module AND ignite Entity-2's SAE module (clean causal feature switch),
  or merely add Entity-2 on top of Entity-1? Compare against L28_KV1 and L26_KV1 (control).

Part 3 — 85° Task Subspace Rotations -> Fixed L30 Unsupervised SAE Feature Space:
  On identical 300 held-out Split-B sentences across {SingleEmo, MultiEmo, Valence, Arousal,
  Experience, Expression, CtrlSyntax}, measure whether discrete emotion SAE modules turn off or
  survive during 85° task rotation, and quantify shared vs. task-specific Top-32 SAE feature overlap!
"""
import json, os, time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from metrics import ECM12_ANGLES, ECM12_POLARITY, compute_geometry_metrics, l2_normalize
from exp15_llm_native_mixed_sparse import eval_mixed_scores
from exp17_unsupervised_sae_modules import train_unsupervised_sae
from exp22_entity_binding_geometry import build_two_entity_dataset
from exp24_task_rotation_causal_circuit import TASKS_5, make_ablation_hooks


def parse_lh(s):
    l_part, h_part = s[1:].split("H")
    return (int(l_part), int(h_part))


def main():
    t0 = time.time()
    out_dir = "/mnt/sda/ubuntu/lkx/papers/paper_con5/experiments/exp25_sae_gqa_bridge"
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    present = sorted(ECM12_ANGLES.keys(), key=lambda l: ECM12_ANGLES[l])
    l2i = {e: i for i, e in enumerate(present)}
    E = len(present)

    data_root = "/mnt/sda/ubuntu/lkx/papers/paper_con5/seed_paper/EmpiricalCircumplexModel/dataset"
    tr_df = pd.read_csv(f"{data_root}/emolit_12labels_train.csv")
    te_df = pd.read_csv(f"{data_root}/emolit_12labels_test.csv")
    curated = json.load(open("/mnt/sda/ubuntu/lkx/papers/paper_con5/data/goemotions_raw/per_rater_curated.json"))
    d19 = json.load(open("/mnt/sda/ubuntu/lkx/papers/paper_con5/experiments/exp19_head_specificity_audit/exp19_head_specificity_results.json"))

    top16_shared = [parse_lh(x) for x in d19["splitA_top16_shared"]]
    energy_matched = [parse_lh(x) for x in d19["splitA_energy_matched_16h"]]
    normfree_shared = [parse_lh(x) for x in d19["splitA_top16_normfree"]]

    # Strict held-out Split B (second 25 per class = 300 sentences, ZERO overlap with Split A!)
    df_b = pd.concat([te_df[te_df["sentiment"] == e].iloc[25:50] for e in present], ignore_index=True)
    texts_b = df_b["text"].tolist()
    labels_b = df_b["sentiment"].tolist()
    y_b = np.array([l2i[y] for y in labels_b])

    coex_opp = [r for r in curated["within_rater_coexist"] if r["group"] == "opposite_150_180"]
    go_neu = [r["text"] for r in curated["unanimous_neutral"][:180]]

    model_id = "Qwen/Qwen2.5-3B-Instruct"
    FOCUS_LAYER = 30
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16).to(device).eval()

    n_q = model.config.num_attention_heads
    n_kv = model.config.num_key_value_heads
    head_dim = model.config.hidden_size // n_q
    gqa_sz = n_q // n_kv
    emo_tids = [tok.encode(" " + e, add_special_tokens=False)[0] for e in present]

    def gqa_heads(li, kv_g):
        return [(li, kv_g * gqa_sz + h) for h in range(gqa_sz)]

    @torch.no_grad()
    def extract_prompts(prompts, bs=40):
        hs, lgs = [], []
        for i in range(0, len(prompts), bs):
            b = tok(prompts[i:i + bs], padding=True, truncation=True, max_length=160, return_tensors="pt").to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(**b, output_hidden_states=True)
            hs.append(out.hidden_states[FOCUS_LAYER][:, -1, :].float().cpu().numpy())
            lgs.append(F.log_softmax(out.logits[:, -1, :].float(), dim=-1)[:, emo_tids].cpu().numpy())
        return np.concatenate(hs, 0), np.concatenate(lgs, 0)

    fmt_sgl = lambda txts: [TASKS_5["task_single_emo"](t) for t in txts]

    # Step 0: Train 100% Unsupervised Top-K SAE on L30 (identical to Exp 17) & save checkpoint for reuse!
    print("================ STEP 0: Training 100% Unsupervised Top-K SAE (L30, d=8192, K=32) ================", flush=True)
    H_tr, _ = extract_prompts(fmt_sgl(tr_df["text"].tolist()))
    y_tr = np.array([l2i[y] for y in tr_df["sentiment"].tolist()])
    extra_txts = (
        [r["text"] for r in curated["unanimous_neutral"][200:2200]]
        + [r["text"] for r in curated["unanimous_single_ecm"][180:1000]]
        + [r["text"] for r in curated["emo_vs_neutral_uncertain"][:1200]]
    )
    H_ex, _ = extract_prompts(fmt_sgl(extra_txts))
    X_pool = np.concatenate([H_tr, H_ex], 0)
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(X_pool))
    sae, sae_mu, sae_rms, sae_stats = train_unsupervised_sae(
        X_pool[perm[1000:]], X_pool[perm[:1000]], device=device, d_sae=8192, k=32, epochs=35
    )

    @torch.no_grad()
    def sae_encode(H):
        x = torch.tensor((H - sae_mu) / sae_rms, dtype=torch.float32, device=device)
        zs = []
        for i in range(0, len(x), 512):
            z, _ = sae.encode(x[i:i + 512])
            zs.append(z.cpu().numpy())
        return np.concatenate(zs, 0)

    Z_tr = sae_encode(H_tr)
    H_gn, _ = extract_prompts(fmt_sgl(go_neu))
    Z_gn = sae_encode(H_gn)
    dense_mask = (Z_gn > 0).mean(0) > 0.35

    MOD_K = 16
    modules = {}
    for k_idx, e in enumerate(present):
        pos = Z_tr[y_tr == k_idx]
        neg = Z_tr[y_tr != k_idx]
        sc = (pos.mean(0) - neg.mean(0)) / np.sqrt(pos.var(0) + neg.var(0) + 1e-6)
        sc[dense_mask] = -1e9
        modules[e] = np.argsort(-sc)[:MOD_K].tolist()

    # Save SAE & discovered modules for reuse across Round 7 (Exp 26 & 29)!
    torch.save({
        "state_dict": sae.state_dict(),
        "sae_mu": sae_mu,
        "sae_rms": sae_rms,
        "modules": modules,
        "present": present,
        "sae_stats": sae_stats,
    }, os.path.join(out_dir, "sae_qwen3b_L30.pt"))
    print(f"  Saved reusable L30 Unsupervised SAE checkpoint to {out_dir}/sae_qwen3b_L30.pt", flush=True)

    def mod_scores(Z):
        return np.stack([Z[:, modules[e]].mean(axis=1) for e in present], axis=1)

    # ==================== PART 1: GQA Ablation -> L30 Unsupervised SAE Modules ====================
    print("\n================ PART 1: GQA Circuit Ablations -> L30 Unsupervised SAE Modules ================", flush=True)
    ab_sets = {
        "1_intact": [],
        "2_energy_matched_16h": energy_matched,
        "3_GQA_L26_KV0_8h": gqa_heads(26, 0),
        "4_GQA_L27_KV0_8h": gqa_heads(27, 0),
        "5_GQA_L28_KV0_8h": gqa_heads(28, 0),
        "6_GQA_L28_KV1_8h": gqa_heads(28, 1),
        "7_top16_normfree_shared": normfree_shared,
        "8_top16_shared_splitA": top16_shared,
    }
    p_sgl_b = fmt_sgl(texts_b)
    p_co_opp = fmt_sgl([r["text"] for r in coex_opp])
    co_pairs = [(l2i[r["e1"]], l2i[r["e2"]]) for r in coex_opp]
    co_grps = [r["group"] for r in coex_opp]

    # Reference intact Z_b to measure feature-set Jaccard stability
    H_b_intact, _ = extract_prompts(p_sgl_b)
    Z_b_intact = sae_encode(H_b_intact)
    act_mask_intact = Z_b_intact > 0

    part1 = {}
    for aname, hlist in ab_sets.items():
        hooks = make_ablation_hooks(model, hlist, head_dim)
        try:
            Hb, lgb = extract_prompts(p_sgl_b)
            Hco, _ = extract_prompts(p_co_opp)
        finally:
            for h in hooks:
                h.remove()
        Zb = sae_encode(Hb)
        Zco = sae_encode(Hco)
        Sb = mod_scores(Zb)
        Sco = mod_scores(Zco)

        tgt_act = float(np.mean([Sb[i, y_b[i]] for i in range(len(y_b))]))
        off_act = float(np.mean([np.mean(np.delete(Sb[i], y_b[i])) for i in range(len(y_b))]))
        sae_acc = float(np.mean(np.argmax(Sb, axis=1) == y_b))
        zs_acc = float(np.mean(np.argmax(lgb, axis=1) == y_b))
        # Macroscopic residual geometry
        mg, _, _ = compute_geometry_metrics(Hb - Hb.mean(0, keepdims=True), labels_b, None, None,
                                            angle_map=ECM12_ANGLES, polarity_map=ECM12_POLARITY, seed=42)
        # Feature-set Jaccard vs intact Top-32 latents!
        act_m = Zb > 0
        inter = np.logical_and(act_m, act_mask_intact).sum(1)
        union = np.logical_or(act_m, act_mask_intact).sum(1)
        feat_jac = float(np.mean(inter / np.maximum(1, union)))
        # OppCoex SAE decoding
        m_co = eval_mixed_scores(Sco, co_pairs, co_grps, present)["opposite_150_180"]
        row = {
            "resid_proc_r2": float(mg["procrustes_r2"]),
            "resid_vm": float(mg["v_measure"]),
            "zs_acc": zs_acc,
            "sae_single_acc": sae_acc,
            "sae_target_act": tgt_act,
            "sae_offtarget_act": off_act,
            "sae_snr": float(tgt_act / (off_act + 1e-6)),
            "sae_top32_jaccard_vs_intact": feat_jac,
            "sae_opp_both_fire": m_co["both_positive_rate"],
            "sae_opp_t2": m_co["both_in_top2"],
            "sae_opp_t3": m_co["both_in_top3"],
        }
        part1[aname] = row
        print(
            f"  [{aname:24s}] Resid(Proc={row['resid_proc_r2']:.2f}, ZS={zs_acc:.3f}) | "
            f"SAE(Acc={sae_acc:.3f}, TgtAct={tgt_act:.2f}, Off={off_act:.2f}, SNR={row['sae_snr']:.1f}x, Jac={feat_jac:.2f}) | "
            f"OppCoex(BothFire={row['sae_opp_both_fire']:.3f}, T2={row['sae_opp_t2']:.3f})",
            flush=True,
        )

    # ==================== PART 2: L26_KV0 Entity-Binding Patching -> L30 SAE Modules ====================
    print("\n================ PART 2: L26_KV0 Query-Swap Patching -> L30 SAE Feature Switch ================", flush=True)
    _, _, opp_rows = build_two_entity_dataset()
    q1_prompts = [r["q_e1"] for r in opp_rows]
    q2_prompts = [r["q_e2"] for r in opp_rows]
    i1_arr = np.array([l2i[r["e1"]] for r in opp_rows])
    i2_arr = np.array([l2i[r["e2"]] for r in opp_rows])

    enc_q1 = tok(q1_prompts, padding=True, truncation=True, max_length=160, return_tensors="pt").to(device)
    enc_q2 = tok(q2_prompts, padding=True, truncation=True, max_length=160, return_tensors="pt").to(device)

    # Capture Q2 o_proj pre-inputs for L26 & L28
    cap_layers = [26, 27, 28]
    cache_q2 = {li: [] for li in cap_layers}
    chks = []
    for li in cap_layers:
        def mp(idx):
            def _hk(_m, inp):
                cache_q2[idx].append(inp[0][:, -1, :].detach().cpu())
            return _hk
        chks.append(model.model.layers[li].self_attn.o_proj.register_forward_pre_hook(mp(li)))
    with torch.no_grad():
        for i in range(0, len(q2_prompts), 24):
            sb = {k: v[i:i + 24] for k, v in enc_q2.items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _ = model(**sb)
    for h in chks:
        h.remove()
    for li in cap_layers:
        cache_q2[li] = torch.cat(cache_q2[li], 0)

    def eval_binding_sae(enc_use, patch_spec=None):
        """patch_spec: None or list of (layer_idx, kv_group)"""
        hs, lgs = [], []
        for i in range(0, len(q1_prompts), 24):
            sb = {k: v[i:i + 24] for k, v in enc_use.items()}
            phks = []
            if patch_spec is not None:
                for li, kv_g in patch_spec:
                    hs_i = kv_g * gqa_sz * head_dim
                    he_i = (kv_g + 1) * gqa_sz * head_dim
                    pv = cache_q2[li][i:i + 24, hs_i:he_i].to(device)
                    def _pre(_m, inp, pv=pv, a=hs_i, b=he_i):
                        x = inp[0].clone()
                        x[:, -1, a:b] = pv.to(x.dtype)
                        return (x,)
                    phks.append(model.model.layers[li].self_attn.o_proj.register_forward_pre_hook(_pre))
            try:
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(**sb, output_hidden_states=True)
                hs.append(out.hidden_states[FOCUS_LAYER][:, -1, :].float().cpu().numpy())
                lgs.append(out.logits[:, -1, emo_tids].float().cpu().numpy())
            finally:
                for h in phks:
                    h.remove()
        H = np.concatenate(hs, 0)
        lg = np.concatenate(lgs, 0)
        Z = sae_encode(H)
        S = mod_scores(Z)
        e1_act = float(np.mean([S[j, i1_arr[j]] for j in range(len(i1_arr))]))
        e2_act = float(np.mean([S[j, i2_arr[j]] for j in range(len(i2_arr))]))
        e1_fire = float(np.mean([S[j, i1_arr[j]] > 0 for j in range(len(i1_arr))]))
        e2_fire = float(np.mean([S[j, i2_arr[j]] > 0 for j in range(len(i2_arr))]))
        both_fire = float(np.mean([(S[j, i1_arr[j]] > 0) and (S[j, i2_arr[j]] > 0) for j in range(len(i1_arr))]))
        sae_pick_e2 = float(np.mean([S[j, i2_arr[j]] > S[j, i1_arr[j]] for j in range(len(i1_arr))]))
        logit_pick_e2 = float(np.mean([lg[j, i2_arr[j]] > lg[j, i1_arr[j]] for j in range(len(i1_arr))]))
        return {
            "e1_mod_act": e1_act, "e2_mod_act": e2_act,
            "e1_fire_rate": e1_fire, "e2_fire_rate": e2_fire, "both_fire_rate": both_fire,
            "sae_e2_gt_e1": sae_pick_e2, "logit_e2_gt_e1": logit_pick_e2,
        }

    part2 = {}
    for cname, enc_u, spec in [
        ("1_Clean_Q1_Alice", enc_q1, None),
        ("2_Patch_L26_KV1_Ctrl", enc_q1, [(26, 1)]),
        ("3_Patch_L26_KV0_8h", enc_q1, [(26, 0)]),
        ("4_Patch_L28_KV1_8h", enc_q1, [(28, 1)]),
        ("5_Patch_L26KV0+L28KV1", enc_q1, [(26, 0), (28, 1)]),
        ("6_Clean_Q2_Bob", enc_q2, None),
    ]:
        r = eval_binding_sae(enc_u, spec)
        part2[cname] = r
        print(
            f"  [{cname:24s}] SAE E1_act={r['e1_mod_act']:.2f} (fire={r['e1_fire_rate']:.2f}) | "
            f"E2_act={r['e2_mod_act']:.2f} (fire={r['e2_fire_rate']:.2f}) | BothFire={r['both_fire_rate']:.2f} | "
            f"SAE E2>E1={r['sae_e2_gt_e1']:.3f} | Logit E2>E1={r['logit_e2_gt_e1']:.3f}",
            flush=True,
        )

    # ==================== PART 3: 85° Task Subspace Rotations -> Fixed L30 Unsupervised SAE ====================
    print("\n================ PART 3: 85° Task Rotations -> Fixed L30 Unsupervised SAE Modules ================", flush=True)
    task_map = {
        "task_single_emo": TASKS_5["task_single_emo"],
        "task_multi_emo": TASKS_5["task_multi_emo"],
        "task_valence": TASKS_5["task_valence"],
        "task_arousal": TASKS_5["task_arousal"],
        "persp_experience": TASKS_5["persp_experience"],
        "persp_expression": TASKS_5["persp_expression"],
        "ctrl_syntax": lambda t: f'Text: "{t}"\nThe grammatical tense used in this text is',
    }
    part3 = {}
    for tname, tfn in task_map.items():
        Ht, _ = extract_prompts([tfn(t) for t in texts_b])
        Zt = sae_encode(Ht)
        St = mod_scores(Zt)
        tgt_a = float(np.mean([St[i, y_b[i]] for i in range(len(y_b))]))
        off_a = float(np.mean([np.mean(np.delete(St[i], y_b[i])) for i in range(len(y_b))]))
        sae_acc = float(np.mean(np.argmax(St, axis=1) == y_b))
        # Reconstruction R^2 of THIS task under the SingleEmo-trained SAE!
        x_t = torch.tensor((Ht - sae_mu) / sae_rms, dtype=torch.float32, device=device)
        with torch.no_grad():
            xh, _, _ = sae(x_t)
            r2_t = float(1.0 - F.mse_loss(xh, x_t).item() / (x_t.var().item() + 1e-12))
        act_m = Zt > 0
        inter = np.logical_and(act_m, act_mask_intact).sum(1)
        union = np.logical_or(act_m, act_mask_intact).sum(1)
        jac = float(np.mean(inter / np.maximum(1, union)))
        # Fraction of total SAE L1 activation energy residing inside the 12x16 emotion modules!
        all_mod_idx = sorted(list(set(sum(modules.values(), []))))
        emo_energy_frac = float(Zt[:, all_mod_idx].sum() / (Zt.sum() + 1e-8))
        part3[tname] = {
            "sae_recon_r2": r2_t,
            "sae_mod_acc": sae_acc,
            "sae_target_act": tgt_a,
            "sae_offtarget_act": off_a,
            "sae_snr": float(tgt_a / (off_a + 1e-6)),
            "top32_jaccard_vs_single": jac,
            "emo_module_l1_energy_frac": emo_energy_frac,
        }
        print(
            f"  [{tname:18s}] SAE Recon R²={r2_t:.3f} | ModAcc={sae_acc:.3f} | "
            f"TgtAct={tgt_a:.2f} Off={off_a:.2f} (SNR={tgt_a/(off_a+1e-6):.1f}x) | "
            f"Top32 Jac={jac:.3f} | EmoModEnergy={emo_energy_frac:.3f}",
            flush=True,
        )

    out = {
        "model_id": model_id, "focus_layer": FOCUS_LAYER, "elapsed_sec": time.time() - t0,
        "sae_stats": sae_stats,
        "part1_ablation_to_sae": part1,
        "part2_l26_binding_to_sae": part2,
        "part3_task_rotation_to_sae": part3,
    }
    out_path = os.path.join(out_dir, "exp25_sae_gqa_bridge.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved Exp 25 results to {out_path} in {out['elapsed_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
