"""
Exp 39B (Round 10 — Experiment C Supplement: ONE SINGLE FIXED Pre-Query LEACE Applied at narrative_end!):
The Ultimate Zero-Prompt-Leakage Fixed-Intervention Test:
  - Fit ONE SINGLE FIXED LEACE projector set (P, N, V, S, PN_2D) STRICTLY on PRE-QUERY RAW NARRATIVES
    (`Text: "{t}"`, Set A ONLY — ZERO knowledge of ANY task prompt!).
  - Apply that EXACT SAME FIXED PROJECTOR exclusively at the PRE-QUERY `narrative_end` token across
    the narrative-readout window (NEVER touching any prompt token or the `answer_readout` token!)
    with exact per-sample norm-matched random controls (`RAND_normMatch_V`, `RAND_normMatch_S`).
  - Evaluate ALL 4 downstream affective tasks (2_unipolar_pos, 3_unipolar_neg, 1_bipolar_overall,
    5_mixed_nonleading) + Non-Affective Physical Rating Control on UNSEEN Set B!

Directly tests: Does erasing ONLY 1D V vs ONLY 1D S from the SHARED PRE-QUERY narrative representation
(before the task query is even read!) causally dissociate downstream Bipolar vs Mixed/Unipolar judgments?

Models: Qwen2.5-7B-Instruct, Qwen2.5-3B-Instruct, Llama-3.2-3B-Instruct.
"""
import json, os, time
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from exp31_task_dependent_aggregation import TASK_PROMPTS
from exp34_negativity_bias_origin import score_candidates_exact
from exp35_cross_family_leace_and_generation import fit_leace_projector
from exp39_fixed_intervention_dissociation import NONAFF_PHYS_PROMPT

MODELS = [
    ("qwen7b_inst", "Qwen/Qwen2.5-7B-Instruct", 23),
    ("qwen3b_inst", "Qwen/Qwen2.5-3B-Instruct", 30),
    ("llama32_3b_inst", "unsloth/Llama-3.2-3B-Instruct", 23),
]


def run_model(mkey, model_id, focus_layer, device, grid_rows, phys_rows):
    t0 = time.time()
    print(f"\n================ EXP 39B (Pre-Query Fixed LEACE @ narrative_end) [{mkey}]: {model_id} ================", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16).to(device).eval()

    n_layers = model.config.num_hidden_layers
    D = model.config.hidden_size
    bs = 16 if "7B" in model_id else 24
    # Same narrative-readout layer window as Exp 38 Part 4!
    win_layers = list(range(n_layers // 3, focus_layer + 1))

    splits = np.array([r["split"] for r in grid_rows])
    p_all = np.array([r["p"] for r in grid_rows], dtype=np.float64)
    n_all = np.array([r["n"] for r in grid_rows], dtype=np.float64)
    v_all = p_all - n_all
    s_all = p_all + n_all
    cat4_all = np.array([r["cat4"] for r in grid_rows])
    g_txts = [r["text"] for r in grid_rows]

    idx_A = np.where(splits == "setA_dev")[0]
    idx_B = np.where(splits == "setB_unseen")[0]
    pA, nA, vA, sA = p_all[idx_A], n_all[idx_A], v_all[idx_A], s_all[idx_A]
    pB, nB, vB, catB = p_all[idx_B], n_all[idx_B], v_all[idx_B], cat4_all[idx_B]
    txts_A = [g_txts[i] for i in idx_A]
    txts_B = [g_txts[i] for i in idx_B]
    m33, m00 = (pB == 3) & (nB == 3), (pB == 0) & (nB == 0)
    m30, m03 = (pB == 3) & (nB == 0), (pB == 0) & (nB == 3)

    phys_ctrl = [r for r in phys_rows if r["b"] == 0 or (r["a"] == 3 and r["b"] == 3)]
    phys_txts = [r["text"] for r in phys_ctrl]
    phys_gt = np.array([r["a"] for r in phys_ctrl], dtype=np.float64)

    # Extract PRE-QUERY `Text: "{t}"` Set A representations across win_layers (ZERO task prompt knowledge!)
    @torch.no_grad()
    def extract_prequery_all(texts):
        buf = {l: [] for l in win_layers}
        raw_p = [f'Text: "{t}"' for t in texts]
        for i in range(0, len(raw_p), bs):
            b = tok(raw_p[i:i + bs], padding=True, truncation=True, max_length=170, return_tensors="pt").to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                hs = model(**b, output_hidden_states=True).hidden_states
            for l in win_layers:
                buf[l].append(hs[l][:, -1, :].float().cpu().numpy())
        return {l: np.concatenate(buf[l], 0) for l in win_layers}

    HA_raw = extract_prequery_all(txts_A)
    # Fit ONE fixed pre-query LEACE projector per layer in win_layers (strictly on raw Set A!)
    projs = {k: {} for k in ["LEACE_P", "LEACE_N", "LEACE_V", "LEACE_S", "LEACE_PN2D"]}
    mus = {}
    for l in win_layers:
        H = HA_raw[l]
        Pp, mu0 = fit_leace_projector(H, pA[:, None], eps=1e-3)
        Pn, _ = fit_leace_projector(H, nA[:, None], eps=1e-3)
        Pv, _ = fit_leace_projector(H, vA[:, None], eps=1e-3)
        Ps, _ = fit_leace_projector(H, sA[:, None], eps=1e-3)
        Ppn, _ = fit_leace_projector(H, np.column_stack([pA, nA]), eps=1e-3)
        mus[l] = torch.tensor(mu0, dtype=torch.float32, device=device)
        projs["LEACE_P"][l] = torch.tensor(Pp.T, dtype=torch.float32, device=device)
        projs["LEACE_N"][l] = torch.tensor(Pn.T, dtype=torch.float32, device=device)
        projs["LEACE_V"][l] = torch.tensor(Pv.T, dtype=torch.float32, device=device)
        projs["LEACE_S"][l] = torch.tensor(Ps.T, dtype=torch.float32, device=device)
        projs["LEACE_PN2D"][l] = torch.tensor(Ppn.T, dtype=torch.float32, device=device)

    rng = np.random.default_rng(101)
    rand_u = {}
    for l in win_layers:
        u = rng.standard_normal(D)
        u /= np.linalg.norm(u)
        rand_u[l] = torch.tensor(u, dtype=torch.float32, device=device)

    d_cands = [" 0", " 1", " 2", " 3"]
    d_vals = np.array([0.0, 1.0, 2.0, 3.0])
    bip_cands = [" -3", " -2", " -1", " 0", " +1", " +2", " +3"]
    bip_vals = np.array([-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0])
    cat_cands = [" neutral", " positive", " negative", " mixed"]
    cat_keys = ["neutral", "pure_pos", "pure_neg", "mixed"]

    def score_with_prequery_leace(prompts, raw_txts, cands, cname, rand_match=False):
        """Batch-exact narrative_end hook (intervenes ONLY at each text's exact narrative_end token, NEVER prompt tokens!)."""
        N = len(prompts)
        out_probs = np.zeros((N, len(cands)), dtype=np.float64)
        for i in range(0, N, bs):
            sub_p = prompts[i:i + bs]
            sub_t = raw_txts[i:i + bs]
            Bsz = len(sub_p)
            b_tmp = tok(sub_p, padding=True, truncation=True, max_length=200, return_tensors="pt")
            T_pad = b_tmp["input_ids"].shape[1]
            am = b_tmp["attention_mask"]
            npos_list = []
            for bi_i, txt in enumerate(sub_t):
                seq_len = int(am[bi_i].sum().item())
                pad_off = T_pad - seq_len
                pref_len = len(tok.encode(f'Text: "{txt}"', add_special_tokens=True))
                npos_list.append(min(T_pad - 1, pad_off + pref_len - 1))
            npos_t = torch.tensor(npos_list, dtype=torch.long, device=device)

            handles = []
            if cname != "intact":
                for l in win_layers:
                    Pt = projs[cname][l]
                    mt = mus[l]
                    rd = rand_u[l] if rand_match else None
                    blk = model.model.layers[l - 1]
                    def _hk(_m, _inp, out, P_t=Pt, m_t=mt, r_d=rd, npos=npos_t, b_ex=Bsz, t_min=T_pad):
                        h = (out[0] if isinstance(out, tuple) else out).clone()
                        if h.shape[0] == b_ex and h.shape[1] >= t_min:
                            bi = torch.arange(b_ex, device=h.device)
                            x = h[bi, npos, :].float()
                            delta = ((x - m_t) @ P_t + m_t) - x
                            if r_d is None:
                                h[bi, npos, :] = (x + delta).to(h.dtype)
                            else:
                                norms = torch.norm(delta, dim=-1, keepdim=True)
                                h[bi, npos, :] = (x + norms * r_d.unsqueeze(0)).to(h.dtype)
                        return (h,) + out[1:] if isinstance(out, tuple) else h
                    handles.append(blk.register_forward_hook(_hk))
            try:
                out_probs[i:i + Bsz] = score_candidates_exact(model, tok, sub_p, cands, device, bs=Bsz)
            finally:
                for hd in handles:
                    hd.remove()
        return out_probs

    cond_specs = [
        ("intact", "intact", False),
        ("LEACE_P_prequery", "LEACE_P", False),
        ("LEACE_N_prequery", "LEACE_N", False),
        ("LEACE_V_prequery", "LEACE_V", False),
        ("LEACE_S_prequery", "LEACE_S", False),
        ("LEACE_PN2D_prequery", "LEACE_PN2D", False),
        ("RAND_normMatch_V", "LEACE_V", True),
        ("RAND_normMatch_S", "LEACE_S", True),
    ]

    p_pos = [TASK_PROMPTS["2_unipolar_pos"](t) for t in txts_B]
    p_neg = [TASK_PROMPTS["3_unipolar_neg"](t) for t in txts_B]
    p_bip = [TASK_PROMPTS["1_bipolar_overall"](t) for t in txts_B]
    p_mix = [TASK_PROMPTS["5_mixed_nonleading"](t) for t in txts_B]
    p_phy = [NONAFF_PHYS_PROMPT(t) for t in phys_txts]

    res = {}
    for label, ck, rmatch in cond_specs:
        pb = score_with_prequery_leace(p_pos, txts_B, d_cands, ck, rmatch) @ d_vals
        nb = score_with_prequery_leace(p_neg, txts_B, d_cands, ck, rmatch) @ d_vals
        vb = score_with_prequery_leace(p_bip, txts_B, bip_cands, ck, rmatch) @ bip_vals
        pc = score_with_prequery_leace(p_mix, txts_B, cat_cands, ck, rmatch)
        phb = score_with_prequery_leace(p_phy, phys_txts, d_cands, ck, rmatch) @ d_vals

        pred_c = np.array([cat_keys[j] for j in np.argmax(pc, axis=1)])
        row = {
            "r_p": round(float(np.corrcoef(pb, pB)[0, 1]) if np.std(pb) > 1e-6 else 0.0, 4),
            "r_n": round(float(np.corrcoef(nb, nB)[0, 1]) if np.std(nb) > 1e-6 else 0.0, 4),
            "r_v": round(float(np.corrcoef(vb, vB)[0, 1]) if np.std(vb) > 1e-6 else 0.0, 4),
            "span_p": round(float(np.mean(pb[pB == 3]) - np.mean(pb[pB == 0])), 4),
            "span_n": round(float(np.mean(nb[nB == 3]) - np.mean(nb[nB == 0])), 4),
            "span_v": round(float(np.mean(vb[m30]) - np.mean(vb[m03])), 4),
            "mix_gap": round(float(np.mean(pc[m33, 3]) - np.mean(pc[m00, 3])), 4),
            "cat4_acc": round(float(np.mean(pred_c == catB)), 4),
            "nonaff_phys_r": round(float(np.corrcoef(phb, phys_gt)[0, 1]) if np.std(phb) > 1e-6 else 0.0, 4),
        }
        res[label] = row
        print(
            f"  [{label:20s}] Span(P={row['span_p']:.2f}, N={row['span_n']:.2f}, V={row['span_v']:.2f}) "
            f"r(P={row['r_p']:.2f}, N={row['r_n']:.2f}, V={row['r_v']:.2f}) | "
            f"MixGap={row['mix_gap']:+.2f} 4Way={row['cat4_acc']:.2f} | Phys_r={row['nonaff_phys_r']:.2f}",
            flush=True,
        )

    del model
    torch.cuda.empty_cache()
    return {"model_id": model_id, "win_layers": win_layers, "elapsed_sec": round(time.time() - t0, 1), "results": res}


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = json.load(open("data/esm_factorial_dataset.json", encoding="utf-8"))
    phys_ctrl = json.load(open("experiments/exp37_acute_cone_specificity/non_affective_factorial_controls.json", encoding="utf-8"))["physical_antonyms"]
    os.makedirs("experiments/exp39_fixed_intervention", exist_ok=True)
    out = {"elapsed_sec": 0.0, "models": {}}
    for mkey, mid, fl in MODELS:
        out["models"][mkey] = run_model(mkey, mid, fl, device, ds["grid_rows"], phys_ctrl)
        out["elapsed_sec"] = round(time.time() - t0, 1)
        with open("experiments/exp39_fixed_intervention/exp39b_prequery_fixed_leace_results.json", "w") as f:
            json.dump(out, f, indent=2)
    print(f"\nExp 39B COMPLETE in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
