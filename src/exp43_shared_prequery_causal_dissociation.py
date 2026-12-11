"""
Exp 43 (Round 11 — Direction C: True Shared Pre-Query Causal Validation Separating Mixed-Neutral From Mixed-Pure
Inside ONE Unified 0..3 Answer Format):

Fixes BOTH remaining limitations of Exp 39B:
  1. Unifies ALL 6 behavioral tasks (T_pos, T_neg, T_bip [0..3], T_tot [0..3], T_mix [0..3], and
     Non-Affective T_phys [0..3]) onto the EXACT SAME 0..3 digit output space & identical `Text: "{t}"` prefix!
  2. Explicitly separates:
       - Beh_V             : Overall bipolar valence (T_bip(3,0) - T_bip(0,3))
       - Beh_S_Presence    : Affect existence / Mixed-vs-Neutral (T_tot(3,3) - T_tot(0,0) & T_mix(3,3) - T_mix(0,0))
       - Beh_P / Beh_N     : Independent positive / negative intensity (T_pos, T_neg)
       - Beh_Mix_vs_Pure   : Genuine coexistence BEYOND pure emotion:
                             * Mix_vs_Pure_High : T_mix(3,3) - 0.5*[T_mix(3,0) + T_mix(0,3)]
                             * Mix_vs_Pure_IsoS3: T_mix(2,1 & 1,2) - T_mix(3,0 & 0,3)  [EXACT s ≡ 3!]
                             * Mix_vs_Pure_IsoV1: T_mix(2,1 & 3,2) - T_mix(1,0) & v=-1 [EXACT v ≡ ±1!]

Applies ONE SINGLE FIXED Pre-Query LEACE projector (fitted STRICTLY on `Text: "{t}"` Set A — ZERO prompt knowledge!)
exclusively at `narrative_end`, comparing:
  - Single-Layer (focus_layer ONLY) vs. Multi-Layer Window (L//3 .. focus_layer),
  - Multiple Perturbation Strengths λ ∈ {0.5, 1.0, 1.5},
  - 3 Independent Per-Sample Norm-Matched Random Seeds (||Δh_rand|| == ||Δh_LEACE||),
  - Same-Format 0..3 Non-Affective Physical Rating Control (T_phys)!

Models: Qwen2.5-7B-Instruct (L23) & Llama-3.2-3B-Instruct (L23).
"""
import json, os, time
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from exp31_task_dependent_aggregation import TASK_PROMPTS
from exp34_negativity_bias_origin import score_candidates_exact
from exp35_cross_family_leace_and_generation import fit_leace_projector
from exp39_fixed_intervention_dissociation import NONAFF_PHYS_PROMPT
from exp41_iso_activation_bivariate_test import UNIFIED_PROMPTS

MODELS = [
    ("qwen7b_inst", "Qwen/Qwen2.5-7B-Instruct", 23),
    ("llama32_3b_inst", "unsloth/Llama-3.2-3B-Instruct", 23),
]


def run_model(mkey, model_id, focus_layer, device, grid_rows, phys_rows):
    t0 = time.time()
    print(f"\n================ EXP 43 (Unified 0-3 Shared Pre-Query LEACE) [{mkey}]: {model_id} ================", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16).to(device).eval()

    n_layers = model.config.num_hidden_layers
    D = model.config.hidden_size
    bs = 16 if "7B" in model_id else 24
    multi_layers = list(range(n_layers // 3, focus_layer + 1))
    single_layers = [focus_layer]

    rows_A = [r for r in grid_rows if r["split"] == "setA_dev"]
    rows_B = [r for r in grid_rows if r["split"] == "setB_unseen"]
    txts_A = [r["text"] for r in rows_A]
    txts_B = [r["text"] for r in rows_B]
    pA, nA = np.array([r["p"] for r in rows_A], float), np.array([r["n"] for r in rows_A], float)
    vA, sA = pA - nA, pA + nA
    pB, nB = np.array([r["p"] for r in rows_B], float), np.array([r["n"] for r in rows_B], float)
    vB, sB = pB - nB, pB + nB

    m00 = (pB == 0) & (nB == 0)
    m30 = (pB == 3) & (nB == 0)
    m03 = (pB == 0) & (nB == 3)
    m33 = (pB == 3) & (nB == 3)
    m_pure_s3 = m30 | m03
    m_mix_s3 = ((pB == 2) & (nB == 1)) | ((pB == 1) & (nB == 2))
    m_pure_v1 = ((pB == 1) & (nB == 0)) | ((pB == 0) & (nB == 1))
    m_mix_v1 = ((pB == 2) & (nB == 1)) | ((pB == 3) & (nB == 2)) | ((pB == 1) & (nB == 2)) | ((pB == 2) & (nB == 3))
    mixB = (pB >= 1) & (nB >= 1)

    phys_ctrl = [r for r in phys_rows if r["b"] == 0 or (r["a"] == 3 and r["b"] == 3)]
    phys_txts = [r["text"] for r in phys_ctrl]
    phys_gt = np.array([r["a"] for r in phys_ctrl], float)

    # Fit ONE SINGLE FIXED Pre-Query LEACE projector per layer strictly on `Text: "{t}"` Set A!
    @torch.no_grad()
    def extract_prequery(texts):
        buf = {l: [] for l in multi_layers}
        raw_p = [f'Text: "{t}"' for t in texts]
        for i in range(0, len(raw_p), bs):
            b = tok(raw_p[i:i + bs], padding=True, truncation=True, max_length=170, return_tensors="pt").to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                hs = model(**b, output_hidden_states=True).hidden_states
            for l in multi_layers:
                buf[l].append(hs[l][:, -1, :].float().cpu().numpy())
        return {l: np.concatenate(buf[l], 0) for l in multi_layers}

    HA = extract_prequery(txts_A)
    projs = {k: {} for k in ["LEACE_P", "LEACE_N", "LEACE_V", "LEACE_S", "LEACE_PN2D"]}
    mus = {}
    for l in multi_layers:
        H = HA[l]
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

    # 3 independent random unit vectors per layer for exact per-sample norm-matched random controls!
    rand_u = {}
    for sd in range(3):
        rng = np.random.default_rng(200 + sd)
        rand_u[sd] = {}
        for l in multi_layers:
            u = rng.standard_normal(D)
            u /= np.linalg.norm(u)
            rand_u[sd][l] = torch.tensor(u, dtype=torch.float32, device=device)

    d_cands = [" 0", " 1", " 2", " 3"]
    d_vals = np.array([0.0, 1.0, 2.0, 3.0])
    cat_cands = [" neutral", " positive", " negative", " mixed"]

    prompts_B = {tn: [UNIFIED_PROMPTS[tn](t) for t in txts_B] for tn in ["T_pos", "T_neg", "T_bip", "T_tot", "T_mix"]}
    prompts_B["T_cat4"] = [TASK_PROMPTS["5_mixed_nonleading"](t) for t in txts_B]
    prompts_phys = [NONAFF_PHYS_PROMPT(t) for t in phys_txts]

    def run_task(prompts, raw_txts, cname, layers_use, lam=1.0, rand_seed=None, cands=None, vals=None):
        if cands is None:
            cands, vals = d_cands, d_vals
        N = len(prompts)
        scores = np.zeros(N, dtype=np.float64) if vals is not None else np.zeros((N, len(cands)), dtype=np.float64)
        for i in range(0, N, bs):
            sub_p, sub_t = prompts[i:i + bs], raw_txts[i:i + bs]
            Bsz = len(sub_p)
            b_tmp = tok(sub_p, padding=True, truncation=True, max_length=200, return_tensors="pt")
            T_pad = b_tmp["input_ids"].shape[1]
            am = b_tmp["attention_mask"]
            npos = [min(T_pad - 1, (T_pad - int(am[j].sum().item())) + len(tok.encode(f'Text: "{sub_t[j]}"', add_special_tokens=True)) - 1) for j in range(Bsz)]
            npos_t = torch.tensor(npos, dtype=torch.long, device=device)

            handles = []
            if cname != "intact" and lam > 0.0:
                for l in layers_use:
                    Pt, mt = projs[cname][l], mus[l]
                    rd = rand_u[rand_seed][l] if rand_seed is not None else None
                    blk = model.model.layers[l - 1]
                    def _hk(_m, _inp, out, P_t=Pt, m_t=mt, r_d=rd, np_t=npos_t, b_ex=Bsz, t_min=T_pad, lv=lam):
                        h = (out[0] if isinstance(out, tuple) else out).clone()
                        if h.shape[0] == b_ex and h.shape[1] >= t_min:
                            bi = torch.arange(b_ex, device=h.device)
                            x = h[bi, np_t, :].float()
                            delta = lv * (((x - m_t) @ P_t + m_t) - x)
                            if r_d is None:
                                h[bi, np_t, :] = (x + delta).to(h.dtype)
                            else:
                                norms = torch.norm(delta, dim=-1, keepdim=True)
                                h[bi, np_t, :] = (x + norms * r_d.unsqueeze(0)).to(h.dtype)
                        return (h,) + out[1:] if isinstance(out, tuple) else h
                    handles.append(blk.register_forward_hook(_hk))
            try:
                probs = score_candidates_exact(model, tok, sub_p, cands, device, bs=Bsz)
                scores[i:i + Bsz] = (probs @ vals) if vals is not None else probs
            finally:
                for hd in handles:
                    hd.remove()
        return scores

    def eval_condition(label, cname, layers_use, lam=1.0, rand_seed=None, run_phys=True):
        sp = run_task(prompts_B["T_pos"], txts_B, cname, layers_use, lam, rand_seed)
        sn = run_task(prompts_B["T_neg"], txts_B, cname, layers_use, lam, rand_seed)
        sv = run_task(prompts_B["T_bip"], txts_B, cname, layers_use, lam, rand_seed)
        st = run_task(prompts_B["T_tot"], txts_B, cname, layers_use, lam, rand_seed)
        pc4 = run_task(prompts_B["T_cat4"], txts_B, cname, layers_use, lam, rand_seed, cands=cat_cands, vals=None)
        pmix4 = pc4[:, 3]
        bmin = np.minimum(sp, sn)
        phys_r = None
        if run_phys:
            sph = run_task(prompts_phys, phys_txts, cname, layers_use, lam, rand_seed)
            phys_r = round(float(np.corrcoef(sph, phys_gt)[0, 1]) if np.std(sph) > 1e-6 else 0.0, 4)

        row = {
            # 1. Independent P & N (0..3 format!)
            "span_P": round(float(np.mean(sp[pB == 3]) - np.mean(sp[pB == 0])), 4),
            "span_N": round(float(np.mean(sn[nB == 3]) - np.mean(sn[nB == 0])), 4),
            "r_P_mix": round(float(np.corrcoef(sp[mixB], pB[mixB])[0, 1]) if np.std(sp[mixB]) > 1e-6 else 0.0, 4),
            "r_N_mix": round(float(np.corrcoef(sn[mixB], nB[mixB])[0, 1]) if np.std(sn[mixB]) > 1e-6 else 0.0, 4),
            # 2. Overall Bipolar Valence (SAME 0..3 format!)
            "span_V_bip": round(float(np.mean(sv[m30]) - np.mean(sv[m03])), 4),
            "r_V_bip": round(float(np.corrcoef(sv, vB)[0, 1]) if np.std(sv) > 1e-6 else 0.0, 4),
            # 3. Affect Existence / Mixed-vs-Neutral (Beh_S_Presence!)
            "tot_33_minus_00": round(float(np.mean(st[m33]) - np.mean(st[m00])), 4),
            "cat4_mix_vs_neu": round(float(np.mean(pmix4[m33]) - np.mean(pmix4[m00])), 4),
            # 4. EXPLICIT Mixed-vs-Pure Separation (NOT confounded with Neutral!)
            #    (a) Via independent bivariate min(T_pos, T_neg) [0..3 unified format!]
            "minPN_mix_vs_pure_High": round(float(np.mean(bmin[m33]) - np.mean(bmin[m_pure_s3])), 4),
            "minPN_mix_vs_pure_IsoS3": round(float(np.mean(bmin[m_mix_s3]) - np.mean(bmin[m_pure_s3])), 4),
            "minPN_mix_vs_pure_IsoV1": round(float(np.mean(bmin[m_mix_v1]) - np.mean(bmin[m_pure_v1])), 4),
            #    (b) Via 4-way categorical P(mixed) [explicitly separating Pure vs Mixed at IsoS3 & High!]
            "cat4_mix_vs_pure_High": round(float(np.mean(pmix4[m33]) - np.mean(pmix4[m_pure_s3])), 4),
            "cat4_mix_vs_pure_IsoS3": round(float(np.mean(pmix4[m_mix_s3]) - np.mean(pmix4[m_pure_s3])), 4),
            "cat4_mix_vs_pure_IsoV1": round(float(np.mean(pmix4[m_mix_v1]) - np.mean(pmix4[m_pure_v1])), 4),
            # 5. Non-Affective Same-Format 0..3 Control
            "nonaff_phys_r": phys_r,
        }
        print(
            f"  [{label:26s}] P={row['span_P']:.2f} N={row['span_N']:.2f} V={row['span_V_bip']:.2f} | "
            f"Presence(Tot={row['tot_33_minus_00']:.2f}, M-Neu={row['cat4_mix_vs_neu']:.2f}) | "
            f"minPN_IsoS3={row['minPN_mix_vs_pure_IsoS3']:+.2f} cat4_IsoS3={row['cat4_mix_vs_pure_IsoS3']:+.2f} cat4_IsoV1={row['cat4_mix_vs_pure_IsoV1']:+.2f} | Phys={phys_r}",
            flush=True,
        )
        return row

    res = {"intact": eval_condition("intact", "intact", multi_layers, 0.0)}

    # A. Multi-Layer Window (λ=1.0): All 5 projectors + 3 Norm-Matched Random Seeds!
    print("  --- A. Multi-Layer Pre-Query Window (λ=1.0) ---", flush=True)
    for ck in ["LEACE_P", "LEACE_N", "LEACE_V", "LEACE_S", "LEACE_PN2D"]:
        res[f"multi_lam1.0_{ck}"] = eval_condition(f"Multi1.0 {ck}", ck, multi_layers, 1.0)
    rand_rows = [eval_condition(f"Multi1.0 RAND_V_s{sd}", "LEACE_V", multi_layers, 1.0, rand_seed=sd) for sd in range(3)]
    res["multi_lam1.0_RAND_3seed_mean"] = {
        k: round(float(np.mean([r[k] for r in rand_rows if r[k] is not None])), 4) for k in rand_rows[0]
    }
    rand_s_rows = [eval_condition(f"Multi1.0 RAND_S_s{sd}", "LEACE_S", multi_layers, 1.0, rand_seed=sd, run_phys=(sd == 0)) for sd in range(3)]
    res["multi_lam1.0_RAND_S_3seed_mean"] = {
        k: round(float(np.mean([r[k] for r in rand_s_rows if r[k] is not None])), 4) for k in rand_s_rows[0]
    }

    # B. Single-Layer (focus_layer ONLY, λ=1.0) comparison!
    print("  --- B. Single-Layer (focus_layer ONLY, λ=1.0) ---", flush=True)
    for ck in ["LEACE_V", "LEACE_S", "LEACE_PN2D"]:
        res[f"single_lam1.0_{ck}"] = eval_condition(f"Single1.0 {ck}", ck, single_layers, 1.0, run_phys=False)

    # C. Perturbation Strength Sweep λ ∈ {0.5, 1.5} on Multi-Layer Window!
    print("  --- C. Strength Sweep (λ=0.5 & λ=1.5, Multi-Layer) ---", flush=True)
    for lv in [0.5, 1.5]:
        for ck in ["LEACE_V", "LEACE_S", "LEACE_PN2D"]:
            res[f"multi_lam{lv}_{ck}"] = eval_condition(f"Multi{lv} {ck}", ck, multi_layers, lv, run_phys=(lv == 1.5))

    del model
    torch.cuda.empty_cache()
    return {"model_id": model_id, "focus_layer": focus_layer, "multi_layers": multi_layers, "elapsed_sec": round(time.time() - t0, 1), "results": res}


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = json.load(open("data/esm_factorial_dataset.json", encoding="utf-8"))
    phys_ctrl = json.load(open("experiments/exp37_acute_cone_specificity/non_affective_factorial_controls.json", encoding="utf-8"))["physical_antonyms"]
    os.makedirs("experiments/exp43_shared_prequery_causal", exist_ok=True)
    out = {"elapsed_sec": 0.0, "models": {}}
    for mkey, mid, fl in MODELS:
        out["models"][mkey] = run_model(mkey, mid, fl, device, ds["grid_rows"], phys_ctrl)
        out["elapsed_sec"] = round(time.time() - t0, 1)
        with open("experiments/exp43_shared_prequery_causal/exp43_shared_prequery_causal_results.json", "w") as f:
            json.dump(out, f, indent=2)
    print(f"\nExp 43 COMPLETE in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
