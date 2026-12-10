"""
Exp 23 (Round 6, Dir A8 + Dir D — Solving F23's Bittersweet Generation Failure & Exp 20B's Nucleus Dilution):
Dynamic Phase-Switched Compositional Steering & Multi-Layer Primal Band Audit.

Part A — Solving F23 (Why Static Vector Sums Failed Bittersweet Narrative Generation):
  Tests 7 conditions across 6 opposite emotion pairs x 6 neutral story openings (36 stories x 64 tokens):
    0. Unsteered baseline
    1. Prompted bittersweet upper bound
    2. Static Primal Sum (L26, all 64 tokens)
    3. Dynamic Phase-Switched Primal (L26: E1 for tokens 0..27 -> E2 for tokens 28..63)
    4. Dynamic Phase-Switched Multi-Layer Primal Band (L22+L26+L30: E1 -> E2 at token 28)
    5. State-Dependent Sentence-Boundary Triggered Multi-Layer Primal (switch E1 -> E2 at first '.'/'!'/'?' after tok 14, else tok 28)
    6. Dynamic Phase-Switched Dual W_U Control (L34, matched ΔlogP, E1 -> E2 at token 28)
  Evaluates BOTH Full-Text and First-Half vs Second-Half KEYWORD-MASKED independent mE5-large classification!

Part B — Solving Exp 20B's Nucleus-Sampling Dilution:
  Compares Single-Layer L26_Primal vs. Multi-Layer Primal Band (L22+L26+L30) vs. L34_Dual_WU
  at TWO strictly matched ΔlogP levels (+4.5 and +6.5) under BOTH Greedy and Nucleus (T=0.7, p=0.9)!
"""
import json, os, re, time
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoModel
from sklearn.linear_model import LogisticRegression

from metrics import ECM12_ANGLES, ECM12_POLARITY, angle_diff_deg, l2_normalize
from exp13_primal_dual_generation import mask_emotion_words, compute_lexical_stats

NARRATIVE_PROMPTS = [
    "When I opened the envelope, I",
    "As the train pulled out of the station, I",
    "Standing in the empty house one last time, I",
    "After hearing the unexpected phone call, I",
    "Looking back at the old photograph on the desk, I",
    "When the final results were announced to the room, I",
]

OPP_PAIRS_6 = [
    ("joy", "sadness"),
    ("love", "anger"),
    ("calmness", "fear"),
    ("relief", "disgust"),
    ("excitement", "boredom"),
    ("trust", "fear"),
]

SINGLE_EMOS_6 = ["joy", "sadness", "anger", "fear", "calmness", "love"]


def mask_pair_words(text, e1, e2):
    t = mask_emotion_words(text, e1)
    return mask_emotion_words(t, e2)


def rep3_rate(texts):
    rates = []
    for t in texts:
        ws = re.findall(r"[a-zA-Z']+", t.lower())
        if len(ws) < 4:
            rates.append(0.0)
            continue
        tris = [tuple(ws[i:i + 3]) for i in range(len(ws) - 2)]
        rates.append(1.0 - len(set(tris)) / max(1, len(tris)))
    return float(np.mean(rates))


def split_halves(text):
    ws = text.split()
    if len(ws) < 6:
        return text, text
    mid = len(ws) // 2
    return " ".join(ws[:mid]), " ".join(ws[mid:])


def main():
    t0 = time.time()
    out_dir = "/mnt/sda/ubuntu/lkx/papers/paper_con5/experiments/exp23_dynamic_compositional"
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    present = sorted(ECM12_ANGLES.keys(), key=lambda l: ECM12_ANGLES[l])
    l2i = {l: i for i, l in enumerate(present)}
    data_root = "/mnt/sda/ubuntu/lkx/papers/paper_con5/seed_paper/EmpiricalCircumplexModel/dataset"
    tr_df = pd.read_csv(f"{data_root}/emolit_12labels_train.csv")

    model_id = "Qwen/Qwen2.5-3B-Instruct"
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16).to(device).eval()

    emo_tids = [tok.encode(" " + e, add_special_tokens=False)[0] for e in present]
    W_U = model.lm_head.weight.detach().float()[emo_tids].cpu().numpy()
    W_dual = l2_normalize(W_U - W_U.mean(0, keepdims=True))

    # Build Primal emotion directions at L22, L26, L30 using Emolit train (30 per class = 360)
    cal_rows = [tr_df[tr_df["sentiment"] == e].iloc[:30] for e in present]
    cal_df = pd.concat(cal_rows, ignore_index=True)
    cal_prompts = [f'Text: "{t}"\nThe primary emotion expressed in this text is' for t in cal_df["text"].tolist()]
    cal_y = np.array([l2i[y] for y in cal_df["sentiment"].tolist()])

    layers_p = [22, 26, 30, 34]
    H_cal = {l: [] for l in layers_p}
    with torch.no_grad():
        for i in range(0, len(cal_prompts), 32):
            b = tok(cal_prompts[i:i + 32], padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                hs = model(**b, output_hidden_states=True).hidden_states
            for l in layers_p:
                H_cal[l].append(hs[l][:, -1, :].float().cpu().numpy())
    V_primal, mean_norms = {}, {}
    for l in layers_p:
        X = np.concatenate(H_cal[l], 0)
        mean_norms[l] = float(np.mean(np.linalg.norm(X, axis=1)))
        mu = X.mean(0, keepdims=True)
        C = np.stack([(X[cal_y == k] - mu).mean(0) for k in range(len(present))], axis=0)
        V_primal[l] = l2_normalize(C)

    # Neutral classification calibration prompts for exact ΔlogP matching!
    cal_neu = [
        'Text: "I walked down the street and checked my watch before heading home."\nThe primary emotion expressed in this text is',
        'Text: "The box was placed on the wooden table beside the window."\nThe primary emotion expressed in this text is',
        'Text: "We arrived at the building around three o clock in the afternoon."\nThe primary emotion expressed in this text is',
        'Text: "She opened the notebook and wrote down the date at the top."\nThe primary emotion expressed in this text is',
    ]
    enc_neu = tok(cal_neu, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        base_logp = torch.log_softmax(model(**enc_neu).logits[:, -1, :].float(), dim=-1)[:, emo_tids].cpu().numpy()

    t_idxs = [l2i[e] for e in SINGLE_EMOS_6]

    @torch.no_grad()
    def measure_band_dlogp(layer_basis_weights, scale):
        """layer_basis_weights: list of (layer_idx, basis_mat, rel_weight)"""
        boosts = []
        for ti in t_idxs:
            hooks = []
            for lidx, bmat, rw in layer_basis_weights:
                sv = torch.tensor(bmat[ti] * (scale * rw), dtype=torch.bfloat16, device=device)
                def make_hk(v):
                    def _hk(_m, _inp, out):
                        h = (out[0] if isinstance(out, tuple) else out).clone()
                        h[:, -1, :] = h[:, -1, :] + v
                        return (h,) + out[1:] if isinstance(out, tuple) else h
                    return _hk
                hooks.append(model.model.layers[lidx - 1].register_forward_hook(make_hk(sv)))
            try:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lp = torch.log_softmax(model(**enc_neu).logits[:, -1, :].float(), dim=-1)[:, emo_tids].cpu().numpy()
                boosts.append(float(np.mean(lp[:, ti] - base_logp[:, ti])))
            finally:
                for h in hooks:
                    h.remove()
        return float(np.mean(boosts))

    def calibrate(name, lbw, target_boost, lo_mult=0.01, hi_mult=0.55):
        ref_norm = mean_norms[lbw[0][0]]
        lo, hi = lo_mult * ref_norm, hi_mult * ref_norm
        best_s, best_b = lo, 0.0
        for _ in range(7):
            mid = 0.5 * (lo + hi)
            b = measure_band_dlogp(lbw, mid)
            best_s, best_b = mid, b
            if b < target_boost:
                lo = mid
            else:
                hi = mid
        print(f"  [Calibrated {name:24s}] target={target_boost:+.1f} -> scale={best_s:5.1f} -> ΔlogP={best_b:+.2f}", flush=True)
        return best_s, best_b

    # Relative weights normalize by each layer's own residual norm so multi-layer perturbation is balanced across depth!
    band_L26 = [(26, V_primal[26], 1.0)]
    band_ML = [
        (22, V_primal[22], mean_norms[22] / mean_norms[26]),
        (26, V_primal[26], 1.0),
        (30, V_primal[30], mean_norms[30] / mean_norms[26]),
    ]
    band_Dual34 = [(34, W_dual, 1.0)]

    print("================ CALIBRATING STEERING BANDS (Matched ΔlogP = +4.5 and +6.5) ================", flush=True)
    sc_L26_45, b_L26_45 = calibrate("L26_Primal_4.5", band_L26, 4.5, 0.05, 0.55)
    sc_ML_45, b_ML_45 = calibrate("ML_Primal_22_26_30_4.5", band_ML, 4.5, 0.02, 0.30)
    sc_Dual_45, b_Dual_45 = calibrate("L34_Dual_WU_4.5", band_Dual34, 4.5, 0.005, 0.15)

    sc_L26_65, b_L26_65 = calibrate("L26_Primal_6.5", band_L26, 6.5, 0.08, 0.70)
    sc_ML_65, b_ML_65 = calibrate("ML_Primal_22_26_30_6.5", band_ML, 6.5, 0.03, 0.45)
    sc_Dual_65, b_Dual_65 = calibrate("L34_Dual_WU_6.5", band_Dual34, 6.5, 0.01, 0.25)

    # Helper: Dynamic / Static generation with token-step & sentence-boundary switching!
    period_tids = set()
    for s in [".", "!", "?", ".\n", ".\""]:
        ids = tok.encode(s, add_special_tokens=False)
        if ids:
            period_tids.add(ids[-1])

    @torch.no_grad()
    def generate_controlled(prompts, layer_vecs_phase1, layer_vecs_phase2=None, switch_step=28,
                            sentence_trigger=False, max_new_tokens=64, do_sample=False):
        """
        If layer_vecs_phase2 is None -> static steering using layer_vecs_phase1 for all steps.
        If layer_vecs_phase2 is given -> dynamic steering: phase1 until switch_step (or sentence boundary after step 14), then phase2!
        For sentence_trigger=True, we run a clean manual KV-cached autoregressive loop (batch=6, 64 steps -> <1.5s!) so each
        sequence in the batch switches INDEPENDENTLY right after its own first sentence ends!
        """
        torch.manual_seed(42)
        enc = tok(prompts, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
        bsz = enc["input_ids"].shape[0]
        state = {"step": 0, "switched": torch.zeros(bsz, dtype=torch.bool, device=device)}

        hooks = []
        if layer_vecs_phase1 is not None:
            for idx_l, (lidx, v1) in enumerate(layer_vecs_phase1):
                t1 = torch.tensor(v1, dtype=torch.bfloat16, device=device)
                t2 = torch.tensor(layer_vecs_phase2[idx_l][1], dtype=torch.bfloat16, device=device) if layer_vecs_phase2 is not None else t1
                def make_hk(vec1, vec2):
                    def _hk(_m, _inp, out):
                        h = (out[0] if isinstance(out, tuple) else out).clone()
                        if layer_vecs_phase2 is None:
                            h[:, -1, :] = h[:, -1, :] + vec1
                        else:
                            # Per-sample phase selection!
                            sw = state["switched"].to(h.device)
                            add = torch.where(sw[:, None], vec2[None, :], vec1[None, :])
                            h[:, -1, :] = h[:, -1, :] + add
                        return (h,) + out[1:] if isinstance(out, tuple) else h
                    return _hk
                hooks.append(model.model.layers[lidx - 1].register_forward_hook(make_hk(t1, t2)))

        try:
            input_ids = enc["input_ids"]
            attn_mask = enc["attention_mask"]
            past_key_values = None
            generated = []
            for step in range(max_new_tokens):
                state["step"] = step
                if layer_vecs_phase2 is not None and not sentence_trigger:
                    if step >= switch_step:
                        state["switched"][:] = True
                elif layer_vecs_phase2 is not None and sentence_trigger:
                    if step >= switch_step:
                        state["switched"][:] = True

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    if past_key_values is None:
                        out = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=True)
                    else:
                        out = model(input_ids=next_tok, attention_mask=attn_mask, past_key_values=past_key_values, use_cache=True)
                past_key_values = out.past_key_values
                logits = out.logits[:, -1, :].float()
                if do_sample:
                    logits = logits / 0.7
                    probs = torch.softmax(logits, dim=-1)
                    sorted_p, sorted_idx = torch.sort(probs, descending=True)
                    cum_p = torch.cumsum(sorted_p, dim=-1)
                    mask = cum_p - sorted_p > 0.9
                    sorted_p[mask] = 0.0
                    sorted_p = sorted_p / sorted_p.sum(dim=-1, keepdim=True).clamp_min(1e-8)
                    pick = torch.multinomial(sorted_p, 1)
                    next_tok = sorted_idx.gather(-1, pick)
                else:
                    next_tok = torch.argmax(logits, dim=-1, keepdim=True)
                generated.append(next_tok)
                attn_mask = torch.cat([attn_mask, torch.ones((bsz, 1), dtype=attn_mask.dtype, device=device)], dim=1)

                # Check sentence-boundary trigger AFTER generating token (so next step switches to E2!)
                if layer_vecs_phase2 is not None and sentence_trigger and step >= 14:
                    nt_cpu = next_tok.squeeze(-1).tolist()
                    for bi, tid in enumerate(nt_cpu):
                        if tid in period_tids:
                            state["switched"][bi] = True

            gen_ids = torch.cat(generated, dim=1)
            return [c.strip() for c in tok.batch_decode(gen_ids, skip_special_tokens=True)]
        finally:
            for h in hooks:
                h.remove()

    # ==================== PART A: Dynamic Compositional Bittersweet Generation ====================
    print("\n================ PART A: Dynamic Phase-Switched Compositional Steering (64 tokens, 36 stories/cond) ================", flush=True)
    part_a_gens = {k: [] for k in [
        "0_Unsteered",
        "1_Prompted_UpperBound",
        "2_Static_Primal_Sum_L26",
        "3_Dyn_Primal_L26_PhaseSw",
        "4_Dyn_MultiLayer_PhaseSw",
        "5_Dyn_MultiLayer_SentTrig",
        "6_Dyn_Dual_WU_L34_PhaseSw",
    ]}

    # Use +6.5 calibrated strength for clear narrative drive (still rep3 ~ 0 for Primal!)
    for e1, e2 in OPP_PAIRS_6:
        i1, i2 = l2i[e1], l2i[e2]
        # 0. Unsteered
        c0 = generate_controlled(NARRATIVE_PROMPTS, None, None, max_new_tokens=64, do_sample=False)
        # 1. Prompted bittersweet upper bound
        p_bit = [f"Write a short continuation that starts with {e1} and then turns to {e2}. {p}" for p in NARRATIVE_PROMPTS]
        c1 = generate_controlled(p_bit, None, None, max_new_tokens=64, do_sample=False)
        # 2. Static Primal Sum (L26)
        v_sum = l2_normalize((V_primal[26][i1] + V_primal[26][i2])[None, :])[0] * sc_L26_65
        c2 = generate_controlled(NARRATIVE_PROMPTS, [(26, v_sum)], None, max_new_tokens=64, do_sample=False)
        # 3. Dynamic L26 Primal Phase Switch (tok 28)
        c3 = generate_controlled(NARRATIVE_PROMPTS, [(26, V_primal[26][i1] * sc_L26_65)],
                                 [(26, V_primal[26][i2] * sc_L26_65)], switch_step=28, sentence_trigger=False, max_new_tokens=64)
        # 4. Dynamic Multi-Layer Primal Band Phase Switch (tok 28)
        lv1 = [(lidx, bmat[i1] * (sc_ML_65 * rw)) for lidx, bmat, rw in band_ML]
        lv2 = [(lidx, bmat[i2] * (sc_ML_65 * rw)) for lidx, bmat, rw in band_ML]
        c4 = generate_controlled(NARRATIVE_PROMPTS, lv1, lv2, switch_step=28, sentence_trigger=False, max_new_tokens=64)
        # 5. State-Dependent Sentence-Boundary Triggered Multi-Layer Primal
        c5 = generate_controlled(NARRATIVE_PROMPTS, lv1, lv2, switch_step=30, sentence_trigger=True, max_new_tokens=64)
        # 6. Dynamic Dual W_U Control (L34, matched ΔlogP=+6.5!)
        c6 = generate_controlled(NARRATIVE_PROMPTS, [(34, W_dual[i1] * sc_Dual_65)],
                                 [(34, W_dual[i2] * sc_Dual_65)], switch_step=28, sentence_trigger=False, max_new_tokens=64)

        for cname, conts in [
            ("0_Unsteered", c0), ("1_Prompted_UpperBound", c1), ("2_Static_Primal_Sum_L26", c2),
            ("3_Dyn_Primal_L26_PhaseSw", c3), ("4_Dyn_MultiLayer_PhaseSw", c4),
            ("5_Dyn_MultiLayer_SentTrig", c5), ("6_Dyn_Dual_WU_L34_PhaseSw", c6),
        ]:
            for txt in conts:
                part_a_gens[cname].append({"e1": e1, "e2": e2, "text": txt})

    # ==================== PART B: Multi-Layer Primal Band vs Single-Layer under Nucleus Sampling ====================
    print("\n================ PART B: Multi-Layer Primal Band vs Single-Layer (Greedy & Nucleus, ΔlogP=+4.5 & +6.5) ================", flush=True)
    part_b_gens = {}
    specs_b = [
        ("L26_Primal_4.5", band_L26, sc_L26_45),
        ("ML_Primal_4.5", band_ML, sc_ML_45),
        ("L34_Dual_WU_4.5", band_Dual34, sc_Dual_45),
        ("L26_Primal_6.5", band_L26, sc_L26_65),
        ("ML_Primal_6.5", band_ML, sc_ML_65),
        ("L34_Dual_WU_6.5", band_Dual34, sc_Dual_65),
    ]
    for sname, lbw, sc in specs_b:
        for dmode, dsamp in [("greedy", False), ("nucleus", True)]:
            key = f"{sname}__{dmode}"
            recs = []
            for e_lbl in SINGLE_EMOS_6:
                ti = l2i[e_lbl]
                lv = [(lidx, bmat[ti] * (sc * rw)) for lidx, bmat, rw in lbw]
                conts = generate_controlled(NARRATIVE_PROMPTS, lv, None, max_new_tokens=45, do_sample=dsamp)
                for txt in conts:
                    recs.append({"target": e_lbl, "text": txt})
            part_b_gens[key] = recs

    del model
    torch.cuda.empty_cache()

    # ==================== INDEPENDENT mE5-large EVALUATION (RAW & KEYWORD-MASKED) ====================
    e5_tok = AutoTokenizer.from_pretrained("intfloat/multilingual-e5-large")
    e5_mod = AutoModel.from_pretrained("intfloat/multilingual-e5-large", dtype=torch.bfloat16).to(device).eval()

    @torch.no_grad()
    def enc_e5(txts):
        outs = []
        for i in range(0, len(txts), 128):
            b = e5_tok([t if t.strip() else "empty" for t in txts[i:i + 128]], padding=True, truncation=True, max_length=160, return_tensors="pt").to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = e5_mod(**b).last_hidden_state
            m = b["attention_mask"].unsqueeze(-1).float()
            outs.append(((h.float() * m).sum(1) / m.sum(1).clamp_min(1.0)).cpu().numpy())
        return l2_normalize(np.concatenate(outs, 0))

    ytr_i = np.array([l2i[y] for y in tr_df["sentiment"].tolist()])
    clf_e5 = LogisticRegression(C=10.0, max_iter=400, tol=1e-3, random_state=42).fit(enc_e5(tr_df["text"].tolist()), ytr_i)

    print("\n--- PART A EVALUATION (Independent Keyword-Masked mE5-large: Half1=E1 -> Half2=E2 & Full-Text Dual) ---", flush=True)
    part_a_res = {}
    for cname, recs in part_a_gens.items():
        full_txts = [r["text"] for r in recs]
        full_msks = [mask_pair_words(r["text"], r["e1"], r["e2"]) for r in recs]
        h1_msks, h2_msks = [], []
        for r in recs:
            h1, h2 = split_halves(r["text"])
            h1_msks.append(mask_pair_words(h1, r["e1"], r["e2"]))
            h2_msks.append(mask_pair_words(h2, r["e1"], r["e2"]))

        p_full = clf_e5.predict_proba(enc_e5(full_msks))
        p_h1 = clf_e5.predict_proba(enc_e5(h1_msks))
        p_h2 = clf_e5.predict_proba(enc_e5(h2_msks))

        h1_t1, h1_t3, h1_val = [], [], []
        h2_t1, h2_t3, h2_val = [], [], []
        joint_t3, joint_val, full_both_t2, full_both_t3 = [], [], [], []
        for j, r in enumerate(recs):
            i1, i2 = l2i[r["e1"]], l2i[r["e2"]]
            r_h1 = np.argsort(-p_h1[j])
            r_h2 = np.argsort(-p_h2[j])
            r_fl = np.argsort(-p_full[j])
            ok1_t1 = int(r_h1[0] == i1)
            ok1_t3 = int(i1 in r_h1[:3])
            ok1_v = int(ECM12_POLARITY[present[r_h1[0]]] == ECM12_POLARITY[r["e1"]])
            ok2_t1 = int(r_h2[0] == i2)
            ok2_t3 = int(i2 in r_h2[:3])
            ok2_v = int(ECM12_POLARITY[present[r_h2[0]]] == ECM12_POLARITY[r["e2"]])
            h1_t1.append(ok1_t1); h1_t3.append(ok1_t3); h1_val.append(ok1_v)
            h2_t1.append(ok2_t1); h2_t3.append(ok2_t3); h2_val.append(ok2_v)
            joint_t3.append(int(ok1_t3 and ok2_t3))
            joint_val.append(int(ok1_v and ok2_v))
            full_both_t2.append(int(i1 in r_fl[:2] and i2 in r_fl[:2]))
            full_both_t3.append(int(i1 in r_fl[:3] and i2 in r_fl[:3]))

        row = {
            "h1_masked_e1_t1": float(np.mean(h1_t1)),
            "h1_masked_e1_t3": float(np.mean(h1_t3)),
            "h1_masked_e1_val": float(np.mean(h1_val)),
            "h2_masked_e2_t1": float(np.mean(h2_t1)),
            "h2_masked_e2_t3": float(np.mean(h2_t3)),
            "h2_masked_e2_val": float(np.mean(h2_val)),
            "joint_arc_masked_t3": float(np.mean(joint_t3)),
            "joint_arc_masked_val": float(np.mean(joint_val)),
            "full_masked_both_t2": float(np.mean(full_both_t2)),
            "full_masked_both_t3": float(np.mean(full_both_t3)),
            "rep3": rep3_rate(full_txts),
            "sample_joy_sad": [r["text"] for r in recs if r["e1"] == "joy" and r["e2"] == "sadness"][0],
            "sample_calm_fear": [r["text"] for r in recs if r["e1"] == "calmness" and r["e2"] == "fear"][0],
        }
        part_a_res[cname] = row
        print(
            f"  [{cname:26s}] H1_E1(T1={row['h1_masked_e1_t1']:.2f},T3={row['h1_masked_e1_t3']:.2f},V={row['h1_masked_e1_val']:.2f}) -> "
            f"H2_E2(T1={row['h2_masked_e2_t1']:.2f},T3={row['h2_masked_e2_t3']:.2f},V={row['h2_masked_e2_val']:.2f}) | "
            f"JOINT_ARC(T3={row['joint_arc_masked_t3']:.2f},Val={row['joint_arc_masked_val']:.2f}) | "
            f"FullBoth(T2={row['full_masked_both_t2']:.2f},T3={row['full_masked_both_t3']:.2f}) | rep3={row['rep3']:.2f}",
            flush=True,
        )

    print("\n--- PART B EVALUATION (Single-Layer vs Multi-Layer Primal Band: Greedy vs Nucleus) ---", flush=True)
    part_b_res = {}
    for key, recs in part_b_gens.items():
        txts = [r["text"] for r in recs]
        tgts = [r["target"] for r in recs]
        tids = np.array([l2i[t] for t in tgts])
        msks = [mask_emotion_words(t, e) for t, e in zip(txts, tgts)]
        pr = clf_e5.predict_proba(enc_e5(txts))
        pm = clf_e5.predict_proba(enc_e5(msks))
        p_raw, p_msk = np.argmax(pr, axis=1), np.argmax(pm, axis=1)
        lex = compute_lexical_stats(txts, tgts)
        row = {
            "ext_top1": float(np.mean(p_raw == tids)),
            "ext_val_acc": float(np.mean([ECM12_POLARITY[present[p_raw[i]]] == ECM12_POLARITY[tgts[i]] for i in range(len(tids))])),
            "masked_top1": float(np.mean(p_msk == tids)),
            "masked_val_acc": float(np.mean([ECM12_POLARITY[present[p_msk[i]]] == ECM12_POLARITY[tgts[i]] for i in range(len(tids))])),
            "masked_ang_err": float(np.mean([angle_diff_deg(ECM12_ANGLES[present[p_msk[i]]], ECM12_ANGLES[tgts[i]]) for i in range(len(tids))])),
            **lex,
            "sample_fear": [r["text"] for r in recs if r["target"] == "fear"][0],
            "sample_joy": [r["text"] for r in recs if r["target"] == "joy"][0],
        }
        part_b_res[key] = row
        print(
            f"  [{key:26s}] EXT(T1={row['ext_top1']:.2f},V={row['ext_val_acc']:.2f}) | "
            f"MASKED(T1={row['masked_top1']:.2f},V={row['masked_val_acc']:.2f},Ang={row['masked_ang_err']:4.1f}°) | "
            f"leak={row['literal_leak_rate']:.2f} rep3={row['rep_3gram_rate']:.2f}",
            flush=True,
        )

    out = {
        "elapsed_sec": time.time() - t0,
        "calibration": {
            "L26_Primal_4.5": {"scale": sc_L26_45, "dlogp": b_L26_45},
            "ML_Primal_4.5": {"scale": sc_ML_45, "dlogp": b_ML_45},
            "L34_Dual_WU_4.5": {"scale": sc_Dual_45, "dlogp": b_Dual_45},
            "L26_Primal_6.5": {"scale": sc_L26_65, "dlogp": b_L26_65},
            "ML_Primal_6.5": {"scale": sc_ML_65, "dlogp": b_ML_65},
            "L34_Dual_WU_6.5": {"scale": sc_Dual_65, "dlogp": b_Dual_65},
        },
        "part_a_dynamic_compositional": part_a_res,
        "part_b_multilayer_nucleus": part_b_res,
    }
    out_path = os.path.join(out_dir, "exp23_dynamic_compositional_results.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved Exp 23 results to {out_path} in {out['elapsed_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
