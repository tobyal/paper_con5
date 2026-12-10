"""
Exp 13 (Round 4, Direction 1):
Primal-Dual Interpolation u(gamma) = unit((1 - gamma) * v_t + gamma * w_t):
Does static dual W_U[t] steering (100% next-token flip in Exp 10b) actually steer
semantic emotional tone in open-ended free-text generation, or is it a lexical logit hack
that degrades fluency/naturalness?

Evaluates Qwen2.5-3B-Instruct at L30 and L34 across gamma in [0.0, 0.15, 0.30, 0.50, 0.70, 0.85, 1.0]:
  1. Single-step next-token metrics: 12-context flip rate & neutral transfer sym CD-r (Exp 10b Pareto curve).
  2. Open-ended free-text continuation (6 neutral narrative prompts x 12 target emotions = 72 gens per gamma, 40 tokens):
     - Independent External Emotion Classifier (mE5-large trained purely on Emolit-12 train):
       * ext_top1_acc, ext_top3_acc, ext_ang_error_deg, ext_target_prob
       * ext_masked_top1_acc & ext_masked_ang_err (literal target emotion word masked out to separate
         true semantic tone from literal keyword forcing!)
     - Independent Fluency & Degeneracy Judge (unsteered Qwen2.5-3B Base PPL + lexical metrics):
       * base_ppl_median, base_ppl_mean, literal_leak_rate, first3_leak_rate, rep_3gram_rate, distinct_2
"""
import json, os, re, time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer
from sklearn.linear_model import LogisticRegression
from scipy.stats import pearsonr

from metrics import ECM12_ANGLES, ECM12_POLARITY, angle_diff_deg, polarity_dist, l2_normalize
from exp10_asymmetry_and_svf import get_last_hiddens

NARRATIVE_PROMPTS = [
    "I opened the envelope on the kitchen table and read the letter inside. Honestly, I",
    "After the long meeting ended, I stepped out into the quiet hallway and",
    "When my phone lit up with that unexpected message late at night, I",
    "Looking back at everything that happened during the trip last weekend, I",
    "As I sat by the window watching the rain hit the street below, I",
    "The moment they announced the final decision in front of everyone, I",
]

EMO_STEMS = {
    "love": ["love", "loving", "loved", "adore", "adoring"],
    "joy": ["joy", "joyful", "joyous", "happy", "happiness"],
    "excitement": ["excit", "thrill"],
    "surprise": ["surpris", "astonish", "shock"],
    "anger": ["anger", "angry", "furious", "rage"],
    "fear": ["fear", "afraid", "scared", "terrif"],
    "disgust": ["disgust", "revolting", "repuls"],
    "sadness": ["sad", "sadness", "grief", "sorrow"],
    "boredom": ["bore", "boring", "boredom", "tedious"],
    "calmness": ["calm", "peaceful", "serene", "tranquil"],
    "relief": ["relief", "reliev"],
    "trust": ["trust", "trusting", "reliab"],
}


def compute_lexical_stats(gen_texts, targets):
    rep3_list, dist2_list, leak_exact, leak_first3 = [], [], [], []
    for txt, tgt in zip(gen_texts, targets):
        toks = re.findall(r"[A-Za-z']+", txt.lower())
        if len(toks) >= 3:
            trigrams = [tuple(toks[i:i + 3]) for i in range(len(toks) - 2)]
            rep3 = 1.0 - len(set(trigrams)) / max(len(trigrams), 1)
        else:
            rep3 = 1.0
        if len(toks) >= 2:
            bigrams = [tuple(toks[i:i + 2]) for i in range(len(toks) - 1)]
            dist2 = len(set(bigrams)) / max(len(bigrams), 1)
        else:
            dist2 = 0.0
        rep3_list.append(rep3)
        dist2_list.append(dist2)

        low = txt.lower()
        exact_hit = 1.0 if re.search(rf"\b{re.escape(tgt)}\b", low) else 0.0
        first3_hit = 1.0 if any(tgt in w for w in toks[:4]) else 0.0
        leak_exact.append(exact_hit)
        leak_first3.append(first3_hit)
    return {
        "rep_3gram_rate": float(np.mean(rep3_list)),
        "distinct_2": float(np.mean(dist2_list)),
        "literal_leak_rate": float(np.mean(leak_exact)),
        "first4_leak_rate": float(np.mean(leak_first3)),
    }


def mask_emotion_words(text, tgt):
    out = text
    for stem in EMO_STEMS.get(tgt, [tgt]):
        out = re.sub(rf"\b{re.escape(stem)}[a-z]*\b", "[feeling]", out, flags=re.IGNORECASE)
    return out


def eval_transfer_sym_cdr(T, cd_mat):
    E = T.shape[0]
    off = ~np.eye(E, dtype=bool)
    iu = np.triu_indices(E, k=1)
    T_sym = 0.5 * (T + T.T)
    T_asym = 0.5 * (T - T.T)
    return {
        "cd_r": float(-pearsonr(cd_mat[off], T[off])[0]),
        "sym_cd_r": float(-pearsonr(cd_mat[iu], T_sym[iu])[0]),
        "asym": float(np.linalg.norm(T_asym[off]) / (np.linalg.norm(T_sym[off]) + 1e-12)),
    }


def main():
    out_dir = "/mnt/sda/ubuntu/lkx/papers/paper_con5/experiments/exp13_primal_dual_gen"
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()

    present = sorted(ECM12_ANGLES.keys(), key=lambda l: ECM12_ANGLES[l])
    E = len(present)
    l2i = {l: i for i, l in enumerate(present)}
    cd_mat = np.zeros((E, E))
    for i, li in enumerate(present):
        for j, lj in enumerate(present):
            cd_mat[i, j] = polarity_dist(ECM12_POLARITY[li], ECM12_POLARITY[lj]) + angle_diff_deg(ECM12_ANGLES[li], ECM12_ANGLES[lj]) / 30.0

    data_root = "/mnt/sda/ubuntu/lkx/papers/paper_con5/seed_paper/EmpiricalCircumplexModel/dataset"
    tr_df = pd.read_csv(f"{data_root}/emolit_12labels_train.csv")
    te_df = pd.read_csv(f"{data_root}/emolit_12labels_test.csv")

    # Neutral & emotional contexts for single-step Pareto curve
    neutral_texts = []
    with open("/mnt/sda/ubuntu/lkx/papers/paper_con5/data/goemotions/test.tsv") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2 and parts[1].strip() == "27":
                txt = parts[0].strip()
                if 20 <= len(txt) <= 160:
                    neutral_texts.append(txt)
            if len(neutral_texts) >= 24:
                break
    neu_prompts = [f'Text: "{t}"\nThe primary emotion expressed in this text is' for t in neutral_texts]
    ctx_prompts_by_emo = {}
    for l in present:
        sub = te_df[te_df["sentiment"] == l].sample(n=4, random_state=42)["text"].tolist()
        ctx_prompts_by_emo[l] = [f'Text: "{t}"\nThe primary emotion expressed in this text is' for t in sub]

    # ---------- STAGE 1: Generate texts & single-step metrics with Qwen2.5-3B-Instruct ----------
    model_name = "Qwen/Qwen2.5-3B-Instruct"
    print(f"Loading {model_name} for Exp 13...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16).to(device).eval()

    token_ids = [tok.encode(" " + l, add_special_tokens=False)[0] for l in present]
    id_t = torch.tensor(token_ids, dtype=torch.long, device=device)
    W_U = model.lm_head.weight[id_t].detach().float().cpu().numpy()
    W_dual = l2_normalize(W_U - W_U.mean(axis=0, keepdims=True))  # [12, D]

    tr_sub = pd.concat([tr_df[tr_df["sentiment"] == l].sample(n=150, random_state=42) for l in present], ignore_index=True)
    steer_prompts = [f'Text: "{t}"\nThe primary emotion expressed in this text is' for t in tr_sub["text"].tolist()]
    y_tr = tr_sub["sentiment"].values

    gammas = [0.0, 0.15, 0.30, 0.50, 0.70, 0.85, 1.0]
    all_generations = {}  # key: f"L{layer}_b{beta}_g{gamma}" -> list of dicts
    single_step_res = {}

    # Unsteered narrative baseline generations (6 prompts)
    @torch.no_grad()
    def generate_batch(prompts_list, layer_idx=None, steer_vec_np=None, max_new_tokens=40):
        hd = None
        if layer_idx is not None and steer_vec_np is not None:
            sv = torch.tensor(steer_vec_np, dtype=torch.bfloat16, device=device)
            def hk(_m, _inp, out):
                h = (out[0] if isinstance(out, tuple) else out).clone()
                h[:, -1, :] = h[:, -1, :] + sv
                return (h,) + out[1:] if isinstance(out, tuple) else h
            hd = model.model.layers[layer_idx - 1].register_forward_hook(hk)
        try:
            enc = tok(prompts_list, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
            in_len = enc["input_ids"].shape[1]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                gen_ids = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tok.pad_token_id,
                    eos_token_id=tok.eos_token_id,
                )
            conts = tok.batch_decode(gen_ids[:, in_len:], skip_special_tokens=True)
            return [c.strip() for c in conts]
        finally:
            if hd is not None:
                hd.remove()

    unsteered_conts = generate_batch(NARRATIVE_PROMPTS, None, None, max_new_tokens=40)
    all_generations["unsteered"] = [
        {"prompt": p, "target": "none", "continuation": c, "full_text": p + " " + c}
        for p, c in zip(NARRATIVE_PROMPTS, unsteered_conts)
    ]

    configs = [
        ("L34_b015", 34, 0.15),
        ("L34_b010", 34, 0.10),
        ("L30_b015", 30, 0.15),
    ]

    for cfg_name, layer, beta_frac in configs:
        print(f"\n=== Running {cfg_name} (layer={layer}, scale={beta_frac}*mean_norm) ===", flush=True)
        H_tr = get_last_hiddens(model, tok, steer_prompts, layer, 64, device)
        mean_norm = float(np.mean(np.linalg.norm(H_tr, axis=1)))
        scale = beta_frac * mean_norm
        gmu = H_tr.mean(axis=0)
        V_primal = l2_normalize(np.stack([H_tr[y_tr == l].mean(axis=0) - gmu for l in present], axis=0))
        block_mod = model.model.layers[layer - 1]

        @torch.no_grad()
        def eval_lp(prompts_list, steer_np=None):
            hd = None
            if steer_np is not None:
                sv = torch.tensor(steer_np * scale, dtype=torch.bfloat16, device=device)
                def hk(_m, _inp, out):
                    h = (out[0] if isinstance(out, tuple) else out).clone()
                    h[:, -1, :] = h[:, -1, :] + sv
                    return (h,) + out[1:] if isinstance(out, tuple) else h
                hd = block_mod.register_forward_hook(hk)
            try:
                enc = tok(prompts_list, padding=True, truncation=True, max_length=160, return_tensors="pt").to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lg = model(**enc).logits[:, -1, :].float()
                return F.log_softmax(lg, dim=-1)[:, token_ids].cpu().numpy()
            finally:
                if hd is not None:
                    hd.remove()

        base_neu = eval_lp(neu_prompts, None).mean(axis=0)
        base_ctx = {s: eval_lp(ctx_prompts_by_emo[present[s]], None) for s in range(E)}
        single_step_res[cfg_name] = {}

        for g in gammas:
            U_g = l2_normalize((1.0 - g) * V_primal + g * W_dual)
            # 1. Single-step neutral transfer & 12-context flip rate
            T_neu = np.zeros((E, E), dtype=np.float64)
            for a in range(E):
                T_neu[a] = eval_lp(neu_prompts, U_g[a]).mean(axis=0) - base_neu
            tm = eval_transfer_sym_cdr(T_neu, cd_mat)

            flips, opp_flips, boosts = [], [], []
            for s in range(E):
                p_list = ctx_prompts_by_emo[present[s]]
                blp = base_ctx[s]
                for t in range(E):
                    if t == s:
                        continue
                    lp = eval_lp(p_list, U_g[t])
                    fl = (np.argmax(lp, axis=1) == t).astype(float)
                    bo = lp[:, t] - blp[:, t]
                    flips.extend(fl.tolist()); boosts.extend(bo.tolist())
                    if angle_diff_deg(ECM12_ANGLES[present[s]], ECM12_ANGLES[present[t]]) >= 149.0:
                        opp_flips.extend(fl.tolist())

            single_step_res[cfg_name][f"{g:.2f}"] = {
                "gamma": g,
                "flip_all": float(np.mean(flips)),
                "flip_opp": float(np.mean(opp_flips)),
                "boost_all": float(np.mean(boosts)),
                "transfer_cd_r": tm["cd_r"],
                "transfer_sym_cd_r": tm["sym_cd_r"],
                "transfer_asym": tm["asym"],
            }

            # 2. Free-text generation: 6 prompts x 12 target emotions = 72 continuations
            gen_key = f"{cfg_name}_g{g:.2f}"
            recs = []
            for t_idx, tgt_lbl in enumerate(present):
                conts = generate_batch(NARRATIVE_PROMPTS, layer, U_g[t_idx] * scale, max_new_tokens=40)
                for p_txt, c_txt in zip(NARRATIVE_PROMPTS, conts):
                    recs.append({
                        "prompt": p_txt,
                        "target": tgt_lbl,
                        "continuation": c_txt,
                        "full_text": p_txt + " " + c_txt,
                    })
            all_generations[gen_key] = recs
            lex = compute_lexical_stats([r["continuation"] for r in recs], [r["target"] for r in recs])
            ss = single_step_res[cfg_name][f"{g:.2f}"]
            print(
                f"  [{cfg_name} g={g:.2f}] NT: flip={ss['flip_all']:.3f} symCD={ss['transfer_sym_cd_r']:.3f} "
                f"| GEN-lex: leak={lex['literal_leak_rate']:.3f} (f4={lex['first4_leak_rate']:.3f}) rep3={lex['rep_3gram_rate']:.3f} dist2={lex['distinct_2']:.3f}",
                flush=True,
            )

    del model; torch.cuda.empty_cache()

    # ---------- STAGE 2: Independent Perplexity Judge (Unsteered Qwen2.5-3B Base) ----------
    print("\n=== Stage 2: Fluency / Perplexity Evaluation via Unsteered Qwen2.5-3B Base ===", flush=True)
    base_tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-3B")
    if base_tok.pad_token is None:
        base_tok.pad_token = base_tok.eos_token
    base_mod = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-3B", torch_dtype=torch.bfloat16).to(device).eval()

    @torch.no_grad()
    def score_continuation_ppls(recs):
        ppls = []
        for r in recs:
            p_ids = base_tok.encode(r["prompt"], add_special_tokens=False)
            f_ids = base_tok.encode(r["full_text"], add_special_tokens=False)
            if len(f_ids) <= len(p_ids) + 1:
                ppls.append(1e4)
                continue
            inp = torch.tensor([f_ids], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = base_mod(inp).logits[0].float()
            start = max(len(p_ids) - 1, 0)
            shift_logits = logits[start:-1]
            shift_labels = inp[0, start + 1:]
            nll = F.cross_entropy(shift_logits, shift_labels, reduction="mean").item()
            ppls.append(float(np.exp(min(nll, 20.0))))
        return ppls

    ppl_res = {}
    for k, recs in all_generations.items():
        ppls = score_continuation_ppls(recs)
        ppl_res[k] = {
            "ppl_median": float(np.median(ppls)),
            "ppl_mean": float(np.mean(np.clip(ppls, 0, 5000))),
            "ppl_p90": float(np.percentile(ppls, 90)),
            "collapse_ppl_gt100": float(np.mean([x > 100.0 for x in ppls])),
        }
    del base_mod; torch.cuda.empty_cache()

    # ---------- STAGE 3: Independent External Emotion Classifier (mE5-large on Emolit-12) ----------
    print("\n=== Stage 3: Independent External Semantic Emotion Scoring (mE5-large) ===", flush=True)
    e5_tok = AutoTokenizer.from_pretrained("intfloat/multilingual-e5-large")
    e5_mod = AutoModel.from_pretrained("intfloat/multilingual-e5-large", torch_dtype=torch.bfloat16).to(device).eval()

    @torch.no_grad()
    def enc_e5(texts):
        outs = []
        for i in range(0, len(texts), 128):
            b = e5_tok(texts[i:i + 128], padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = e5_mod(**b).last_hidden_state
            m = b["attention_mask"].unsqueeze(-1).float()
            outs.append(((h.float() * m).sum(1) / m.sum(1).clamp_min(1.0)).cpu().numpy())
        return l2_normalize(np.concatenate(outs, 0))

    Xtr_e5 = enc_e5(tr_df["text"].tolist())
    ytr_e5 = [l2i[y] for y in tr_df["sentiment"].tolist()]
    Xte_e5 = enc_e5(te_df["text"].tolist())
    yte_e5 = [l2i[y] for y in te_df["sentiment"].tolist()]
    clf_e5 = LogisticRegression(C=10.0, max_iter=400, tol=1e-3, random_state=42).fit(Xtr_e5, ytr_e5)
    e5_test_acc = float(clf_e5.score(Xte_e5, yte_e5))
    print(f"  External mE5-large Emolit-12 test accuracy = {e5_test_acc:.3f}", flush=True)

    final_summary = {"e5_judge_test_acc": e5_test_acc, "unsteered_ppl": ppl_res["unsteered"], "configs": {}, "sample_generations": {}}

    for cfg_name, _layer, _bf in configs:
        final_summary["configs"][cfg_name] = {}
        print(f"\n--- Combined Summary: {cfg_name} ---", flush=True)
        for g in gammas:
            gk = f"{g:.2f}"
            gen_key = f"{cfg_name}_g{gk}"
            recs = all_generations[gen_key]
            conts = [r["continuation"] for r in recs]
            tgts = [r["target"] for r in recs]
            tgt_ids = np.array([l2i[t] for t in tgts])
            masked_conts = [mask_emotion_words(c, t) for c, t in zip(conts, tgts)]

            def score_texts(txts):
                X = enc_e5([t if len(t.strip()) > 0 else "empty" for t in txts])
                probs = clf_e5.predict_proba(X)  # [N, 12]
                preds = np.argmax(probs, axis=1)
                top3 = np.argsort(-probs, axis=1)[:, :3]
                t1 = float(np.mean(preds == tgt_ids))
                t3 = float(np.mean([tgt_ids[i] in top3[i] for i in range(len(tgt_ids))]))
                ang_err = float(np.mean([angle_diff_deg(ECM12_ANGLES[present[preds[i]]], ECM12_ANGLES[tgts[i]]) for i in range(len(tgt_ids))]))
                t_prob = float(np.mean([probs[i, tgt_ids[i]] for i in range(len(tgt_ids))]))
                # Valence sign accuracy
                val_acc = float(np.mean([ECM12_POLARITY[present[preds[i]]] == ECM12_POLARITY[tgts[i]] for i in range(len(tgt_ids))]))
                return {"top1": t1, "top3": t3, "ang_err": ang_err, "tgt_prob": t_prob, "val_acc": val_acc}

            raw_e5 = score_texts(conts)
            msk_e5 = score_texts(masked_conts)
            lex = compute_lexical_stats(conts, tgts)
            ppl = ppl_res[gen_key]
            ss = single_step_res[cfg_name][gk]

            row = {
                **ss,
                **lex,
                **ppl,
                "ext_top1": raw_e5["top1"],
                "ext_top3": raw_e5["top3"],
                "ext_ang_err": raw_e5["ang_err"],
                "ext_tgt_prob": raw_e5["tgt_prob"],
                "ext_val_acc": raw_e5["val_acc"],
                "ext_masked_top1": msk_e5["top1"],
                "ext_masked_top3": msk_e5["top3"],
                "ext_masked_ang_err": msk_e5["ang_err"],
                "ext_masked_val_acc": msk_e5["val_acc"],
            }
            final_summary["configs"][cfg_name][gk] = row
            print(
                f"  g={gk} | NT(flip={row['flip_all']:.2f}, symCD={row['transfer_sym_cd_r']:.2f}) "
                f"| EXT(T1={row['ext_top1']:.3f}, T3={row['ext_top3']:.3f}, Val={row['ext_val_acc']:.2f}, AngE={row['ext_ang_err']:4.1f}°) "
                f"| MASKED(T1={row['ext_masked_top1']:.3f}, Val={row['ext_masked_val_acc']:.2f}, AngE={row['ext_masked_ang_err']:4.1f}°) "
                f"| FLUENCY(PPL={row['ppl_median']:6.1f}, >100={row['collapse_ppl_gt100']:.2f}, rep3={row['rep_3gram_rate']:.2f}, leak={row['literal_leak_rate']:.2f})",
                flush=True,
            )

        # Save illustrative examples for prompt 0 on joy, anger, sadness, fear across g in [0.00, 0.30, 0.70, 1.00]
        final_summary["sample_generations"][cfg_name] = {}
        for gk in ["0.00", "0.30", "0.70", "1.00"]:
            recs = all_generations[f"{cfg_name}_g{gk}"]
            final_summary["sample_generations"][cfg_name][gk] = {
                r["target"]: r["continuation"]
                for r in recs
                if r["prompt"] == NARRATIVE_PROMPTS[0] and r["target"] in ("joy", "anger", "sadness", "fear", "calmness", "disgust")
            }

    out_path = os.path.join(out_dir, "exp13_primal_dual_gen_results.json")
    with open(out_path, "w") as f:
        json.dump(final_summary, f, indent=2)
    print(f"\nSaved Exp 13 results to {out_path} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
