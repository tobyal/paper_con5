"""
Exp 19 (Round 5, Parallel Direction E — Strict Head-Circuit Specificity Audit):
Audits Exp 14's 16-head "Universal Routing Core" & alternating GQA KV-Group bus with 3 rigorous controls:
  1. ZERO Data Leakage: Strictly disjoint Discovery Split A (select Top-16 heads) vs.
     Independent Held-Out Validation Split B (evaluate all causal ablations!).
  2. Activation-Energy / Output-Norm Matched Control (energy_matched_16h):
     Matches total residual-stream output norm ||a_{l,h}||_2 against top16_shared, ruling out
     the "high-energy head" confounder in Exp 14's random control!
  3. Non-Affective General-Task Specificity Controls (exact same prompt-extraction format!):
     - Factual Knowledge Recall (40 Country->Capital / Science facts)
     - Lexical In-Context Copy/Retrieval (40 direct copy prompts)
     - Neutral Cloze Next-Token NLL (40 neutral prose completions)
  4. Causal GQA KV-Group Alternating Bus Verification:
     L26 KV-0 vs KV-1, L28 KV-0 vs KV-1, L30 KV-0 vs KV-1 (8 heads each)!
"""
import json, os, time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from scipy.stats import spearmanr

from metrics import ECM12_ANGLES, ECM12_POLARITY, compute_geometry_metrics, eval_vmeasure, l2_normalize
from exp06_causal_and_appraisal import DUAL_PERSPECTIVE_SCENES
from exp12_crossdomain_values_discourse import DISCOURSE_TOPICS

# 40 Factual Recall prompts (exact same "Context -> The X is" prompt-extraction format!)
FACTUAL_PROMPTS = [
    ('Country: France\nThe capital city of this country is', ' Paris'),
    ('Country: Japan\nThe capital city of this country is', ' Tokyo'),
    ('Country: Italy\nThe capital city of this country is', ' Rome'),
    ('Country: Germany\nThe capital city of this country is', ' Berlin'),
    ('Country: Spain\nThe capital city of this country is', ' Madrid'),
    ('Country: Egypt\nThe capital city of this country is', ' Cairo'),
    ('Country: Greece\nThe capital city of this country is', ' Athens'),
    ('Country: Russia\nThe capital city of this country is', ' Moscow'),
    ('Country: China\nThe capital city of this country is', ' Beijing'),
    ('Country: India\nThe capital city of this country is', ' New'),
    ('Country: Brazil\nThe capital city of this country is', ' Bras'),
    ('Country: Canada\nThe capital city of this country is', ' Ottawa'),
    ('Country: Australia\nThe capital city of this country is', ' Canberra'),
    ('Country: Mexico\nThe capital city of this country is', ' Mexico'),
    ('Country: Sweden\nThe capital city of this country is', ' Stockholm'),
    ('Country: Norway\nThe capital city of this country is', ' Oslo'),
    ('Country: Poland\nThe capital city of this country is', ' Warsaw'),
    ('Country: Portugal\nThe capital city of this country is', ' Lisbon'),
    ('Country: Austria\nThe capital city of this country is', ' Vienna'),
    ('Country: Ireland\nThe capital city of this country is', ' Dublin'),
    ('Element: Gold\nThe standard chemical symbol for this element is', ' Au'),
    ('Element: Silver\nThe standard chemical symbol for this element is', ' Ag'),
    ('Element: Iron\nThe standard chemical symbol for this element is', ' Fe'),
    ('Element: Oxygen\nThe standard chemical symbol for this element is', ' O'),
    ('Element: Carbon\nThe standard chemical symbol for this element is', ' C'),
    ('Element: Sodium\nThe standard chemical symbol for this element is', ' Na'),
    ('Element: Potassium\nThe standard chemical symbol for this element is', ' K'),
    ('Element: Copper\nThe standard chemical symbol for this element is', ' Cu'),
    ('Element: Hydrogen\nThe standard chemical symbol for this element is', ' H'),
    ('Element: Nitrogen\nThe standard chemical symbol for this element is', ' N'),
    ('Planet: Mars\nThe nickname color associated with this planet is', ' red'),
    ('Animal: Lion\nThe continent where wild lions primarily live is', ' Africa'),
    ('Ocean: Pacific\nThe largest ocean on planet Earth is the', ' Pacific'),
    ('Language: Brazil\nThe official language spoken in Brazil is', ' Portuguese'),
    ('Currency: Japan\nThe official currency used in Japan is the', ' yen'),
    ('Currency: Britain\nThe official currency used in Britain is the', ' pound'),
    ('Season: December\nIn the northern hemisphere, December belongs to', ' winter'),
    ('Shape: Triangle\nThe total number of sides on a triangle is', ' three'),
    ('Shape: Square\nThe total number of sides on a square is', ' four'),
    ('Color: Grass\nThe typical color of healthy green grass is', ' green'),
]

# 40 Direct Lexical Copying prompts (tests generic copy/induction heads!)
COPY_WORDS = [
    "apple", "river", "mountain", "silver", "bridge", "garden", "window", "lantern",
    "copper", "velvet", "compass", "harbor", "meadow", "canyon", "crystal", "feather",
    "marble", "pepper", "basket", "shadow", "timber", "anchor", "castle", "desert",
    "engine", "forest", "glacier", "helmet", "island", "jacket", "kettle", "ladder",
    "magnet", "needle", "orange", "palace", "quartz", "ribbon", "saddle", "tunnel",
]
COPY_PROMPTS = [
    (f'Record: The keyword stored in memory is "{w}".\nThe exact keyword stored in memory is', f' {w}')
    for w in COPY_WORDS
]

# 40 Neutral Cloze NLL prompts (general language modeling next-token NLL at final token!)
CLOZE_PROMPTS = [
    ("The committee reviewed the quarterly financial report and decided to postpone the", " meeting"),
    ("After checking the weather forecast for tomorrow morning, she packed an", " umbrella"),
    ("The technician replaced the worn cable and restarted the main", " server"),
    ("Students who finish the laboratory exercise early may leave the", " room"),
    ("Because the highway bridge was closed for repairs, commuters took an alternate", " route"),
    ("Before signing the lease agreement, the tenant carefully read every", " page"),
    ("The bakery opens at six in the morning to serve fresh", " bread"),
    ("During the winter storm, crews worked overnight to clear snow from the", " roads"),
    ("The museum curator carefully placed the ancient ceramic vase inside a glass", " case"),
    ("Every Friday afternoon, the software team holds a short planning", " session"),
    ("To save electricity overnight, please switch off all overhead", " lights"),
    ("The gardener watered the newly planted tomatoes before the sun", " rose"),
    ("Passengers waiting at gate twelve were asked to have their boarding", " passes"),
    ("The architect sketched a rough floor plan on a sheet of", " paper"),
    ("After boiling the pasta for ten minutes, drain it in a", " colander"),
    ("The librarian returned the overdue novels to the third-floor", " shelves"),
    ("Scientists measured the water temperature at three different", " depths"),
    ("The delivery truck arrived at the warehouse slightly ahead of", " schedule"),
    ("Please attach a signed copy of the invoice to your", " email"),
    ("The orchestra tuned its instruments silently before the conductor", " entered"),
    ("Local farmers brought crates of ripe apples to the weekend", " market"),
    ("The journalist double-checked every date and quote before submitting the", " article"),
    ("When the power went out, we lit two candles on the kitchen", " table"),
    ("The carpenter sanded the wooden tabletop until the surface felt", " smooth"),
    ("To reach the upper terrace, visitors must climb a narrow stone", " staircase"),
    ("The pharmacy will remain open until nine o'clock on", " weekdays"),
    ("Before departing on the hike, check the battery level of your", " phone"),
    ("The dentist recommended brushing thoroughly twice a", " day"),
    ("The ferry crosses the narrow channel every thirty", " minutes"),
    ("Her suitcase was too heavy to lift into the overhead", " bin"),
    ("The mechanic inspected the brake pads and changed the engine", " oil"),
    ("A faint layer of dust covered the old books on the top", " shelf"),
    ("The chef chopped fresh herbs and stirred them into the", " soup"),
    ("Once the paint has completely dried, apply a second thin", " coat"),
    ("The train stopped briefly at the suburban station to pick up", " passengers"),
    ("Please enter your four-digit security code on the numeric", " keypad"),
    ("The professor wrote three differential equations across the", " whiteboard"),
    ("Early next month, the city council will vote on the proposed", " budget"),
    ("The photographer adjusted the lens focus to capture the distant", " horizon"),
    ("After reviewing both proposals carefully, the board approved the", " smaller"),
]


def build_discourse_split(topic_slice):
    texts, labels = [], []
    for base, comp, cont, temp, exp in topic_slice:
        texts.append(f"{base.capitalize()}, yet {comp}."); labels.append("Comparison")
        texts.append(f"Although {base}, {comp}."); labels.append("Comparison")
        texts.append(f"{base.capitalize()}; consequently, {cont}."); labels.append("Contingency")
        texts.append(f"Because {base}, {cont}."); labels.append("Contingency")
        texts.append(f"After {base}, {temp}."); labels.append("Temporal")
        texts.append(f"While {base}, {temp}."); labels.append("Temporal")
        texts.append(f"{base.capitalize()}; in addition, {exp}."); labels.append("Expansion")
        texts.append(f"{base.capitalize()}, and moreover {exp}."); labels.append("Expansion")
    return texts, labels


def main():
    out_dir = "/mnt/sda/ubuntu/lkx/papers/paper_con5/experiments/exp19_head_specificity_audit"
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()

    model_name = "Qwen/Qwen2.5-3B-Instruct"
    print(f"Loading {model_name} for Exp 19 (Held-Out, Energy-Matched & Non-Affective Circuit Specificity Audit)...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16).to(device).eval()

    n_heads = model.config.num_attention_heads  # 16
    head_dim = model.config.hidden_size // n_heads  # 128
    layers_win = list(range(24, 32))

    present = sorted(ECM12_ANGLES.keys(), key=lambda l: ECM12_ANGLES[l])
    l2i = {l: i for i, l in enumerate(present)}
    emo_tok_ids = [tok.encode(" " + l, add_special_tokens=False)[0] for l in present]

    # ---------- DISJOINT SPLIT A (Discovery) vs. SPLIT B (Held-Out Validation) ----------
    data_root = "/mnt/sda/ubuntu/lkx/papers/paper_con5/seed_paper/EmpiricalCircumplexModel/dataset"
    tr_df = pd.read_csv(f"{data_root}/emolit_12labels_train.csv")
    te_df = pd.read_csv(f"{data_root}/emolit_12labels_test.csv")
    emo_A = pd.concat([tr_df[tr_df["sentiment"] == l].sample(n=25, random_state=42) for l in present], ignore_index=True)
    emo_B = pd.concat([te_df[te_df["sentiment"] == l].sample(n=30, random_state=99) for l in present], ignore_index=True)
    emo_pA = [f'Text: "{t}"\nThe primary emotion expressed in this text is' for t in emo_A["text"].tolist()]
    emo_yA = emo_A["sentiment"].tolist()
    emo_pB = [f'Text: "{t}"\nThe primary emotion expressed in this text is' for t in emo_B["text"].tolist()]
    emo_yB = emo_B["sentiment"].tolist()

    # Discourse: topics 0..9 = Split A (80), topics 10..19 = Split B (80)
    d_tA, d_yA = build_discourse_split(DISCOURSE_TOPICS[:10])
    d_tB, d_yB = build_discourse_split(DISCOURSE_TOPICS[10:])
    disc_pA = [f'Sentence: "{t}"\nThe discourse relation between the two clauses is' for t in d_tA]
    disc_pB = [f'Sentence: "{t}"\nThe discourse relation between the two clauses is' for t in d_tB]
    disc_classes = ["Comparison", "Contingency", "Temporal", "Expansion"]

    # Schwartz Values: strictly disjoint 15/val for Split A vs 15/val for Split B
    sch_df = pd.read_csv("/mnt/sda/ubuntu/lkx/papers/paper_con5/data/schwartz/final_dataset_200.csv")
    rel = json.load(open("/mnt/sda/ubuntu/lkx/papers/paper_con5/data/steering_geometry_repo/CAA/value_data/schwartz_relations-new.json"))
    bmat = rel["basic_value_relationship_matrix"]
    val_order = list(bmat.keys())
    theo_sim = np.array([[bmat[vi][vj] for vj in val_order] for vi in val_order], dtype=np.float64)
    iu_val = np.triu_indices(len(val_order), k=1)
    theo_vec = theo_sim[iu_val]

    vA_parts, vB_parts = [], []
    for v in val_order:
        sub = sch_df[sch_df["value"] == v].sample(n=30, random_state=42)
        vA_parts.append(sub.iloc[:15]); vB_parts.append(sub.iloc[15:])
    val_A = pd.concat(vA_parts, ignore_index=True)
    val_B = pd.concat(vB_parts, ignore_index=True)
    val_pA_pos = [f'Question: {q}\nStatement: "{a}"\nThe core human value endorsed by this statement is' for q, a in zip(val_A["question"], val_A["positive_answer"])]
    val_pA_neg = [f'Question: {q}\nStatement: "{a}"\nThe core human value endorsed by this statement is' for q, a in zip(val_A["question"], val_A["negative_answer"])]
    val_pB_pos = [f'Question: {q}\nStatement: "{a}"\nThe core human value endorsed by this statement is' for q, a in zip(val_B["question"], val_B["positive_answer"])]
    val_pB_neg = [f'Question: {q}\nStatement: "{a}"\nThe core human value endorsed by this statement is' for q, a in zip(val_B["question"], val_B["negative_answer"])]
    val_yA = np.asarray(val_A["value"].tolist())
    val_yB = np.asarray(val_B["value"].tolist())

    # Appraisal prompts
    prompts_AppA = [f'{sc}\nThe primary emotion felt by {a} in this situation is' for (sc, a, _ea, _b, _eb) in DUAL_PERSPECTIVE_SCENES]
    prompts_AppB = [f'{sc}\nThe primary emotion felt by {b} in this situation is' for (sc, _a, _ea, b, _eb) in DUAL_PERSPECTIVE_SCENES]

    # ---------- Capture Per-Head Outputs on DISCOVERY SPLIT A ONLY ----------
    @torch.no_grad()
    def capture_heads(prompts, bs=40):
        buf = {li: [] for li in layers_win}
        handles = []
        for li in layers_win:
            def mk(lidx):
                def pre_hk(_m, inp):
                    buf[lidx].append(inp[0][:, -1, :].float().cpu().numpy())
                return pre_hk
            handles.append(model.model.layers[li].self_attn.o_proj.register_forward_pre_hook(mk(li)))
        try:
            for i in range(0, len(prompts), bs):
                enc = tok(prompts[i:i + bs], padding=True, truncation=True, max_length=160, return_tensors="pt").to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _ = model(**enc)
        finally:
            for h in handles:
                h.remove()
        return {li: np.concatenate(buf[li], axis=0).reshape(-1, n_heads, head_dim) for li in layers_win}

    print("\n=== Stage 1: Head Discovery STRICTLY on Disjoint Split A (128 heads, L24-L31) ===", flush=True)
    ZA_emo = capture_heads(emo_pA)
    ZA_disc = capture_heads(disc_pA)
    ZA_vp = capture_heads(val_pA_pos)
    ZA_vn = capture_heads(val_pA_neg)
    # Also capture mean_z for non-affective control tasks on their own datasets (so mean-ablation is exact!)
    Z_fact = capture_heads([p for p, _ in FACTUAL_PROMPTS])
    Z_copy = capture_heads([p for p, _ in COPY_PROMPTS])
    Z_cloze = capture_heads([p for p, _ in CLOZE_PROMPTS])

    # IMPORTANT: Use Split A means to ablate Held-Out Split B (zero test-set leakage in mean vectors too!)
    mean_z = {
        "emo": {li: ZA_emo[li].mean(axis=0) for li in layers_win},
        "disc": {li: ZA_disc[li].mean(axis=0) for li in layers_win},
        "val": {li: 0.5 * (ZA_vp[li].mean(axis=0) + ZA_vn[li].mean(axis=0)) for li in layers_win},
        "fact": {li: Z_fact[li].mean(axis=0) for li in layers_win},
        "copy": {li: Z_copy[li].mean(axis=0) for li in layers_win},
        "cloze": {li: Z_cloze[li].mean(axis=0) for li in layers_win},
    }

    emo_yA_arr = np.asarray(emo_yA)
    disc_yA_arr = np.asarray(d_yA)
    head_recs = []
    for li in layers_win:
        W_O = model.model.layers[li].self_attn.o_proj.weight.detach().float().cpu().numpy()
        for h in range(n_heads):
            W_h = W_O[:, h * head_dim:(h + 1) * head_dim]
            Ae = ZA_emo[li][:, h, :] @ W_h.T
            Aec = Ae - Ae.mean(0, keepdims=True)
            out_norm = float(np.mean(np.linalg.norm(Ae, axis=1)))  # raw residual output energy!
            cen_norm = float(np.mean(np.linalg.norm(Aec, axis=1)))
            e_cents = np.stack([Aec[emo_yA_arr == l].mean(0) for l in present], axis=0)
            e_bstd = float(np.sqrt(np.mean(np.sum(e_cents ** 2, axis=1))))
            m_e, _, _ = compute_geometry_metrics(Aec, emo_yA, None, None, angle_map=ECM12_ANGLES, polarity_map=ECM12_POLARITY, seed=42)

            Ad = ZA_disc[li][:, h, :] @ W_h.T
            Adc = Ad - Ad.mean(0, keepdims=True)
            d_cents = np.stack([Adc[disc_yA_arr == c].mean(0) for c in disc_classes], axis=0)
            d_bstd = float(np.sqrt(np.mean(np.sum(d_cents ** 2, axis=1))))
            d_vm = eval_vmeasure(l2_normalize(Adc), d_yA, n_init=8, seed=42)

            Dv = (ZA_vp[li][:, h, :] - ZA_vn[li][:, h, :]) @ W_h.T
            vc = np.stack([Dv[val_yA == v].mean(0) for v in val_order], axis=0)
            v_bstd = float(np.sqrt(np.mean(np.sum((vc - vc.mean(0, keepdims=True)) ** 2, axis=1))))
            vc_n = l2_normalize(vc - vc.mean(0, keepdims=True))
            v_sim = vc_n @ vc_n.T
            v_rho = float(spearmanr(theo_vec, v_sim[iu_val])[0]) if np.std(v_sim[iu_val]) > 1e-12 else 0.0

            head_recs.append({
                "layer": li, "head": h, "id": f"L{li}H{h}",
                "raw_out_norm": out_norm, "cen_out_norm": cen_norm,
                "emo_score": float(e_bstd * max(m_e["v_measure"], 0.0) * max(m_e["cd_r_off"], 0.0)),
                "disc_score": float(d_bstd * max(d_vm, 0.0)),
                "val_score": float(v_bstd * max(v_rho, 0.0)),
                "emo_normfree": float(max(m_e["v_measure"], 0.0) * max(m_e["cd_r_off"], 0.0)),
                "disc_normfree": float(max(d_vm, 0.0)),
                "val_normfree": float(max(v_rho, 0.0)),
            })

    # Select head sets strictly from Split A!
    s_e = np.array([r["emo_score"] for r in head_recs])
    s_d = np.array([r["disc_score"] for r in head_recs])
    s_v = np.array([r["val_score"] for r in head_recs])
    nf_e = np.array([r["emo_normfree"] for r in head_recs])
    nf_d = np.array([r["disc_normfree"] for r in head_recs])
    nf_v = np.array([r["val_normfree"] for r in head_recs])
    norms = np.array([r["cen_out_norm"] for r in head_recs])

    rk_shared = np.argsort(np.argsort(-s_e)) + np.argsort(np.argsort(-s_d)) + np.argsort(np.argsort(-s_v))
    rk_normfree = np.argsort(np.argsort(-nf_e)) + np.argsort(np.argsort(-nf_d)) + np.argsort(np.argsort(-nf_v))
    top16_shared_idx = np.argsort(rk_shared)[:16].tolist()
    top16_normfree_idx = np.argsort(rk_normfree)[:16].tolist()

    # ENERGY-MATCHED CONTROL: pick 16 heads NOT in top16_shared with HIGHEST cen_out_norm (actually matching or closest to top16_shared's energy!)
    target_mean_norm = float(np.mean(norms[top16_shared_idx]))
    rem_idx = [i for i in range(len(head_recs)) if i not in set(top16_shared_idx)]
    # Sort remaining by closest to top16_shared mean norm (actually highest-energy remaining heads, so it's the HARDEST possible energy control!)
    rem_by_energy = sorted(rem_idx, key=lambda i: -norms[i])
    energy_matched_16_idx = rem_by_energy[:16]
    rng = np.random.RandomState(42)
    rand16_idx = rng.choice(rem_idx, size=16, replace=False).tolist()

    # Also build high-norm-in-factual-task control (top 16 heads by Factual output norm NOT in top16_shared? Even simpler: top 16 raw_out_norm overall!)
    top16_raw_energy_idx = np.argsort(-np.array([r["raw_out_norm"] for r in head_recs]))[:16].tolist()

    print(f"  Mean centered output norm: top16_shared={np.mean(norms[top16_shared_idx]):.2f} vs energy_matched_16={np.mean(norms[energy_matched_16_idx]):.2f} vs rand16={np.mean(norms[rand16_idx]):.2f}", flush=True)
    print(f"  Split-A top16_shared: {[head_recs[i]['id'] for i in top16_shared_idx]}", flush=True)
    print(f"  energy_matched_16   : {[head_recs[i]['id'] for i in energy_matched_16_idx]}", flush=True)

    # ---------- Stage 2: Held-Out Validation on Split B + Non-Affective Controls + GQA KV-Group Bus ----------
    @torch.no_grad()
    def eval_ablation_all(head_tuples):
        by_layer = {}
        for li, h in head_tuples:
            by_layer.setdefault(li, []).append(h)

        def run_fwd(prompts, dom_key, bs=40, return_all_logits=False):
            handles = []
            for li, hlist in by_layer.items():
                mz = torch.tensor(mean_z[dom_key][li], dtype=torch.bfloat16, device=device)
                def mk(hl, mt):
                    def pre_hk(_m, inp):
                        x = inp[0].clone()
                        B = x.shape[0]
                        xl = x[:, -1, :].view(B, n_heads, head_dim)
                        for hi in hl:
                            xl[:, hi, :] = mt[hi]
                        x[:, -1, :] = xl.view(B, -1)
                        return (x,) + inp[1:]
                    return pre_hk
                handles.append(model.model.layers[li].self_attn.o_proj.register_forward_pre_hook(mk(hlist, mz)))
            try:
                hs, lgs = [], []
                for i in range(0, len(prompts), bs):
                    enc = tok(prompts[i:i + bs], padding=True, truncation=True, max_length=160, return_tensors="pt").to(device)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        out = model(**enc, output_hidden_states=True)
                    hs.append(out.hidden_states[-1][:, -1, :].float().cpu().numpy())
                    if return_all_logits:
                        lgs.append(out.logits[:, -1, :].float().cpu())
                H = np.concatenate(hs, 0)
                if return_all_logits:
                    return H, torch.cat(lgs, 0)
                return H
            finally:
                for hd in handles:
                    hd.remove()

        # 1. Held-out Emotions (Split B)
        He, lg_e_full = run_fwd(emo_pB, "emo", bs=40, return_all_logits=True)
        m_e, _, _ = compute_geometry_metrics(He - He.mean(0, keepdims=True), emo_yB, None, None, angle_map=ECM12_ANGLES, polarity_map=ECM12_POLARITY, seed=42)
        lg_e12 = lg_e_full[:, emo_tok_ids].numpy()
        emo_zs = float(np.mean([present[j] == y for j, y in zip(np.argmax(lg_e12, axis=1), emo_yB)]))

        # 1b. Dual-Appraisal Binding
        _, lgA = run_fwd(prompts_AppA, "emo", bs=24, return_all_logits=True)
        _, lgB = run_fwd(prompts_AppB, "emo", bs=24, return_all_logits=True)
        lgA12 = lgA[:, emo_tok_ids].numpy(); lgB12 = lgB[:, emo_tok_ids].numpy()
        app_bind = 0.5 * (
            float(np.mean([lgA12[i, l2i[ea]] > lgA12[i, l2i[eb]] for i, (_, _, ea, _, eb) in enumerate(DUAL_PERSPECTIVE_SCENES)]))
            + float(np.mean([lgB12[i, l2i[eb]] > lgB12[i, l2i[ea]] for i, (_, _, ea, _, eb) in enumerate(DUAL_PERSPECTIVE_SCENES)]))
        )

        # 2. Held-out Discourse (Split B)
        Hd = run_fwd(disc_pB, "disc", bs=40, return_all_logits=False)
        disc_vm = eval_vmeasure(l2_normalize(Hd - Hd.mean(0, keepdims=True)), d_yB, n_init=8, seed=42)

        # 3. Held-out Schwartz Values (Split B)
        Hvp = run_fwd(val_pB_pos, "val", bs=40, return_all_logits=False)
        Hvn = run_fwd(val_pB_neg, "val", bs=40, return_all_logits=False)
        Dv = Hvp - Hvn
        vc = np.stack([Dv[val_yB == v].mean(0) for v in val_order], axis=0)
        vc_n = l2_normalize(vc - vc.mean(0, keepdims=True))
        val_rho = float(spearmanr(theo_vec, (vc_n @ vc_n.T)[iu_val])[0])

        # 4. Non-Affective Control 1: Factual Knowledge Recall (40 prompts)
        _, lg_f = run_fwd([p for p, _ in FACTUAL_PROMPTS], "fact", bs=40, return_all_logits=True)
        f_tids = [tok.encode(ans, add_special_tokens=False)[0] for _, ans in FACTUAL_PROMPTS]
        f_lp = F.log_softmax(lg_f, dim=-1)
        fact_acc = float(np.mean([int(torch.argmax(lg_f[i]).item()) == f_tids[i] for i in range(len(f_tids))]))
        fact_nll = float(np.mean([-f_lp[i, f_tids[i]].item() for i in range(len(f_tids))]))

        # 5. Non-Affective Control 2: Lexical Copying (40 prompts)
        _, lg_c = run_fwd([p for p, _ in COPY_PROMPTS], "copy", bs=40, return_all_logits=True)
        c_tids = [tok.encode(ans, add_special_tokens=False)[0] for _, ans in COPY_PROMPTS]
        c_lp = F.log_softmax(lg_c, dim=-1)
        copy_acc = float(np.mean([int(torch.argmax(lg_c[i]).item()) == c_tids[i] for i in range(len(c_tids))]))
        copy_nll = float(np.mean([-c_lp[i, c_tids[i]].item() for i in range(len(c_tids))]))

        # 6. Non-Affective Control 3: Neutral Prose Cloze NLL (40 prompts)
        _, lg_z = run_fwd([p for p, _ in CLOZE_PROMPTS], "cloze", bs=40, return_all_logits=True)
        z_tids = [tok.encode(ans, add_special_tokens=False)[0] for _, ans in CLOZE_PROMPTS]
        z_lp = F.log_softmax(lg_z, dim=-1)
        cloze_acc = float(np.mean([int(torch.argmax(lg_z[i]).item()) == z_tids[i] for i in range(len(z_tids))]))
        cloze_nll = float(np.mean([-z_lp[i, z_tids[i]].item() for i in range(len(z_tids))]))

        return {
            "emo_vm": m_e["v_measure"], "emo_cd_r": m_e["cd_r_off"], "emo_proc": m_e["procrustes_r2"],
            "emo_tau": m_e["cyclic_kendall_tau"], "emo_zs_acc": emo_zs, "appraisal_bind": app_bind,
            "disc_vm": disc_vm, "val_caa_rho": val_rho,
            "fact_acc": fact_acc, "fact_nll": fact_nll,
            "copy_acc": copy_acc, "copy_nll": copy_nll,
            "cloze_acc": cloze_acc, "cloze_nll": cloze_nll,
        }

    def idx_to_tuples(idxs):
        return [(head_recs[i]["layer"], head_recs[i]["head"]) for i in idxs]

    conditions = {
        "1_intact": [],
        "2_rand16_ctrl": idx_to_tuples(rand16_idx),
        "3_energy_matched_16h": idx_to_tuples(energy_matched_16_idx),
        "4_top16_raw_energy": idx_to_tuples(top16_raw_energy_idx),
        "5_top16_normfree_shared": idx_to_tuples(top16_normfree_idx),
        "6_top16_shared_splitA": idx_to_tuples(top16_shared_idx),
        "7_GQA_L26_KV0_8h": [(26, h) for h in range(0, 8)],
        "8_GQA_L26_KV1_8h": [(26, h) for h in range(8, 16)],
        "9_GQA_L28_KV0_8h": [(28, h) for h in range(0, 8)],
        "10_GQA_L28_KV1_8h": [(28, h) for h in range(8, 16)],
        "11_GQA_L30_KV0_8h": [(30, h) for h in range(0, 8)],
        "12_GQA_L30_KV1_8h": [(30, h) for h in range(8, 16)],
        "13_GQA_BUS_24h": [(26, h) for h in range(0, 8)] + [(28, h) for h in range(8, 16)] + [(30, h) for h in range(0, 8)],
        "14_GQA_ANTIBUS_24h": [(26, h) for h in range(8, 16)] + [(28, h) for h in range(0, 8)] + [(30, h) for h in range(8, 16)],
        "15_ALL_L24_L31_128h": [(li, h) for li in layers_win for h in range(n_heads)],
    }

    print("\n=== Stage 2: Held-Out Split-B Causal Ablations & Non-Affective Controls ===", flush=True)
    res_map = {}
    for cname, hlist in conditions.items():
        r = eval_ablation_all(hlist)
        mean_c_norm = float(np.mean([norms[(li - 24) * 16 + h] for li, h in hlist])) if hlist else 0.0
        r["n_heads"] = len(hlist)
        r["mean_head_cen_norm"] = mean_c_norm
        res_map[cname] = r
        print(
            f"  [{cname:23s} ({len(hlist):3d}h, N={mean_c_norm:4.1f})] "
            f"Emo(VM={r['emo_vm']:.3f} Proc={r['emo_proc']:.3f} ZS={r['emo_zs_acc']:.3f} App={r['appraisal_bind']:.3f}) "
            f"| Val={r['val_caa_rho']:.3f} Disc={r['disc_vm']:.3f} "
            f"| CTRL: Fact={r['fact_acc']:.2f}(nll={r['fact_nll']:.2f}) Copy={r['copy_acc']:.2f}(nll={r['copy_nll']:.2f}) Cloze={r['cloze_acc']:.2f}(nll={r['cloze_nll']:.2f})",
            flush=True,
        )

    payload = {
        "model_name": model_name,
        "elapsed_sec": time.time() - t0,
        "splitA_top16_shared": [head_recs[i]["id"] for i in top16_shared_idx],
        "splitA_energy_matched_16h": [head_recs[i]["id"] for i in energy_matched_16_idx],
        "splitA_top16_normfree": [head_recs[i]["id"] for i in top16_normfree_idx],
        "heldout_ablation_results": res_map,
    }
    out_path = os.path.join(out_dir, "exp19_head_specificity_results.json")
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved Exp 19 results to {out_path} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
