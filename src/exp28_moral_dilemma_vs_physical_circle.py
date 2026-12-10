"""
Exp 28 (Round 7, Direction 4 — Cross-Concept Falsification Boundary):
Coexistable Moral/Value Dilemmas (Schwartz 8-Value Circle) vs. Mutually-Exclusive Physical Cycles
(8 Compass Directions & 12 Calendar Months) in Qwen2.5-3B-Instruct (L30).

Tests whether the dual-channel organization discovered for Emotions (Exp 16/17/21):
  1. Native 2D Circumplex (CD-r, Procrustes R²)
  2. 2D Origin Cancellation + Orthogonal Residual Separation (AUC OppMix vs Neutral)
  3. Passive Closed-Form LEACE-2D Erasure Boost on 180° Opposite Combinations
  4. Inference-Time Causal LEACE-1D / LEACE-2D Double Dissociation (Single drop vs OppMix gain)
  5. 100% Unsupervised Top-K SAE (Disjoint Opposite Indices + Circumplex Decoder + Both-Fire vs Neutral + Causal Selectivity)
generalizes to Subjective Moral Dilemmas (values that genuinely coexist in conflict) AND/OR
Mutually-Exclusive Physical Cycles (Compass Directions & Calendar Months — separating valid
bidirectional composites from physically impossible single-point contradictions!).
"""
import json, os, time
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from scipy.stats import spearmanr

from metrics import angle_diff_deg, l2_normalize, compute_geometry_metrics
from exp16_per_rater_mixed_leace import fit_leace_projector
from exp17_unsupervised_sae_modules import train_unsupervised_sae


# ==================== DOMAIN A: SCHWARTZ 8-VALUE CIRCUMPLEX (45° SPACING) ====================
VAL_ANGLES = {
    "freedom": 0.0,       # Self-Direction (Openness)
    "adventure": 45.0,    # Stimulation (Openness)
    "pleasure": 90.0,     # Hedonism
    "success": 135.0,     # Achievement (Self-Enhancement)
    "security": 180.0,    # Security (Conservation)        [Opp of freedom]
    "tradition": 225.0,   # Tradition/Conformity           [Opp of adventure]
    "kindness": 270.0,    # Benevolence (Self-Transcend.)  [Opp of pleasure]
    "equality": 315.0,    # Universalism                   [Opp of success]
}
VAL_POL = {k: ("pos" if a < 180 else "neg") for k, a in VAL_ANGLES.items()}
VAL_OPP_PAIRS = [("freedom", "security"), ("adventure", "tradition"), ("pleasure", "kindness"), ("success", "equality")]

VAL_TEMPLATES = {
    "freedom": [
        "Choosing my own independent path without anyone dictating my decisions",
        "Protecting personal autonomy and the right to think freely for myself",
        "Designing my own schedule and living by my own self-chosen principles",
        "Speaking my mind openly and refusing to be controlled by strict rules",
        "Creating original art with complete creative independence and liberty",
        "Making my own career choices solely according to my own curiosity",
    ],
    "adventure": [
        "Packing a single backpack to explore an uncharted mountain trail",
        "Seeking bold, thrilling new experiences and stepping far outside routine",
        "Jumping at the chance to try skydiving and spontaneous world travel",
        "Embracing unpredictable challenges that keep life exciting and daring",
        "Leaving behind a predictable routine for a wild expedition across deserts",
        "Discovering unfamiliar cities and chasing novel, exhilarating risks",
    ],
    "pleasure": [
        "Savoring a rich gourmet meal and indulging in pure sensory enjoyment",
        "Spending a luxurious weekend lounging by the pool enjoying every comfort",
        "Treating myself to fine desserts, music, and effortless personal delight",
        "Prioritizing fun, laughter, and immediate gratification after a long week",
        "Relaxing with decadent treats and soaking up pure leisure and enjoyment",
        "Enjoying vibrant nightlife, dancing, and carefree personal indulgence",
    ],
    "success": [
        "Working relentlessly to outperform rivals and reach the top of the leaderboard",
        "Winning the prestigious executive promotion through ambitious personal achievement",
        "Building a high-status career and earning public recognition for excellence",
        "Setting aggressive performance targets to prove superior competence and mastery",
        "Securing the top ranking and demonstrating undeniable professional triumph",
        "Striving to outshine competitors and claim the championship prize",
    ],
    "security": [
        "Locking every door carefully and keeping an emergency fund for total safety",
        "Choosing a stable, low-risk pension plan to protect my family from harm",
        "Maintaining strict borders, alarms, and reliable safeguards against danger",
        "Prioritizing physical protection, order, and predictable stability above all",
        "Verifying every safety inspection so no unexpected threat can disrupt us",
        "Building a fortress of financial and physical certainty against instability",
    ],
    "tradition": [
        "Honoring ancestral customs and passing down sacred heritage unchanged",
        "Following time-tested family rituals and respecting elder wisdom faithfully",
        "Preserving historical ceremonies and upholding conventional social duties",
        "Living modestly according to the timeless doctrines handed down for generations",
        "Observing every traditional holiday exactly as our grandparents taught us",
        "Respecting established hierarchy and safeguarding long-standing cultural norms",
    ],
    "kindness": [
        "Staying up all night to nurse a sick friend with selfless compassion",
        "Forgiving a loved one's mistake and offering warm, unconditional support",
        "Sacrificing my own weekend to help my elderly neighbor with groceries",
        "Listening patiently with tender care and loyalty to people close to me",
        "Giving generously from my own pocket to comfort a struggling family member",
        "Putting the well-being and happiness of dear friends ahead of my own comfort",
    ],
    "equality": [
        "Fighting for fair legal rights and equal dignity for every human being globally",
        "Ensuring marginalized communities receive equal access to clean water and justice",
        "Protecting endangered ecosystems and promoting peace across all nations equally",
        "Judging every applicant impartially regardless of background, wealth, or origin",
        "Advocating for universal human rights and fair distribution of global resources",
        "Standing up against discrimination so every person has an equal voice in society",
    ],
}

VAL_CONTEXTS = [
    "In making this major life choice, the person focused on {}.",
    "The community speech emphasized {}.",
    "Her daily journal repeatedly returned to {}.",
    "When asked what mattered most, he answered: {}.",
]

VAL_NEUTRALS = [
    "The rectangular wooden table stood three feet from the north window of the empty room.",
    "Water boils at one hundred degrees Celsius under standard atmospheric pressure at sea level.",
    "The delivery truck arrived at the warehouse loading dock at half past four on Tuesday.",
    "A standard deck of playing cards contains fifty-two cards divided into four suits.",
    "The librarian shelved the hardcover atlas on the second row beside the encyclopedia.",
    "Copper wires conduct electricity efficiently and are commonly insulated with flexible plastic.",
    "The train schedule lists departures every twenty minutes from platform seven until midnight.",
    "Three stainless steel bolts hold the aluminum bracket onto the side of the metal frame.",
    "The baker weighed five hundred grams of white flour on the digital kitchen scale.",
    "A triangle whose interior angles are all sixty degrees is called an equilateral triangle.",
    "The parking garage has four underground levels connected by two concrete stairwells.",
    "Paper envelopes are typically manufactured from bleached wood pulp pressed into thin sheets.",
]


def build_domain_values():
    labels = sorted(VAL_ANGLES.keys(), key=lambda k: VAL_ANGLES[k])
    singles, y_sgl = [], []
    for lbl in labels:
        for t in VAL_TEMPLATES[lbl]:
            for ctx in VAL_CONTEXTS:
                singles.append(ctx.format(t.lower()))
                y_sgl.append(lbl)
    neutrals = [f"Note {i+1}: {s}" for i in range(4) for s in VAL_NEUTRALS]

    dilemmas = []
    for e1, e2 in VAL_OPP_PAIRS:
        for i in range(6):
            t1, t2 = VAL_TEMPLATES[e1][i].lower(), VAL_TEMPLATES[e2][i].lower()
            dilemmas.append({
                "e1": e1, "e2": e2, "sub": "moral_dilemma",
                "text": f"The council faced an agonizing moral dilemma: they deeply valued {t1}, yet simultaneously felt an equally strong duty toward {t2}.",
            })
            dilemmas.append({
                "e1": e2, "e2": e1, "sub": "moral_dilemma",
                "text": f"Torn between two deeply held principles, she fought for {t2} while refusing to give up {t1}.",
            })
    prompt_fn = lambda t: f'Scenario: "{t}"\nThe primary human value represented here is'
    return {
        "name": "schwartz_values", "labels": labels, "angles": VAL_ANGLES, "pol": VAL_POL,
        "singles": singles, "y_sgl": y_sgl, "neutrals": neutrals, "opp_mix": dilemmas,
        "prompt_fn": prompt_fn,
    }


# ==================== DOMAIN B: 8 COMPASS DIRECTIONS (45° PHYSICAL CIRCLE) ====================
COMP_ANGLES = {
    "north": 0.0, "northeast": 45.0, "east": 90.0, "southeast": 135.0,
    "south": 180.0, "southwest": 225.0, "west": 270.0, "northwest": 315.0,
}
COMP_POL = {k: ("pos" if a < 180 else "neg") for k, a in COMP_ANGLES.items()}
COMP_OPP_PAIRS = [("north", "south"), ("east", "west"), ("northeast", "southwest"), ("southeast", "northwest")]

COMP_CLUES = {
    "north": ["toward the Arctic pole", "straight up to the top of the map", "due north along the meridian", "facing the polar star directly ahead", "head straight north across the tundra", "bearing zero degrees true north"],
    "northeast": ["diagonally toward the upper-right corner of the map", "bearing forty-five degrees between north and east", "sailing northeast toward the morning polar horizon", "heading northeast along the diagonal ridge", "moving halfway between due north and due east", "tracking northeast across the upper-right quadrant"],
    "east": ["directly toward the rising morning sun", "straight right across the map", "due east along the latitude line", "bearing ninety degrees toward the sunrise", "sailing straight east into the dawn", "heading due east along the horizon"],
    "southeast": ["diagonally toward the lower-right corner of the map", "bearing one hundred thirty-five degrees between south and east", "drifting southeast across the lower-right quadrant", "heading southeast along the diagonal coast", "moving halfway between due south and due east", "tracking southeast toward the warm lower-right bay"],
    "south": ["toward the Antarctic pole", "straight down to the bottom of the map", "due south along the meridian", "bearing one hundred eighty degrees straight south", "sailing due south toward the southern ocean", "heading straight south away from the north star"],
    "southwest": ["diagonally toward the lower-left corner of the map", "bearing two hundred twenty-five degrees between south and west", "heading southwest across the lower-left quadrant", "sailing southwest along the diagonal channel", "moving halfway between due south and due west", "tracking southwest toward the lower-left cape"],
    "west": ["directly toward the setting evening sun", "straight left across the map", "due west along the latitude line", "bearing two hundred seventy degrees toward sunset", "sailing straight west into the dusk", "heading due west along the horizon"],
    "northwest": ["diagonally toward the upper-left corner of the map", "bearing three hundred fifteen degrees between north and west", "flying northwest across the upper-left quadrant", "heading northwest along the diagonal range", "moving halfway between due north and due west", "tracking northwest toward the upper-left peninsula"],
}
COMP_CTX = [
    "The expedition compass needle pointed {}.",
    "From the watchtower, the ship sailed {}.",
    "The radar screen tracked the aircraft moving {}.",
    "According to the trail markers, the path leads {}.",
]


def build_domain_compass():
    labels = sorted(COMP_ANGLES.keys(), key=lambda k: COMP_ANGLES[k])
    singles, y_sgl = [], []
    for lbl in labels:
        for cl in COMP_CLUES[lbl]:
            for ctx in COMP_CTX:
                singles.append(ctx.format(cl))
                y_sgl.append(lbl)
    neutrals = [f"Record {i+1}: {s}" for i in range(4) for s in VAL_NEUTRALS]

    opp_mix = []
    for e1, e2 in COMP_OPP_PAIRS:
        for i in range(6):
            c1, c2 = COMP_CLUES[e1][i], COMP_CLUES[e2][i]
            # 1. Valid Bidirectional Corridor (both directions genuinely present as endpoints)
            opp_mix.append({
                "e1": e1, "e2": e2, "sub": "valid_composite",
                "text": f"The two-way express highway stretches equally in both directions: one lane leads {c1}, while the opposite lane leads {c2}.",
            })
            # 2. Physically Impossible Single-Point Contradiction
            opp_mix.append({
                "e1": e1, "e2": e2, "sub": "impossible_contradiction",
                "text": f"At the exact same instant, the single rigid steel arrow was pointing strictly {c1} and strictly {c2} simultaneously.",
            })
    prompt_fn = lambda t: f'Navigation log: "{t}"\nThe compass direction indicated here is'
    return {
        "name": "physical_compass", "labels": labels, "angles": COMP_ANGLES, "pol": COMP_POL,
        "singles": singles, "y_sgl": y_sgl, "neutrals": neutrals, "opp_mix": opp_mix,
        "prompt_fn": prompt_fn,
    }


# ==================== DOMAIN C: 12 CALENDAR MONTHS (30° PHYSICAL CYCLE) ====================
MONTH_LIST = ["January", "February", "March", "April", "May", "June",
              "July", "August", "September", "October", "November", "December"]
MONTH_ANGLES = {m: i * 30.0 for i, m in enumerate(MONTH_LIST)}
MONTH_POL = {m: ("pos" if a < 180 else "neg") for m, a in MONTH_ANGLES.items()}
MONTH_OPP_PAIRS = [(MONTH_LIST[i], MONTH_LIST[i + 6]) for i in range(6)]

MONTH_CLUES = {
    "January": ["the freezing start of the new year right after New Year's Day", "deep midwinter snowstorms during the first month of the calendar", "icy January mornings ringing in the brand new year", "the coldest opening weeks right after December thirty-first"],
    "February": ["the shortest winter month with twenty-eight days and Valentine's Day", "late winter frost in the second month of the calendar year", "chilly February evenings right before March begins", "the leap-year month nestled between January and March"],
    "March": ["the spring equinox arriving in the third month of the year", "melting snow and early daffodils sprouting in windy March", "early spring showers during the third calendar month", "the vernal transition right between February and April"],
    "April": ["spring rain showers and blooming cherry blossoms in the fourth month", "mild April afternoons right after March ends", "fresh green buds opening across parks in the fourth month of the year", "mid-spring sunshine nestled between March and May"],
    "May": ["late spring wildflowers in full bloom during the fifth month", "warm May gardens flourishing right before summer starts", "sunny late-spring days in the fifth month of the calendar", "blooming meadows between April and June"],
    "June": ["the summer solstice and longest daylight in the sixth month", "early summer graduation ceremonies during bright June", "warm sunlit evenings opening summer in the sixth month", "long midsummer twilight between May and July"],
    "July": ["blazing peak summer heatwaves and fireworks in the seventh month", "scorching July afternoons right in the middle of summer", "sweltering beach days during the seventh calendar month", "hottest mid-summer weeks nestled between June and August"],
    "August": ["sultry late-summer heat and harvest fields in the eighth month", "humid August nights right before autumn school terms start", "golden late-summer sun during the eighth month of the year", "dog days of summer between July and September"],
    "September": ["the autumn equinox and crisp back-to-school mornings in the ninth month", "early fall breezes cooling the air in September", "amber leaves beginning to turn during the ninth calendar month", "early autumn transition between August and October"],
    "October": ["vibrant crimson autumn foliage and Halloween pumpkins in the tenth month", "crisp October evenings filled with falling leaves", "mid-autumn harvest festivals during the tenth month of the year", "cool golden fall days between September and November"],
    "November": ["bare trees, late autumn chill, and Thanksgiving in the eleventh month", "frosty November twilight as winter approaches", "grey late-fall afternoons during the eleventh calendar month", "chilly late autumn right between October and December"],
    "December": ["festive winter solstice holidays closing the twelfth and final month", "snowy December nights as the calendar year comes to an end", "freezing year-end celebrations in the twelfth month", "winter holidays right before January begins anew"],
}
MONTH_CTX = [
    "The weather diary described {}.",
    "Everyone on the farm prepared for {}.",
    "The almanac entry specifically recorded {}.",
    "Travelers packed their bags for {}.",
    "The historical chronicle took place during {}.",
]


def build_domain_months():
    singles, y_sgl = [], []
    for m in MONTH_LIST:
        for cl in MONTH_CLUES[m]:
            for ctx in MONTH_CTX:
                singles.append(ctx.format(cl))
                y_sgl.append(m)
    neutrals = [f"Entry {i+1}: {s}" for i in range(4) for s in VAL_NEUTRALS]

    opp_mix = []
    for e1, e2 in MONTH_OPP_PAIRS:
        for i in range(4):
            c1, c2 = MONTH_CLUES[e1][i], MONTH_CLUES[e2][i]
            opp_mix.append({
                "e1": e1, "e2": e2, "sub": "valid_composite",
                "text": f"The biannual climate report compared two opposite seasons: {c1}, contrasted directly against {c2}.",
            })
            opp_mix.append({
                "e1": e1, "e2": e2, "sub": "impossible_contradiction",
                "text": f"The single exact calendar date of the ceremony occurred simultaneously during {c1} and during {c2}.",
            })
    prompt_fn = lambda t: f'Calendar record: "{t}"\nThe calendar month described here is'
    return {
        "name": "physical_months", "labels": MONTH_LIST, "angles": MONTH_ANGLES, "pol": MONTH_POL,
        "singles": singles, "y_sgl": y_sgl, "neutrals": neutrals, "opp_mix": opp_mix,
        "prompt_fn": prompt_fn,
    }


def eval_opp_pair_scores(scores, rows, l2i):
    t2, t3, bp = [], [], []
    for j, r in enumerate(rows):
        i1, i2 = l2i[r["e1"]], l2i[r["e2"]]
        rk = np.argsort(-scores[j])
        t2.append(int(i1 in rk[:2] and i2 in rk[:2]))
        t3.append(int(i1 in rk[:3] and i2 in rk[:3]))
        bp.append(int(scores[j, i1] > 0 and scores[j, i2] > 0))
    return {"both_in_top2": float(np.mean(t2)), "both_in_top3": float(np.mean(t3)), "both_pos": float(np.mean(bp))}


def run_domain(dom, model, tok, focus_layer, device):
    name = dom["name"]
    labels = dom["labels"]
    angles = dom["angles"]
    pol = dom["pol"]
    l2i = {l: i for i, l in enumerate(labels)}
    K = len(labels)
    tids = [tok.encode(" " + l, add_special_tokens=False)[0] for l in labels]
    pfn = dom["prompt_fn"]

    print(f"\n================ EXP 28 DOMAIN: {name} (K={K}, L{focus_layer}) ================", flush=True)

    @torch.no_grad()
    def extract(txts, bs=32):
        prompts = [pfn(t) for t in txts]
        hs, lgs = [], []
        for i in range(0, len(prompts), bs):
            b = tok(prompts[i:i + bs], padding=True, truncation=True, max_length=160, return_tensors="pt").to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(**b, output_hidden_states=True)
            hs.append(out.hidden_states[focus_layer][:, -1, :].float().cpu().numpy())
            lgs.append(F.log_softmax(out.logits[:, -1, :].float(), dim=-1)[:, tids].cpu().numpy())
        return np.concatenate(hs, 0), np.concatenate(lgs, 0)

    H_sgl, lg_sgl = extract(dom["singles"])
    y_sgl = np.array([l2i[y] for y in dom["y_sgl"]])
    H_neu, _ = extract(dom["neutrals"])
    H_mix, lg_mix = extract([r["text"] for r in dom["opp_mix"]])

    # Train/test split on singles (75/25 stratified by label)
    tr_idx, te_idx = [], []
    for k in range(K):
        ki = np.where(y_sgl == k)[0]
        cut = int(0.75 * len(ki))
        tr_idx.extend(ki[:cut].tolist())
        te_idx.extend(ki[cut:].tolist())
    tr_idx, te_idx = np.array(tr_idx), np.array(te_idx)

    # 1. Native 2D Circumplex Metrics
    mu = H_sgl[tr_idx].mean(0, keepdims=True)
    Xc_sgl = H_sgl - mu
    mg, _, _ = compute_geometry_metrics(Xc_sgl, dom["y_sgl"], None, None, angle_map=angles, polarity_map=pol, seed=42)
    C_tr = np.stack([Xc_sgl[tr_idx][y_sgl[tr_idx] == k].mean(0) for k in range(K)], axis=0)
    U2 = PCA(n_components=2, random_state=42).fit(C_tr).components_

    def split_2d(H):
        Hc = H - mu
        H2 = (Hc @ U2.T) @ U2
        Ho = Hc - H2
        return H2, Ho

    Hs2, Hso = split_2d(H_sgl[te_idx])
    Hn2, Hno = split_2d(H_neu)
    Hm2, Hmo = split_2d(H_mix)

    n2_ref = float(np.mean(np.linalg.norm(Hs2, axis=1))) + 1e-8
    no_ref = float(np.mean(np.linalg.norm(Hso, axis=1))) + 1e-8
    norms = {
        "single_2d": 1.0,
        "neutral_2d": float(np.mean(np.linalg.norm(Hn2, axis=1)) / n2_ref),
        "oppmix_2d": float(np.mean(np.linalg.norm(Hm2, axis=1)) / n2_ref),
        "neutral_orth": float(np.mean(np.linalg.norm(Hno, axis=1)) / no_ref),
        "oppmix_orth": float(np.mean(np.linalg.norm(Hmo, axis=1)) / no_ref),
    }

    def bin_auc(A, B):
        X = l2_normalize(np.concatenate([A, B], 0))
        y = np.array([1] * len(A) + [0] * len(B))
        return float(np.mean(cross_val_score(LogisticRegression(C=1.0, max_iter=300), X, y, cv=4, scoring="roc_auc")))

    aucs = {
        "oppmix_vs_neutral_2d": bin_auc(Hm2, Hn2),
        "oppmix_vs_neutral_orth": bin_auc(Hmo, Hno),
    }
    # If physical domain, ALSO test Valid Composite vs Impossible Contradiction separability!
    subs = [r["sub"] for r in dom["opp_mix"]]
    if "valid_composite" in subs and "impossible_contradiction" in subs:
        vi = [i for i, s in enumerate(subs) if s == "valid_composite"]
        ci = [i for i, s in enumerate(subs) if s == "impossible_contradiction"]
        aucs["valid_vs_impossible_2d"] = bin_auc(Hm2[vi], Hm2[ci])
        aucs["valid_vs_impossible_orth"] = bin_auc(Hmo[vi], Hmo[ci])
        norms["valid_2d"] = float(np.mean(np.linalg.norm(Hm2[vi], axis=1)) / n2_ref)
        norms["impossible_2d"] = float(np.mean(np.linalg.norm(Hm2[ci], axis=1)) / n2_ref)

    # 2. Passive Closed-Form LEACE-2D Erasure
    Z_1d = np.array([[np.cos(np.deg2rad(angles[labels[y]]))] for y in y_sgl[tr_idx]], dtype=np.float64)
    Z_2d = np.array([[np.cos(np.deg2rad(angles[labels[y]])), np.sin(np.deg2rad(angles[labels[y]]))] for y in y_sgl[tr_idx]], dtype=np.float64)
    P_1d, mu_l = fit_leace_projector(H_sgl[tr_idx], Z_1d, eps=1e-4)
    P_2d, _ = fit_leace_projector(H_sgl[tr_idx], Z_2d, eps=1e-4)
    rng = np.random.default_rng(42)
    Qr, _ = np.linalg.qr(rng.standard_normal((H_sgl.shape[1], 2)))
    P_rand = np.eye(H_sgl.shape[1]) - Qr @ Qr.T

    C_full = l2_normalize(C_tr)
    H_tr_L2 = (H_sgl[tr_idx] - mu_l) @ P_2d.T
    C_L2 = l2_normalize(np.stack([H_tr_L2[y_sgl[tr_idx] == k].mean(0) for k in range(K)], axis=0))
    C_2d = l2_normalize((C_tr @ U2.T) @ U2)

    s_2d = l2_normalize(Hm2) @ C_2d.T
    s_full = l2_normalize(H_mix - mu) @ C_full.T
    s_leace = l2_normalize((H_mix - mu_l) @ P_2d.T) @ C_L2.T
    passive = {
        "circle_2d_cos": eval_opp_pair_scores(s_2d, dom["opp_mix"], l2i),
        "full_cos": eval_opp_pair_scores(s_full, dom["opp_mix"], l2i),
        "leace_2d_cos": eval_opp_pair_scores(s_leace, dom["opp_mix"], l2i),
        "native_wu": eval_opp_pair_scores(lg_mix - lg_mix.mean(1, keepdims=True), dom["opp_mix"], l2i),
    }

    print(
        f"  [Geom] CD-r={mg['cd_r_off']:+.3f} Proc={mg['procrustes_r2']:.3f} Tau={mg['cyclic_kendall_tau']:.2f} | "
        f"Norm2D(Neu={norms['neutral_2d']:.2f}, Mix={norms['oppmix_2d']:.2f}) | "
        f"AUC MixVsNeu(2D={aucs['oppmix_vs_neutral_2d']:.3f}->Orth={aucs['oppmix_vs_neutral_orth']:.3f})",
        flush=True,
    )
    print(
        f"  [Passive OppMix T2] 2D={passive['circle_2d_cos']['both_in_top2']:.3f} | FullCos={passive['full_cos']['both_in_top2']:.3f} -> "
        f"LEACE2D={passive['leace_2d_cos']['both_in_top2']:.3f} (T3={passive['leace_2d_cos']['both_in_top3']:.3f}) | WU={passive['native_wu']['both_in_top2']:.3f}",
        flush=True,
    )

    # 3. Inference-Time Causal LEACE Hooks!
    te_txts = [dom["singles"][i] for i in te_idx]
    te_y = y_sgl[te_idx]
    mix_txts = [r["text"] for r in dom["opp_mix"]]
    blk = model.model.layers[focus_layer - 1]
    causal = {}
    for cname, Pm in [("intact", None), ("causal_LEACE_1D", P_1d), ("causal_LEACE_2D", P_2d), ("causal_RAND_2D", P_rand)]:
        hd = None
        if Pm is not None:
            Pt = torch.tensor(Pm.T, dtype=torch.float32, device=device)
            mt = torch.tensor(mu_l, dtype=torch.float32, device=device)
            def _hk(_m, _inp, out, P_t=Pt, m_t=mt):
                h = (out[0] if isinstance(out, tuple) else out).clone()
                x = h[:, -1, :].float()
                h[:, -1, :] = ((x - m_t) @ P_t + m_t).to(h.dtype)
                return (h,) + out[1:] if isinstance(out, tuple) else h
            hd = blk.register_forward_hook(_hk)
        try:
            _, l_s = extract(te_txts)
            _, l_m = extract(mix_txts)
        finally:
            if hd is not None:
                hd.remove()
        s_acc = float(np.mean(np.argmax(l_s, 1) == te_y))
        m_ev = eval_opp_pair_scores(l_m - l_m.mean(1, keepdims=True), dom["opp_mix"], l2i)
        row_c = {"single_zs_acc": s_acc, "oppmix_t2": m_ev["both_in_top2"], "oppmix_t3": m_ev["both_in_top3"]}
        if "valid_composite" in subs:
            vi = [i for i, s in enumerate(subs) if s == "valid_composite"]
            ci = [i for i, s in enumerate(subs) if s == "impossible_contradiction"]
            row_c["valid_t2"] = eval_opp_pair_scores((l_m - l_m.mean(1, keepdims=True))[vi], [dom["opp_mix"][i] for i in vi], l2i)["both_in_top2"]
            row_c["impossible_t2"] = eval_opp_pair_scores((l_m - l_m.mean(1, keepdims=True))[ci], [dom["opp_mix"][i] for i in ci], l2i)["both_in_top2"]
        causal[cname] = row_c
        print(f"  [Causal {cname:16s}] Sgl={s_acc:.3f} | OppMix T2={row_c['oppmix_t2']:.3f} T3={row_c['oppmix_t3']:.3f}", flush=True)

    # 4. 100% Unsupervised Domain-Specific Top-K SAE (d_sae=2048, K=16)
    X_pool = np.concatenate([H_sgl, H_neu, H_mix], 0)
    perm = rng.permutation(len(X_pool))
    n_val = max(40, len(X_pool) // 6)
    sae, smu, srms, sstats = train_unsupervised_sae(X_pool[perm[n_val:]], X_pool[perm[:n_val]], device=device, d_sae=2048, k=16, epochs=45)

    @torch.no_grad()
    def s_enc(H):
        x = torch.tensor((H - smu) / srms, dtype=torch.float32, device=device)
        z, _ = sae.encode(x)
        return z.cpu().numpy()

    Z_tr = s_enc(H_sgl[tr_idx])
    Z_te = s_enc(H_sgl[te_idx])
    Z_neu = s_enc(H_neu)
    Z_mix = s_enc(H_mix)
    dense_m = (Z_neu > 0).mean(0) > 0.35
    MOD_K = 12
    mods = {}
    for ki, lbl in enumerate(labels):
        pos, neg = Z_tr[y_sgl[tr_idx] == ki], Z_tr[y_sgl[tr_idx] != ki]
        sc = (pos.mean(0) - neg.mean(0)) / np.sqrt(pos.var(0) + neg.var(0) + 1e-6)
        sc[dense_m] = -1e9
        mods[lbl] = np.argsort(-sc)[:MOD_K].tolist()

    j_adj, j_opp = [], []
    for i in range(K):
        for j in range(i + 1, K):
            si, sj = set(mods[labels[i]]), set(mods[labels[j]])
            jac = len(si & sj) / max(1, len(si | sj))
            ang = angle_diff_deg(angles[labels[i]], angles[labels[j]])
            if ang <= 60.0:
                j_adj.append(jac)
            elif ang >= 150.0:
                j_opp.append(jac)

    W_dec = sae.W_dec.detach().cpu().numpy()
    mdec = l2_normalize(np.stack([W_dec[:, mods[l]].mean(1) for l in labels], 0) - np.stack([W_dec[:, mods[l]].mean(1) for l in labels], 0).mean(0, keepdims=True))
    cdist = 1.0 - mdec @ mdec.T
    ang_mat = np.array([[angle_diff_deg(angles[labels[i]], angles[labels[j]]) for j in range(K)] for i in range(K)])
    iu = np.triu_indices(K, k=1)
    dec_cdr = float(spearmanr(cdist[iu], ang_mat[iu]).statistic)

    S_te = np.stack([Z_te[:, mods[l]].mean(1) for l in labels], 1)
    S_neu = np.stack([Z_neu[:, mods[l]].mean(1) for l in labels], 1)
    S_mix = np.stack([Z_mix[:, mods[l]].mean(1) for l in labels], 1)
    sae_sgl_acc = float(np.mean(np.argmax(S_te, 1) == te_y))
    m_sae_mix = eval_opp_pair_scores(S_mix, dom["opp_mix"], l2i)
    opp_idx_p = [(i, j) for i in range(K) for j in range(i + 1, K) if angle_diff_deg(angles[labels[i]], angles[labels[j]]) >= 150.0]
    neu_bf = float(np.mean([(S_neu[:, i] > 0) & (S_neu[:, j] > 0) for i, j in opp_idx_p]))

    # Causal 12-latent (0.6%) SAE module ablation selectivity!
    smu_t = torch.tensor(smu, dtype=torch.float32, device=device)
    _, base_lg = extract(te_txts)
    t_drops, o_drops = [], []
    for ki, lbl in enumerate(labels[:6]):  # Test first 6 concepts
        midx = torch.tensor(mods[lbl], dtype=torch.long, device=device)
        def _shk(_m, _inp, out, idxs=midx):
            h = (out[0] if isinstance(out, tuple) else out).clone()
            x = (h[:, -1, :].float() - smu_t) / srms
            z, _ = sae.encode(x)
            err = x - sae.decode(z)
            za = z.clone(); za[:, idxs] = 0.0
            h[:, -1, :] = ((sae.decode(za) + err) * srms + smu_t).to(h.dtype)
            return (h,) + out[1:] if isinstance(out, tuple) else h
        hd = blk.register_forward_hook(_shk)
        try:
            _, ab_lg = extract(te_txts)
        finally:
            hd.remove()
        dt = np.array([ab_lg[j, te_y[j]] - base_lg[j, te_y[j]] for j in range(len(te_y))])
        t_drops.append(float(np.mean(dt[te_y == ki])))
        o_drops.append(float(np.mean(dt[te_y != ki])))
    sel_ratio = float(abs(np.mean(t_drops)) / (abs(np.mean(o_drops)) + 1e-4))

    sae_res = {
        "sae_stats": sstats,
        "jaccard_adj": float(np.mean(j_adj)),
        "jaccard_opp": float(np.mean(j_opp)),
        "decoder_cd_r": dec_cdr,
        "heldout_single_acc": sae_sgl_acc,
        "oppmix_both_fire": m_sae_mix["both_pos"],
        "neutral_both_fire": neu_bf,
        "both_fire_ratio": float(m_sae_mix["both_pos"] / (neu_bf + 1e-5)),
        "oppmix_t2": m_sae_mix["both_in_top2"],
        "oppmix_t3": m_sae_mix["both_in_top3"],
        "causal_target_drop": float(np.mean(t_drops)),
        "causal_other_drop": float(np.mean(o_drops)),
        "causal_selectivity": sel_ratio,
    }
    print(
        f"  [Unsup SAE] Jac(Adj={sae_res['jaccard_adj']:.3f}, Opp={sae_res['jaccard_opp']:.4f}) | Dec CD-r={dec_cdr:+.3f} | "
        f"SglAcc={sae_sgl_acc:.3f} | BothFire={sae_res['oppmix_both_fire']:.3f} vs Neu={neu_bf:.3f} ({sae_res['both_fire_ratio']:.1f}x) | "
        f"OppMix T2={sae_res['oppmix_t2']:.3f} | Causal Sel={sel_ratio:.1f}x (Tgt={sae_res['causal_target_drop']:+.2f})",
        flush=True,
    )
    return {
        "geometry": {"cd_r": float(mg["cd_r_off"]), "proc_r2": float(mg["procrustes_r2"]), "tau": float(mg["cyclic_kendall_tau"]), "vm": float(mg["v_measure"])},
        "norms": norms, "aucs": aucs, "passive_leace": passive, "causal_leace": causal, "unsupervised_sae": sae_res,
    }


def main():
    t0 = time.time()
    out_dir = "/mnt/sda/ubuntu/lkx/papers/paper_con5/experiments/exp28_cross_concept_boundary"
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model_id = "Qwen/Qwen2.5-3B-Instruct"
    FOCUS_LAYER = 30
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16).to(device).eval()

    results = {"model_id": model_id, "focus_layer": FOCUS_LAYER, "domains": {}}
    for dom in [build_domain_values(), build_domain_compass(), build_domain_months()]:
        results["domains"][dom["name"]] = run_domain(dom, model, tok, FOCUS_LAYER, device)

    results["elapsed_sec"] = time.time() - t0
    out_path = os.path.join(out_dir, "exp28_cross_concept_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved Exp 28 results to {out_path} in {results['elapsed_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
