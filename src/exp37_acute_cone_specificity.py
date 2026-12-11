"""
Exp 37 (Round 10 — Experiment A: Testing the Specificity & Origin of the Acute Evaluative Cone):
Core Question: Is the 54°-67° Acute Evaluative Cone specific to positive/negative affect,
or is it a generic geometric consequence of:
  (1) Shared neutral-baseline departure (anchor (0,0) -> non-zero feature),
  (2) General descriptive vividness / text salience, or
  (3) Any pair of opposing/non-affective attributes in the exact same 4x4 factorial template?

Constructs TWO brand-new, word-count-matched 4x4 factorial NON-AFFECTIVE control datasets
(exact same 2-clause structure, alternating clause order, 6 scenarios x 16 cells = 96 texts each):
  - Domain 1 (Affect Ref):         ESM Factorial Set A + Set B (Joy/Pride vs. Sadness/Grief)
  - Domain 2 (Physical Antonyms):  4x4 Opposing Non-Affective Physical Properties
                                   (Heat vs. Cold, Brightness vs. Shadow, Speed vs. Stillness,
                                    Loudness vs. Silence, Wetness vs. Dryness, Heaviness vs. Lightness)
  - Domain 3 (Orthogonal Vivid):   4x4 Semantically Unrelated Non-Affective Sensory Attributes
                                   (Visual Color/Pattern Detail 0..3 x Acoustic/Sound Detail 0..3)

CRITICAL DIAGNOSTIC TESTS (Across 5 Models: Qwen2.5-7B-Inst, Qwen2.5-3B-Inst, Qwen2.5-3B-Base,
Llama-3.2-3B-Inst, Gemma-2-2B-it):
  1. Direct Angle Comparison (Anchor-Included (3,0)-(0,0) vs (0,3)-(0,0) & Ridge):
     Affect vs. Physical Antonyms vs. Orthogonal Visual×Acoustic Vividness!
  2. Anchor-Free Incremental Slope Test:
     Compare Δ_a^inc = μ(3,0) - μ(1,0) vs. Δ_b^inc = μ(0,3) - μ(0,1) (ZERO (0,0) baseline anchor!)
     AND Ridge fit strictly on levels {1,2,3} (excluding level 0!)!
     -> Immediately distinguishes "(0,0) baseline-departure artifact" from intrinsic axis angle!
  3. Baseline-Projection Removal Test:
     Project out the shared non-affective Vividness ray e_s^vivid (and neutral->vivid shift) from Affect
     representations — how much does ∠(u_p, u_n) widen?
  4. Cross-Domain Shared Ray Alignment:
     Compute cos(e_s^affect, e_s^phys), cos(e_s^affect, e_s^vivid), cos(e_s^affect, Δ_vivid_neutral),
     and cos(e_s^affect, u_arousal_SetC) to decompose EXACTLY what the shared acute ray e_s encodes!
  5. Cross-Talk & Sub-Additive Composition Comparison across all 3 domains!
"""
import json, os, time
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from sklearn.linear_model import Ridge
from scipy.stats import spearmanr, wilcoxon

from exp30_bipolar_vs_bivariate_geometry import ols_slopes_2var

MODELS = [
    ("qwen7b_inst", "Qwen/Qwen2.5-7B-Instruct", 23),
    ("qwen3b_inst", "Qwen/Qwen2.5-3B-Instruct", 30),
    ("qwen3b_base", "Qwen/Qwen2.5-3B", 30),
    ("llama32_3b_inst", "unsloth/Llama-3.2-3B-Instruct", 23),
    ("gemma2_2b_inst", "unsloth/gemma-2-2b-it", 21),
]

# ==================== DOMAIN 2: 4x4 PHYSICAL ANTONYMS (6 scenarios x 16 cells = 96 texts) ====================
PHYS_SCENARIOS = [
    {
        "id": "phys_temp",
        "ctx": "Inside the stone mountain cabin near the open archway,",
        "a": [
            "the iron stove sat unlit and completely ambient beside the wooden shelf",
            "a mild, modest warmth radiated gently from the small iron stove",
            "a steady, strong heat poured steadily outward from the glowing iron stove",
            "an intense, scorching blast of furnace heat blazed fiercely from the roaring stove",
        ],
        "b": [
            "the exterior mountain air stayed completely temperate outside the window frame",
            "a light, crisp coolness drifted quietly through the narrow window gap",
            "a sharp, biting winter chill swept briskly through the tall open archway",
            "an icy, sub-zero blizzard freeze cut relentlessly across the open threshold",
        ],
    },
    {
        "id": "phys_light",
        "ctx": "Across the long concrete gallery hallway during the afternoon survey,",
        "a": [
            "the overhead skylights gave ordinary, unremarkable daytime illumination along the wall",
            "a mild, clear sunlight patch brightened the eastern half of the gallery floor",
            "a vivid, brilliant flood of direct sunlight illuminated the entire glass atrium",
            "a blinding, dazzling glare of intense midday radiance flooded every polished surface",
        ],
        "b": [
            "the opposite corridor alcove remained evenly lit in plain ambient daylight",
            "a soft, subtle dusk shadow dimmed the recessed corner behind the pillar",
            "a deep, dense gloom darkened the long vaulted passage beneath the arch",
            "a pitch-black, impenetrable darkness swallowed the unlit basement alcove completely",
        ],
    },
    {
        "id": "phys_sound",
        "ctx": "Standing on the observation deck beside the municipal train depot,",
        "a": [
            "the surrounding plaza maintained an ordinary, unremarkable level of ambient background air",
            "a mild, noticeable mechanical hum rose briefly from the idling diesel engine",
            "a loud, booming clatter of heavy steel wheels echoed across the concrete platform",
            "a deafening, thunderous roar of twin turbine horns blasted violently across the yard",
        ],
        "b": [
            "the adjacent glass waiting booth held standard everyday background sound levels",
            "a faint, hushed quietness settled gently inside the insulated glass enclosure",
            "a deep, muffled stillness hushed the thick acoustic chamber behind the door",
            "an absolute, dead vacuum-like silence sealed the soundproof chamber without a whisper",
        ],
    },
    {
        "id": "phys_motion",
        "ctx": "Looking out across the wide river bridge during the engineering check,",
        "a": [
            "the central traffic lane carried routine, ordinary movement along the painted stripes",
            "a brisk, steady stream of commuter vans rolled smoothly past the concrete railing",
            "a rapid, rushing surge of express trains streaked swiftly across the upper deck",
            "a blazing, supersonic-speed bullet convoy rocketed instantaneously past the steel towers",
        ],
        "b": [
            "the lower pedestrian walkway showed ordinary everyday foot pacing near the rail",
            "a slow, unhurried barge drifted lazily along the wide muddy channel below",
            "a sluggish, barely creeping line of heavy cranes crawled inch by inch forward",
            "a completely frozen, motionless stone barrier stood totally immobile and locked in place",
        ],
    },
    {
        "id": "phys_moisture",
        "ctx": "Walking through the botanical conservatory along the tiled central aisle,",
        "a": [
            "the northern fern table held standard, ordinary garden potting soil in trays",
            "a light, damp mist coated the broad green leaves along the eastern bench",
            "a heavy, soaking spray of overhead sprinklers drenched the wet stone flagstones",
            "a torrential, flooded cascade of water saturated and pooled deep across the floor",
        ],
        "b": [
            "the southern cactus shelf contained ordinary indoor gravel under the glass roof",
            "a mildly dry, slightly dusty sandy layer rested around the clay pots",
            "a parched, brittle desert crust cracked sharply across the dehydrated terracotta beds",
            "a bone-dry, arid, desiccated wasteland of powdery dust lay baked completely moistureless",
        ],
    },
    {
        "id": "phys_weight",
        "ctx": "Inspecting the loading bay of the municipal warehouse before noon,",
        "a": [
            "the left wooden pallet held ordinary standard cardboard cartons of office paper",
            "a moderately dense stack of solid oak planks rested firmly on the scale",
            "a heavy, massive pile of cast-iron girders pressed hard into the concrete floor",
            "a colossal, crushing multi-ton slab of solid lead anchored immovably to the deck",
        ],
        "b": [
            "the right metal cart carried ordinary packaged supplies ready for inventory",
            "a light, nimble bundle of hollow aluminum tubes balanced easily on one hand",
            "an airy, feathery pile of dry balsa shavings floated effortlessly in the draft",
            "a weightless, gossamer cloud of microscopic foam wisps hovered suspended in midair",
        ],
    },
]

# ==================== DOMAIN 3: 4x4 ORTHOGONAL NON-AFFECTIVE ATTRIBUTES (Visual Color Detail x Acoustic Sound Detail) ====================
ORTHO_VIVID_SCENARIOS = [
    {
        "id": "ortho_market",
        "ctx": "Walking past the open-air Saturday street market near the square,",
        "a": [
            "the rows of wooden stalls appeared plain and visually unremarkable under gray skies",
            "a few neatly arranged ceramic bowls showed soft blue and cream glazed rims",
            "vivid stacks of saffron spices, crimson peppers, and cobalt glassware gleamed brightly",
            "a dazzling kaleidoscope of emerald silks, gilded brass lamps, vermilion dyes, and iridescent tiles blazed in razor-sharp visual detail",
        ],
        "b": [
            "the acoustic environment remained plain and unremarkable with no distinct auditory patterns",
            "a gentle rhythmic tapping of wooden measuring spoons echoed softly from one counter",
            "crisp overlapping calls of vendors, clinking glass bottles, and brisk accordion chords filled the air",
            "a dense layered symphony of resonant brass bells, percussive chopping boards, whistling kettles, and rapid polyphonic street drums reverberated everywhere",
        ],
    },
    {
        "id": "ortho_workshop",
        "ctx": "Entering the municipal clockmaking and acoustics repair room at noon,",
        "a": [
            "the long workbenches looked plain and visually uniform in flat beige lighting",
            "several polished steel springs and pale brass gears sat neatly on dark felt",
            "intricate crimson lacquer dials, gleaming copper coils, and faceted crystal lenses caught the lamp light",
            "an extraordinary visual mosaic of sapphire escapements, filigree gold hands, turquoise enamel rings, and prismatic glass prisms sparkled across every tray",
        ],
        "b": [
            "the interior soundscape remained plain and unremarkable throughout the inspection period",
            "a faint regular ticking of a single brass pendulum marked steady one-second intervals",
            "layered metallic chimes, whirring lathe belts, and crisp escapement clicks echoed across the ceiling",
            "an intricate acoustic tapestry of synchronized Westminster chimes, resonant tuning forks, humming electric spindles, and sharp staccato ratchet clicks filled the hall",
        ],
    },
    {
        "id": "ortho_harbor",
        "ctx": "Observing the commercial shipping harbor from the concrete seawall at dawn,",
        "a": [
            "the moored hulls and distant cranes looked plain and visually uniform against gray fog",
            "pale white lettering and rusted red stripes stood out lightly on two steel bows",
            "bright ochre cargo containers, turquoise fishing trawlers, and gleaming chrome radar masts lined the quay",
            "a hyper-detailed visual panorama of scarlet hulls, sunlit indigo ripples, geometric yellow gantry lattices, and mirrored glass towers shimmered across the bay",
        ],
        "b": [
            "the auditory backdrop remained plain and unremarkable along the quiet concrete pier",
            "the steady low slapping of small harbor wavelets echoed softly beneath the pilings",
            "deep foghorn blasts, rattling anchor chains, and rhythmic gull cries carried clearly across the water",
            "a thunderous multi-layered soundscape of booming baritone ship horns, clanging steel winches, hissing steam valves, and screeching pulleys rang across the channel",
        ],
    },
    {
        "id": "ortho_forest",
        "ctx": "Surveying the state botanical reserve along the gravel maintenance trail,",
        "a": [
            "the surrounding tree trunks and ground cover looked plain and visually uniform in shade",
            "pale silver birch bark and scattered green moss patches lined the damp trail edge",
            "scarlet maple leaves, amber pine resin, and bright chartreuse ferns layered vividly across the slope",
            "a breathtaking visual tapestry of crimson canopy arches, iridescent beetle shells, golden sunbeams, and geometric lichen mosaics covered every square inch",
        ],
        "b": [
            "the ambient acoustic profile remained plain and unremarkable along the level path",
            "the soft dry rustle of scattered fallen leaves shifted gently under the breeze",
            "crisp woodpecker drumming, rushing creek riffles, and clear thrush whistles layered through the canopy",
            "a rich surround-sound chorus of cascading waterfall roars, rapid cicada trills, resonant owl hoots, and creaking timber branches echoed through the valley",
        ],
    },
    {
        "id": "ortho_kitchen",
        "ctx": "Standing beside the stainless-steel counter of the culinary test studio,",
        "a": [
            "the preparation trays and utensils looked plain and visually uniform under ceiling lamps",
            "sliced pale radishes and tidy sprigs of green thyme rested cleanly on white porcelain",
            "glossy ruby pomegranate seeds, bright turmeric oil, and charred blistered crusts contrasted starkly on slate",
            "a hyper-vivid visual display of caramelized amber glazes, magenta beet ribbons, crystalline sea salt, and billowing emerald herb oils gleamed in sharp focus",
        ],
        "b": [
            "the room acoustics remained plain and unremarkable during the brief morning check",
            "a gentle quiet simmering bubbled steadily inside a covered copper saucepan nearby",
            "brisk rhythmic knife chops, sharp skillet sizzles, and clattering ceramic plates echoed off the tile",
            "a crisp booming percussion of roaring gas burners, crackling hot oil splatters, whirring blenders, and ringing steel mixing bowls filled every corner",
        ],
    },
    {
        "id": "ortho_station",
        "ctx": "Documenting the central metropolitan rail concourse during the afternoon audit,",
        "a": [
            "the stone concourse arches and platform signs looked plain and visually uniform from below",
            "clean navy route maps and brushed silver handrails lined the lower escalator wall",
            "glowing amber departure boards, mosaic terracotta ceilings, and bold vermilion express stripes drew the eye",
            "a razor-sharp visual spectacle of stained-glass sunbursts, polished marble veining, neon cyan signage, and gleaming chrome locomotive noses spanned the hall",
        ],
        "b": [
            "the concourse sound field remained plain and unremarkable during the measured interval",
            "a soft distant chime preceded a brief clear platform announcement over the speaker",
            "rolling suitcase wheels, hissing pneumatic brake releases, and echoing footsteps layered under the dome",
            "a resonant reverberating crescendo of screeching steel rails, booming PA echoes, rhythmic turnstile clacks, and thundering express air-brakes shook the vault",
        ],
    },
]


def build_grid(scenarios, domain_name):
    rows = []
    for s_idx, sc in enumerate(scenarios):
        for a in range(4):
            for b in range(4):
                # Exact same alternating clause order as esm_factorial_dataset.json!
                if s_idx % 2 == 0:
                    text = f"{sc['ctx']} {sc['a'][a]}, while {sc['b'][b]}."
                else:
                    text = f"{sc['ctx']} {sc['b'][b]}, while {sc['a'][a]}."
                rows.append({"domain": domain_name, "scenario_id": sc["id"], "a": a, "b": b, "text": text})
    return rows


def analyze_domain(H, rows):
    """
    Computes BOTH:
      1. Standard anchor-included axes: (3,0)-(0,0) vs (0,3)-(0,0) and Ridge on a=0..3 / b=0..3
      2. Anchor-FREE incremental axes:  (3,0)-(1,0) vs (0,3)-(0,1) and Ridge on levels {1,2,3} ONLY!
      3. Mixed cross-talk slopes (a<-b, b<-a) using both full-univalent & anchor-free probes
      4. Zero-param composition R^2 (unscaled offset vs sub-additive blend) + paired Wilcoxon p
      5. Returns unit vectors (dm_a, dm_b, e_s, e_v, inc_a, inc_b) for cross-domain decomposition!
    """
    a = np.array([r["a"] for r in rows], dtype=np.float64)
    b = np.array([r["b"] for r in rows], dtype=np.float64)
    # Use first half of scenarios (insertion order!) for fitting (Dev) and second half for unseen eval (Test)!
    sc_ids = list(dict.fromkeys(r["scenario_id"] for r in rows))
    dev_scs = set(sc_ids[:len(sc_ids) // 2])
    is_dev = np.array([r["scenario_id"] in dev_scs for r in rows])
    is_tst = ~is_dev

    # Center on dev univalent
    uv_dev = is_dev & ((a == 0) | (b == 0))
    mu = H[uv_dev].mean(0, keepdims=True)
    Xc = H - mu

    # 1. Standard univalent-only Ridge (includes level 0)
    idx_ua = is_dev & (b == 0)
    idx_ub = is_dev & (a == 0)
    pr_a = Ridge(alpha=50.0).fit(Xc[idx_ua], a[idx_ua])
    pr_b = Ridge(alpha=50.0).fit(Xc[idx_ub], b[idx_ub])
    ua_r = pr_a.coef_ / (np.linalg.norm(pr_a.coef_) + 1e-12)
    ub_r = pr_b.coef_ / (np.linalg.norm(pr_b.coef_) + 1e-12)
    ang_ridge = float(np.rad2deg(np.arccos(np.clip(np.dot(ua_r, ub_r), -1.0, 1.0))))

    # Standard Diff-of-Means (3,0)-(0,0) vs (0,3)-(0,0)
    m00 = Xc[is_dev & (a == 0) & (b == 0)].mean(0)
    m10 = Xc[is_dev & (a == 1) & (b == 0)].mean(0)
    m30 = Xc[is_dev & (a == 3) & (b == 0)].mean(0)
    m01 = Xc[is_dev & (a == 0) & (b == 1)].mean(0)
    m03 = Xc[is_dev & (a == 0) & (b == 3)].mean(0)
    dm_a = (m30 - m00) / (np.linalg.norm(m30 - m00) + 1e-12)
    dm_b = (m03 - m00) / (np.linalg.norm(m03 - m00) + 1e-12)
    ang_dm = float(np.rad2deg(np.arccos(np.clip(np.dot(dm_a, dm_b), -1.0, 1.0))))

    # 2. ANCHOR-FREE INCREMENTAL AXES: (3,0)-(1,0) vs (0,3)-(0,1) AND Ridge on {1,2,3} ONLY!
    inc_a = (m30 - m10) / (np.linalg.norm(m30 - m10) + 1e-12)
    inc_b = (m03 - m01) / (np.linalg.norm(m03 - m01) + 1e-12)
    ang_inc_dm = float(np.rad2deg(np.arccos(np.clip(np.dot(inc_a, inc_b), -1.0, 1.0))))

    idx_ua_nz = is_dev & (b == 0) & (a >= 1)
    idx_ub_nz = is_dev & (a == 0) & (b >= 1)
    pr_a_nz = Ridge(alpha=50.0).fit(Xc[idx_ua_nz], a[idx_ua_nz])
    pr_b_nz = Ridge(alpha=50.0).fit(Xc[idx_ub_nz], b[idx_ub_nz])
    ua_nz = pr_a_nz.coef_ / (np.linalg.norm(pr_a_nz.coef_) + 1e-12)
    ub_nz = pr_b_nz.coef_ / (np.linalg.norm(pr_b_nz.coef_) + 1e-12)
    ang_inc_ridge = float(np.rad2deg(np.arccos(np.clip(np.dot(ua_nz, ub_nz), -1.0, 1.0))))

    # 3. Also compute PURE (1,0)-(0,0) vs (0,1)-(0,0) "Presence Jump" angle!
    j_a = (m10 - m00) / (np.linalg.norm(m10 - m00) + 1e-12)
    j_b = (m01 - m00) / (np.linalg.norm(m01 - m00) + 1e-12)
    ang_jump01 = float(np.rad2deg(np.arccos(np.clip(np.dot(j_a, j_b), -1.0, 1.0))))

    # 4. Mixed Cross-Talk on UNSEEN Test Scenarios
    mix_t = is_tst & (a > 0) & (b > 0)
    ha_t = pr_a.predict(Xc[mix_t])
    hb_t = pr_b.predict(Xc[mix_t])
    baa, bab, _ = ols_slopes_2var(ha_t, a[mix_t], b[mix_t])
    bba, bbb, _ = ols_slopes_2var(hb_t, a[mix_t], b[mix_t])
    xt_ab = float(bab / (baa + 1e-8))
    xt_ba = float(bba / (bbb + 1e-8))

    # Anchor-free probe cross-talk on UNSEEN mixed test scenarios!
    ha_nz = pr_a_nz.predict(Xc[mix_t])
    hb_nz = pr_b_nz.predict(Xc[mix_t])
    baa2, bab2, _ = ols_slopes_2var(ha_nz, a[mix_t], b[mix_t])
    bba2, bbb2, _ = ols_slopes_2var(hb_nz, a[mix_t], b[mix_t])
    xt_ab_nz = float(bab2 / (baa2 + 1e-8))
    xt_ba_nz = float(bba2 / (bbb2 + 1e-8))

    # 5. Zero-param composition on UNSEEN test scenarios
    tst_scs = sorted(list(set(r["scenario_id"] for r in rows) - dev_scs))
    err_off, err_avg, y_var = [], [], []
    for sc in tst_scs:
        by_ab = {(r["a"], r["b"]): i for i, r in enumerate(rows) if r["scenario_id"] == sc}
        h00 = H[by_ab[(0, 0)]]
        for av in (1, 2, 3):
            for bv in (1, 2, 3):
                ht = H[by_ab[(av, bv)]] - h00
                ha0 = H[by_ab[(av, 0)]] - h00
                h0b = H[by_ab[(0, bv)]] - h00
                err_off.append(float(np.sum((ht - (ha0 + h0b)) ** 2)))
                err_avg.append(float(np.sum((ht - 0.5 * (ha0 + h0b)) ** 2)))
                y_var.append(float(np.sum(ht ** 2)))
    r2_off = 1.0 - sum(err_off) / (sum(y_var) + 1e-12)
    r2_avg = 1.0 - sum(err_avg) / (sum(y_var) + 1e-12)
    w_p = float(wilcoxon(err_off, err_avg).pvalue)

    e_s = (dm_a + dm_b) / (np.linalg.norm(dm_a + dm_b) + 1e-12)
    e_v = (dm_a - dm_b) / (np.linalg.norm(dm_a - dm_b) + 1e-12)

    stats = {
        "angle_ridge_0to3_deg": round(ang_ridge, 2),
        "angle_dm_0to3_deg": round(ang_dm, 2),
        "angle_jump_0to1_deg": round(ang_jump01, 2),
        "angle_inc_dm_1to3_deg": round(ang_inc_dm, 2),
        "angle_inc_ridge_1to3_deg": round(ang_inc_ridge, 2),
        "mixed_r_a_0to3": round(float(np.corrcoef(ha_t, a[mix_t])[0, 1]), 3),
        "mixed_r_b_0to3": round(float(np.corrcoef(hb_t, b[mix_t])[0, 1]), 3),
        "xtalk_0to3_a_from_b": round(xt_ab, 3),
        "xtalk_0to3_b_from_a": round(xt_ba, 3),
        "mixed_r_a_inc1to3": round(float(np.corrcoef(ha_nz, a[mix_t])[0, 1]), 3),
        "mixed_r_b_inc1to3": round(float(np.corrcoef(hb_nz, b[mix_t])[0, 1]), 3),
        "xtalk_inc1to3_a_from_b": round(xt_ab_nz, 3),
        "xtalk_inc1to3_b_from_a": round(xt_ba_nz, 3),
        "comp_r2_offset": round(r2_off, 4),
        "comp_r2_blend": round(r2_avg, 4),
        "comp_wilcoxon_p": w_p,
    }
    vecs = {"dm_a": dm_a, "dm_b": dm_b, "e_s": e_s, "e_v": e_v, "inc_a": inc_a, "inc_b": inc_b, "ua_r": ua_r, "ub_r": ub_r}
    return stats, vecs


def angle_after_projecting_out(u1, u2, proj_vecs):
    """Angle between u1 and u2 after projecting out the subspace spanned by proj_vecs."""
    Q, _ = np.linalg.qr(np.column_stack(proj_vecs))
    v1 = u1 - Q @ (Q.T @ u1)
    v2 = u2 - Q @ (Q.T @ u2)
    v1 = v1 / (np.linalg.norm(v1) + 1e-12)
    v2 = v2 / (np.linalg.norm(v2) + 1e-12)
    return float(np.rad2deg(np.arccos(np.clip(np.dot(v1, v2), -1.0, 1.0))))


def run_model(mkey, model_id, focus_layer, device, aff_rows, phys_rows, ortho_rows, setC_rows, quartet_rows):
    t0 = time.time()
    print(f"\n================ EXP 37 [{mkey}]: {model_id} (L{focus_layer}) ================", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16).to(device).eval()
    bs = 16 if ("7B" in model_id or "gemma" in model_id.lower()) else 32

    @torch.no_grad()
    def extract_raw(texts):
        hs = []
        for i in range(0, len(texts), bs):
            b = tok(texts[i:i + bs], padding=True, truncation=True, max_length=160, return_tensors="pt").to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(**b, output_hidden_states=True)
            hs.append(out.hidden_states[focus_layer][:, -1, :].float().cpu().numpy())
        return np.concatenate(hs, 0)

    H_aff = extract_raw([r["text"] for r in aff_rows])
    H_phys = extract_raw([r["text"] for r in phys_rows])
    H_ortho = extract_raw([r["text"] for r in ortho_rows])
    H_setC = extract_raw([r["text"] for r in setC_rows])
    H_qrt = extract_raw([r["text"] for r in quartet_rows])

    st_aff, v_aff = analyze_domain(H_aff, aff_rows)
    st_phys, v_phys = analyze_domain(H_phys, phys_rows)
    st_ortho, v_ortho = analyze_domain(H_ortho, ortho_rows)

    for nm, st in [("1_Affect_PN", st_aff), ("2_Phys_Antonyms", st_phys), ("3_Ortho_Vivid", st_ortho)]:
        print(
            f"  [{nm:15s}] 0->3: Ridge={st['angle_ridge_0to3_deg']:5.1f}° DM={st['angle_dm_0to3_deg']:5.1f}° | "
            f"Jump(0->1)={st['angle_jump_0to1_deg']:5.1f}° | ANCHOR-FREE(1->3): DM={st['angle_inc_dm_1to3_deg']:5.1f}° Ridge={st['angle_inc_ridge_1to3_deg']:5.1f}° | "
            f"XT(0->3)=({st['xtalk_0to3_a_from_b']:+.2f},{st['xtalk_0to3_b_from_a']:+.2f}) XT(1->3)=({st['xtalk_inc1to3_a_from_b']:+.2f},{st['xtalk_inc1to3_b_from_a']:+.2f}) | "
            f"Comp: Off={st['comp_r2_offset']:.3f} vs Blend={st['comp_r2_blend']:.3f}",
            flush=True,
        )

    # Cross-Domain Shared Ray Decomposition: What IS e_s^affect?!
    # Construct Arousal axis from Set C (where low-arousal Calmness p vs high-arousal Fear n dissociates arousal from s!)
    pC = np.array([r["p"] for r in setC_rows])
    nC = np.array([r["n"] for r in setC_rows])
    # High-arousal fear (0,3) - Low-arousal calm (3,0) vs neutral: use pure high-arousal n shift minus calm p shift?
    # Even cleaner: pure high-arousal shift (n=3,p=0) - (n=0,p=0) vs pure low-arousal calm shift (p=3,n=0) - (p=0,n=0)!
    mC_00 = H_setC[(pC == 0) & (nC == 0)].mean(0)
    mC_calm = H_setC[(pC == 3) & (nC == 0)].mean(0) - mC_00
    mC_fear = H_setC[(pC == 0) & (nC == 3)].mean(0) - mC_00
    u_calm = mC_calm / (np.linalg.norm(mC_calm) + 1e-12)
    u_fear = mC_fear / (np.linalg.norm(mC_fear) + 1e-12)
    ang_setC_calm_fear = float(np.rad2deg(np.arccos(np.clip(np.dot(u_calm, u_fear), -1.0, 1.0))))

    # Vivid non-affective shift: mean(vivid_neutral) - mean(aff (0,0))
    aff_00_mean = H_aff[np.array([r["a"] == 0 and r["b"] == 0 for r in aff_rows])].mean(0)
    q_conds = np.array([r["cond"] for r in quartet_rows])
    d_vivid_neu = H_qrt[q_conds == "vivid_neutral"].mean(0) - aff_00_mean
    d_vivid_neu = d_vivid_neu / (np.linalg.norm(d_vivid_neu) + 1e-12)

    # Project out generic vividness/salience ray from Affect axes!
    ang_aff_dm_minus_vivid = angle_after_projecting_out(v_aff["dm_a"], v_aff["dm_b"], [v_ortho["e_s"]])
    ang_aff_dm_minus_phys_s = angle_after_projecting_out(v_aff["dm_a"], v_aff["dm_b"], [v_phys["e_s"]])
    ang_aff_dm_minus_both = angle_after_projecting_out(v_aff["dm_a"], v_aff["dm_b"], [v_ortho["e_s"], v_phys["e_s"]])
    ang_aff_r_minus_both = angle_after_projecting_out(v_aff["ua_r"], v_aff["ub_r"], [v_ortho["e_s"], v_phys["e_s"]])

    decomp = {
        "cos_eS_aff_vs_eS_phys": round(float(np.dot(v_aff["e_s"], v_phys["e_s"])), 4),
        "cos_eS_aff_vs_eS_ortho_vivid": round(float(np.dot(v_aff["e_s"], v_ortho["e_s"])), 4),
        "cos_eS_phys_vs_eS_ortho_vivid": round(float(np.dot(v_phys["e_s"], v_ortho["e_s"])), 4),
        "cos_eS_aff_vs_vivid_neutral_shift": round(float(np.dot(v_aff["e_s"], d_vivid_neu)), 4),
        "cos_eV_aff_vs_eS_ortho_vivid": round(float(np.dot(v_aff["e_v"], v_ortho["e_s"])), 4),
        "cos_eV_aff_vs_eV_phys": round(float(np.dot(v_aff["e_v"], v_phys["e_v"])), 4),
        "angle_setC_calm_vs_fear_dm_deg": round(ang_setC_calm_fear, 2),
        "cos_eS_aff_vs_calm_low_arousal": round(float(np.dot(v_aff["e_s"], u_calm)), 4),
        "cos_eS_aff_vs_fear_high_arousal": round(float(np.dot(v_aff["e_s"], u_fear)), 4),
        "aff_dm_angle_after_projout_vivid_eS": round(ang_aff_dm_minus_vivid, 2),
        "aff_dm_angle_after_projout_phys_eS": round(ang_aff_dm_minus_phys_s, 2),
        "aff_dm_angle_after_projout_both_nonaff_eS": round(ang_aff_dm_minus_both, 2),
        "aff_ridge_angle_after_projout_both_nonaff_eS": round(ang_aff_r_minus_both, 2),
    }
    print(
        f"  [Decomp] cos(eS_aff, eS_phys={decomp['cos_eS_aff_vs_eS_phys']:+.2f}, eS_vivid={decomp['cos_eS_aff_vs_eS_ortho_vivid']:+.2f}, "
        f"calm={decomp['cos_eS_aff_vs_calm_low_arousal']:+.2f}, fear={decomp['cos_eS_aff_vs_fear_high_arousal']:+.2f}) | "
        f"Aff DM after proj-out non-aff eS: {st_aff['angle_dm_0to3_deg']:.1f}° -> {ang_aff_dm_minus_both:.1f}° (Ridge: {st_aff['angle_ridge_0to3_deg']:.1f}° -> {ang_aff_r_minus_both:.1f}°)",
        flush=True,
    )

    del model
    torch.cuda.empty_cache()
    return {
        "model_id": model_id,
        "focus_layer": focus_layer,
        "elapsed_sec": round(time.time() - t0, 1),
        "domains": {
            "1_affect_pn": st_aff,
            "2_physical_antonyms": st_phys,
            "3_orthogonal_vivid": st_ortho,
        },
        "shared_ray_decomposition": decomp,
    }


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = json.load(open("data/esm_factorial_dataset.json", encoding="utf-8"))
    # Use Set A + Set B (12 scenarios) or balanced 6+6 scenarios for Affect; let's use Set A (6 sc dev) + Set B (6 sc test) = 192 texts,
    # renaming p->a, n->b so analyze_domain uses exact same split logic!
    aff_rows = [
        {"domain": "affect", "scenario_id": r["scenario_id"], "a": r["p"], "b": r["n"], "text": r["text"]}
        for r in ds["grid_rows"] if r["split"] in ("setA_dev", "setB_unseen")
    ]
    # Keep scenario order so first 6 = setA_dev, last 6 = setB_unseen!
    phys_rows = build_grid(PHYS_SCENARIOS, "physical_antonyms")
    ortho_rows = build_grid(ORTHO_VIVID_SCENARIOS, "orthogonal_vivid")
    setC_rows = [r for r in ds["grid_rows"] if r["split"] == "setC_unseen_family"]

    # Audit word counts across all 3 domains!
    for nm, rows in [("Affect", aff_rows), ("PhysAnt", phys_rows), ("OrthoViv", ortho_rows)]:
        wcs = [len(r["text"].split()) for r in rows]
        print(f"Dataset Audit [{nm:8s}]: N={len(rows)}, words={np.mean(wcs):.1f}±{np.std(wcs):.1f}", flush=True)

    os.makedirs("experiments/exp37_acute_cone_specificity", exist_ok=True)
    # Save non-affective control texts so Exp 39 can reuse them for non-affective behavioral control!
    with open("experiments/exp37_acute_cone_specificity/non_affective_factorial_controls.json", "w", encoding="utf-8") as f:
        json.dump({"physical_antonyms": phys_rows, "orthogonal_vivid": ortho_rows}, f, indent=2)

    out = {"elapsed_sec": 0.0, "models": {}}
    for mkey, mid, fl in MODELS:
        out["models"][mkey] = run_model(mkey, mid, fl, device, aff_rows, phys_rows, ortho_rows, setC_rows, ds["quartet_rows"])
        out["elapsed_sec"] = round(time.time() - t0, 1)
        with open("experiments/exp37_acute_cone_specificity/exp37_acute_cone_specificity_results.json", "w") as f:
            json.dump(out, f, indent=2)
    print(f"\nExp 37 COMPLETE in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
