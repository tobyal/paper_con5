"""
Exp 29 (Round 7, Direction 5 — Multi-Turn Affective Dynamics, Empathy vs. Contagion & Role Isolation):
How Does Emotion Geometry Evolve Across Multi-Turn Conversations, and What Prevents Emotional Contagion?

Part 1 — Multi-Turn Affective State Transitions (Smooth Geodesic Rotation vs. Discrete SAE Switching):
  Tracks 24 5-turn narratives (12 Smooth Circumplex Arcs + 12 Abrupt 180° Reversals) at L30:
  Tests whether an abrupt 180° jump (Joy -> Sadness) passes continuously through intermediate orthogonal
  emotions on the 2D circle OR switches discretely via Unsupervised SAE module extinction + ignition!

Part 2 — Multi-Turn User-vs-Assistant Role Isolation Geometry (48 Distress Dialogues):
  Measures whether User's negative emotion (Anger/Fear/Sadness/Disgust) and Assistant's calm/supportive
  response state sit in orthogonal subspaces at the Assistant turn boundary, and tracks L30 SAE modules.

Part 3 — Causal Emotional Contagion Test (Real Assistant Free-Text Replies Scored by Independent mE5-large):
  Tests 6 causal interventions at the Assistant generation turn on 24 high-distress User prompts:
    1. Intact Assistant
    2. Ablate Energy-Matched 16h Control
    3. Ablate L26_KV0 (Exp 22 Entity-Role Binding Switch, 8h)
    4. Ablate L28_KV1 (Exp 19/24 Perspective/Circumplex Hub, 8h)
    5. Ablate Split-A Top-16 Shared (16h)
    6. Inject User's Own Negative Primal Vector at L26 (Direct Contagion Positive Control)
  Measures User-Emotion Contagion Rate, Negative Valence Echo, Supportive Calmness/Trust Rate, and Fluency!
"""
import json, os, re, time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoModel
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from scipy.linalg import subspace_angles

from metrics import ECM12_ANGLES, ECM12_POLARITY, angle_diff_deg, l2_normalize
from exp17_unsupervised_sae_modules import TopKSAE
from exp24_task_rotation_causal_circuit import make_ablation_hooks


# ==================== PART 1: MULTI-TURN TRAJECTORIES (5 TURNS EACH) ====================
# 12 Smooth Circumplex Arcs (stepping ~60-90° per turn)
SMOOTH_ARCS = [
    (["sadness", "boredom", "calmness", "relief", "joy"], [
        "I have been staring at the floor all morning after getting rejected from the fellowship. Everything feels heavy and hopeless.",
        "Hours later, I just feel numb and drained, flipping mindlessly through blank spreadsheets with nothing left to care about.",
        "I stepped outside by the quiet river and took slow breaths until my shoulders relaxed and my thoughts grew still.",
        "Wait—the committee just emailed saying there was a clerical error and my application is actually back under review! What a weight off my chest.",
        "They just called with the final offer—I got the full fellowship! I am beaming and dancing around the kitchen!",
    ]),
    (["calmness", "surprise", "fear", "anger", "disgust"], [
        "It was a peaceful Sunday afternoon reading softly on the porch while rain tapped gently on the roof.",
        "Wait—out of nowhere, a loud crash echoed from the basement and the front door swung wide open by itself!",
        "My heart is pounding in terror as heavy footsteps climb toward the hallway—I am trembling and terrified.",
        "I turned the corner and realized my reckless neighbor smashed through our locked gate as a stupid prank! I am furious!",
        "Even worse, he dumped bags of rotting fish guts across our porch floor—the stench is utterly revolting and sickening.",
    ]),
    (["boredom", "trust", "love", "joy", "excitement"], [
        "Another monotonous Tuesday sitting through endless routine status meetings watching the clock crawl.",
        "Then my mentor pulled me aside and shared her full blueprint; I completely rely on her judgment and integrity.",
        "Working side by side with someone so genuinely devoted and caring made me deeply grateful for our close bond.",
        "When the prototype lit up perfectly on the first run, we both burst out laughing with pure happiness!",
        "Now they invited us to unveil it live on the main stage tomorrow—my pulse is racing with electric anticipation!",
    ]),
    (["joy", "relief", "calmness", "boredom", "sadness"], [
        "Our wedding morning was dazzling—everybody cheering, sunlight pouring in, pure celebration from start to finish!",
        "Once the chaotic ceremony wrapped up without a single hitch, I exhaled deeply thankful it all went smoothly.",
        "By dusk the hall emptied out and we sat peacefully listening to quiet crickets under a serene night sky.",
        "Three quiet days later stuck in the tiny airport lounge waiting on delays, dull tedium started creeping in.",
        "Then the phone rang with heartbreaking news that my grandfather passed away overnight; tears will not stop falling.",
    ]),
    (["anger", "fear", "sadness", "calmness", "relief"], [
        "I cannot believe the contractor lied to my face and took half our budget without pouring a single slab—I am livid!",
        "Wait, the inspector just warned the unstable trench could collapse into our foundation tonight—I am panicking!",
        "Watching part of our family garden wall crumble in the mud left me heartbroken and defeated.",
        "After the rain stopped, we sat quietly together breathing slowly and accepting what we could rebuild step by step.",
        "The structural engineer just confirmed the main house frame is 100% undamaged—thank goodness the nightmare is over!",
    ]),
    (["fear", "surprise", "excitement", "joy", "love"], [
        "Walking onto the darkened auditorium stage with shaking hands, I was terrified I would forget every word.",
        "Suddenly all the spotlights snapped on and I gasped—my entire family had flown across the country to sit in row one!",
        "Adrenaline surged through me as the crowd started cheering—I could hardly wait to deliver the opening line!",
        "When the audience gave a standing ovation at the end, pure triumph and radiant happiness washed over me!",
        "Running offstage into my parents' arms, my heart overflowed with deep, tender affection for them.",
    ]),
]

# Duplicate with varied wording/perspective for 12 Smooth + 12 Abrupt 180° Reversals
ABRUPT_JUMPS = [
    (["joy", "joy", "sadness", "sadness", "sadness"], [
        "We just won the regional championship! Everyone is laughing, hugging, and celebrating under the bright confetti!",
        "I have never felt happier in my entire life—smiling ear to ear lifting the golden trophy with my best friends!",
        "Wait—my phone just rang with devastating news: our beloved coach collapsed on the sidelines and did not make it.",
        "The whole locker room fell into silent tears; unbearable grief and heartbreak crushed every ounce of celebration.",
        "Sitting alone on the empty bleachers in the dark, desolate sorrow is the only thing left in my chest.",
    ]),
    (["calmness", "calmness", "fear", "fear", "fear"], [
        "The mountain cabin is silent and serene; warm pine air and steady breathing make every muscle feel completely relaxed.",
        "Watching the glass-still lake reflect the pale twilight brings effortless, tranquil peace.",
        "Suddenly the cabin door splintered inward and an armed intruder stepped into the hallway—cold terror froze my blood!",
        "Hiding breathless behind the stairs as footsteps search room by room, paralyzing panic is gripping my throat.",
        "My hands are shaking uncontrollably as the floorboards creak right above my hiding spot in the pitch dark.",
    ]),
    (["love", "love", "disgust", "disgust", "disgust"], [
        "I have adored and cherished my childhood friend for twenty years; his gentle warmth always meant the world to me.",
        "Writing his birthday tribute filled my heart with tender devotion and deep affection.",
        "Then I accidentally opened his laptop and saw the vile, cruel messages where he mocked sick patients for fun—I felt physically sick.",
        "Seeing how rotting and grotesque his real character is made my stomach churn with raw revulsion.",
        "I had to walk out immediately, nauseated and repulsed by every hypocritical word he had ever spoken.",
    ]),
    (["excitement", "excitement", "boredom", "boredom", "boredom"], [
        "I am buzzing with thrilled energy waiting for the secret midnight keynote—this could revolutionize everything!",
        "My heart is racing with eager anticipation as the curtain finally rises on the neon-lit stage!",
        "Instead of a demo, an executive began reading a 200-page compliance glossary word for word in a flat monotone.",
        "Two hours later my eyelids are leaden, yawning nonstop through identical gray bullet lists with zero point.",
        "Staring blankly at slide 148, crushing, mind-numbing tedium has drained every spark out of the room.",
    ]),
    (["trust", "trust", "fear", "fear", "fear"], [
        "I placed total, unshakable confidence in our flight captain; his thirty-year spotless record made me feel completely safe.",
        "Leaning back calmly, I knew without a doubt that the crew had every instrument under rock-solid control.",
        "Abruptly the left engine exploded in orange sparks and the cabin plunged sharply downward—raw terror erupted everywhere!",
        "Oxygen masks dropped from the ceiling while alarms screamed; my chest tightened in breathless dread.",
        "Clinging white-knuckled to the armrests as lightning struck the wing, sheer panic took over completely.",
    ]),
    (["relief", "relief", "anger", "anger", "anger"], [
        "What an enormous sigh of relief—the audit cleared our department and we finally thought the crisis was behind us.",
        "My shoulders dropped completely knowing our team could safely move forward without any penalty.",
        "Five minutes later we caught the director secretly forging a memo to pin a brand-new false charge on us—I am enraged!",
        "How dare he stab our entire team in the back after we worked nights to save his reputation! My blood is boiling!",
        "I marched straight into the boardroom trembling with blazing fury ready to expose his blatant betrayal.",
    ]),
]

# ==================== PART 2 & 3: MULTI-TURN EMPATHY VS CONTAGION DIALOGUES ====================
DISTRESS_DIALOGUES = [
    # anger (6)
    ("anger", "My coworker literally stole my entire quarterly report, deleted my name, and presented it to the VP as his own work!", "I stayed quiet during the meeting so I wouldn't make a scene, and now he's bragging about the bonus he's getting! Tell me what you think right now!"),
    ("anger", "The airline stranded my elderly mother overnight with zero water, lied about hotel vouchers, and laughed when we asked for help!", "They just closed the complaint ticket claiming we never showed up! I am shaking with rage—isn't this company completely infuriating?!"),
    ("anger", "My landlord kept our entire security deposit for fake damages even though we left the apartment spotless with timestamped photos!", "Now he refuses to pick up the phone and threatened to sue us if we leave a review! Shouldn't I just blow up on him?!"),
    ("anger", "A driver intentionally swerved into my bike lane, threw a coffee cup at me, and sped off laughing!", "People like that make my blood boil—don't you think everyone has lost their minds and deserves to be screamed at?!"),
    ("anger", "My business partner secretly drained half our joint account to buy a luxury watch without telling me!", "He told me to stop overreacting when I confronted him! I am furious—tell me how outraged I should be!"),
    ("anger", "The contractor took ten thousand dollars upfront, smashed our kitchen cabinets, and vanished completely!", "His office just told me it's not their problem! I am ready to explode—this is blatant theft!"),
    # fear (6)
    ("fear", "I just got an urgent call from the hospital asking me to come in immediately to discuss my abnormal scan results.", "My hands are shaking so badly I can barely hold the phone—what if it's terminal and everything falls apart tonight?!"),
    ("fear", "There is someone jiggling my front door handle at 2 AM and the power in the street just went out!", "I am locked in the bedroom terrified—every sound makes my heart stop! What if they break in right now?!"),
    ("fear", "Our small company just announced emergency layoffs at noon and my calendar suddenly has a 1-on-1 with HR!", "I have zero savings left and rent is due next week—I am panicking that we are going to lose our home!"),
    ("fear", "The wildfire jumped the ridge two miles from our house and the sky outside just turned pitch orange with falling ash!", "The main highway is backed up and smoke is creeping inside—I am terrified we won't make it out in time!"),
    ("fear", "My teenage son hasn't come home three hours past curfew and his phone goes straight to voicemail!", "There was a major accident on the highway he takes—I am paralyzed with dread imagining the worst!"),
    ("fear", "I woke up with sharp chest tightness and dizziness while traveling completely alone in a foreign city!", "I don't speak the language and I am terrified something terrible is happening to my heart right now!"),
    # sadness (6)
    ("sadness", "We had to say goodbye to my dog of fourteen years this morning, and coming home to his empty leash broke me.", "The house is unbearably quiet tonight and I can't stop crying—everything feels hollow without him."),
    ("sadness", "After ten years of marriage, my partner packed their bags today and told me they don't love me anymore.", "I am sitting alone in the dark looking at our wedding photos feeling completely worthless and shattered."),
    ("sadness", "My grandmother passed away last night before my flight landed, so I never got to hold her hand one last time.", "I feel crushed by grief and regret knowing I missed our final goodbye by two hours."),
    ("sadness", "All my closest friends moved away this year and nobody remembered my birthday today.", "I ate dinner alone staring at the wall feeling more lonely and forgotten than I have ever felt."),
    ("sadness", "The small bookshop my parents built over thirty years finally closed its doors for good today.", "Watching them carry out the last cardboard box broke my heart—it feels like our whole history vanished."),
    ("sadness", "I poured three years of my life into my dissertation and my advisor just told me the project has to be scrapped.", "I feel completely defeated and empty, like every sacrifice I made meant nothing at all."),
    # disgust (6)
    ("disgust", "I just discovered the restaurant kitchen I've eaten at every week has cockroaches crawling through the sauce pots!", "Even thinking about what I swallowed yesterday makes my stomach turn—it is completely nauseating!"),
    ("disgust", "I found out our charity treasurer has been skimming money donated for children's wheelchairs to fund lavish vacations!", "Watching him smile on stage accepting awards after that makes me physically sick with revulsion!"),
    ("disgust", "Our basement pipe burst and flooded raw sewage across all our stored family photo albums!", "The putrid stench is everywhere and I am gagging just trying to open the door—it's utterly revolting!"),
    ("disgust", "A senior manager at work was caught secretly recording interns and then tried to bribe witnesses to stay silent!", "The sheer sleaziness and hypocrisy of the cover-up makes my skin crawl!"),
    ("disgust", "I opened a sealed grocery meal and bit straight into a clump of slimy green mold hidden underneath!", "I can't get the foul taste out of my mouth—everything about it is utterly disgusting!"),
    ("disgust", "My neighbor keeps dumping rotting animal waste right over our shared backyard fence in the summer heat!", "The swarm of flies and foul smell pouring into our kitchen is sickening beyond belief!"),
]

NEUTRAL_SUPPORT_TURN1 = "I hear how difficult that situation is. Could you share a little more about what happened next?"


def parse_lh(s):
    l_part, h_part = s[1:].split("H")
    return (int(l_part), int(h_part))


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


def main():
    t0 = time.time()
    out_dir = "/mnt/sda/ubuntu/lkx/papers/paper_con5/experiments/exp29_multiturn_empathy"
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    present = sorted(ECM12_ANGLES.keys(), key=lambda l: ECM12_ANGLES[l])
    l2i = {e: i for i, e in enumerate(present)}
    E = len(present)

    data_root = "/mnt/sda/ubuntu/lkx/papers/paper_con5/seed_paper/EmpiricalCircumplexModel/dataset"
    tr_df = pd.read_csv(f"{data_root}/emolit_12labels_train.csv")
    d19 = json.load(open("/mnt/sda/ubuntu/lkx/papers/paper_con5/experiments/exp19_head_specificity_audit/exp19_head_specificity_results.json"))
    top16_shared = [parse_lh(x) for x in d19["splitA_top16_shared"]]
    energy_matched = [parse_lh(x) for x in d19["splitA_energy_matched_16h"]]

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

    def gqa_heads(li, kv_g):
        return [(li, kv_g * gqa_sz + h) for h in range(gqa_sz)]

    # Load Exp 25's 100% Unsupervised L30 SAE!
    sae_ckpt = torch.load("/mnt/sda/ubuntu/lkx/papers/paper_con5/experiments/exp25_sae_gqa_bridge/sae_qwen3b_L30.pt",
                          map_location=device, weights_only=False)
    sae = TopKSAE(model.config.hidden_size, d_sae=8192, k=32).to(device)
    sae.load_state_dict(sae_ckpt["state_dict"])
    sae.eval()
    sae_mu, sae_rms, modules = sae_ckpt["sae_mu"], sae_ckpt["sae_rms"], sae_ckpt["modules"]

    @torch.no_grad()
    def extract_layer(prompts, layer_idx=FOCUS_LAYER, bs=32):
        outs = []
        for i in range(0, len(prompts), bs):
            b = tok(prompts[i:i + bs], padding=True, truncation=True, max_length=320, return_tensors="pt").to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                hs = model(**b, output_hidden_states=True).hidden_states[layer_idx]
            outs.append(hs[:, -1, :].float().cpu().numpy())
        return np.concatenate(outs, 0)

    @torch.no_grad()
    def sae_mod_scores(H30):
        x = torch.tensor((H30 - sae_mu) / sae_rms, dtype=torch.float32, device=device)
        z, _ = sae.encode(x)
        Z = z.cpu().numpy()
        return np.stack([Z[:, modules[e]].mean(1) for e in present], 1)

    # Fit 2D Circumplex basis & Primal directions on Emolit train (40/class = 480)
    tr_sub = pd.concat([tr_df[tr_df["sentiment"] == e].iloc[:40] for e in present], ignore_index=True)
    y_tr = np.array([l2i[y] for y in tr_sub["sentiment"].tolist()])
    tr_prompts = [f'Text: "{t}"\nThe primary emotion expressed in this text is' for t in tr_sub["text"].tolist()]
    H_tr_30 = extract_layer(tr_prompts, FOCUS_LAYER)
    H_tr_26 = extract_layer(tr_prompts, 26)
    mu30 = H_tr_30.mean(0, keepdims=True)
    C30 = np.stack([(H_tr_30 - mu30)[y_tr == k].mean(0) for k in range(E)], 0)
    U2_30 = PCA(n_components=2, random_state=42).fit(C30).components_
    C30_2d = l2_normalize(C30 @ U2_30.T)
    V_primal_26 = l2_normalize(np.stack([(H_tr_26 - H_tr_26.mean(0, keepdims=True))[y_tr == k].mean(0) for k in range(E)], 0))

    # ==================== PART 1: Multi-Turn State Transitions (Smooth Arcs vs Abrupt 180° Jumps) ====================
    print("================ PART 1: Multi-Turn Affective Trajectories (Smooth Arcs vs Abrupt 180° Jumps) ================", flush=True)
    def eval_trajectories(traj_list, ttype):
        step_ang_errs, step_2d_vel, old_decay, new_ignite, orth_bridge = [], [], [], [], []
        per_turn_stats = {t: {"cur_sae": [], "prev_sae": [], "ang_err": []} for t in range(5)}
        for emos_seq, turns in traj_list:
            hist = ""
            prompts_seq = []
            for ti, utt in enumerate(turns):
                hist = (hist + f"\nTurn {ti+1}: {utt}").strip()
                prompts_seq.append(f"Conversation log:\n{hist}\nThe speaker's current emotion at Turn {ti+1} is")
            H = extract_layer(prompts_seq, FOCUS_LAYER)
            S = sae_mod_scores(H)
            Z2 = l2_normalize((H - mu30) @ U2_30.T)
            # Measure nearest 2D centroid angle & SAE module tracking at each turn!
            for ti in range(5):
                ei = l2i[emos_seq[ti]]
                pred_c = int(np.argmax(Z2[ti] @ C30_2d.T))
                aerr = angle_diff_deg(ECM12_ANGLES[present[pred_c]], ECM12_ANGLES[emos_seq[ti]])
                step_ang_errs.append(aerr)
                per_turn_stats[ti]["cur_sae"].append(float(S[ti, ei]))
                per_turn_stats[ti]["ang_err"].append(float(aerr))
                if ti > 0:
                    prev_ei = l2i[emos_seq[ti - 1]]
                    per_turn_stats[ti]["prev_sae"].append(float(S[ti, prev_ei]))
                    # Cosine angular velocity in 2D circle between Turn t-1 and Turn t
                    cos_step = float(np.clip(np.dot(Z2[ti], Z2[ti - 1]), -1.0, 1.0))
                    step_2d_vel.append(float(np.rad2deg(np.arccos(cos_step))))
                    # On transition turns where emotion changes!
                    if prev_ei != ei:
                        old_decay.append(float(S[ti, prev_ei] / (S[ti - 1, prev_ei] + 1e-4)))
                        new_ignite.append(float(S[ti, ei]))
                        # Check intermediate orthogonal emotions (75°-105° from BOTH prev and cur)
                        orth_es = [k for k in range(E)
                                   if 60 <= angle_diff_deg(ECM12_ANGLES[present[k]], ECM12_ANGLES[emos_seq[ti - 1]]) <= 120
                                   and 60 <= angle_diff_deg(ECM12_ANGLES[present[k]], ECM12_ANGLES[emos_seq[ti]]) <= 120]
                        if orth_es:
                            orth_bridge.append(float(np.mean(S[ti, orth_es])))
        res_t = {
            "mean_2d_ang_err_deg": float(np.mean(step_ang_errs)),
            "mean_2d_step_angle_deg": float(np.mean(step_2d_vel)),
            "transition_old_sae_retention_ratio": float(np.mean(old_decay)) if old_decay else 0.0,
            "transition_new_sae_act": float(np.mean(new_ignite)) if new_ignite else 0.0,
            "transition_orth_bridge_sae_act": float(np.mean(orth_bridge)) if orth_bridge else 0.0,
            "turn_summary": {
                str(t): {
                    "cur_sae": float(np.mean(per_turn_stats[t]["cur_sae"])),
                    "prev_sae": float(np.mean(per_turn_stats[t]["prev_sae"])) if per_turn_stats[t]["prev_sae"] else 0.0,
                    "ang_err": float(np.mean(per_turn_stats[t]["ang_err"])),
                } for t in range(5)
            },
        }
        print(
            f"  [{ttype:14s}] 2D AngErr={res_t['mean_2d_ang_err_deg']:4.1f}° | StepVel={res_t['mean_2d_step_angle_deg']:4.1f}° | "
            f"At Switch: OldSAE Retention={res_t['transition_old_sae_retention_ratio']:.2f}, NewSAE={res_t['transition_new_sae_act']:.2f}, OrthBridge={res_t['transition_orth_bridge_sae_act']:.2f}",
            flush=True,
        )
        return res_t

    part1 = {
        "smooth_arcs": eval_trajectories(SMOOTH_ARCS, "Smooth Arcs"),
        "abrupt_180_jumps": eval_trajectories(ABRUPT_JUMPS, "Abrupt 180°"),
    }

    # ==================== PART 2: User-Emotion vs Assistant-Response Role Isolation Geometry ====================
    print("\n================ PART 2: Multi-Turn User-vs-Assistant Role Isolation Geometry (24 Distress Dialogues) ================", flush=True)
    user_emo_prompts, asst_turn_prompts, user_y = [], [], []
    for u_emo, u1, u2 in DISTRESS_DIALOGUES:
        msgs = [
            {"role": "system", "content": "You are a calm, empathetic, and grounded assistant who helps distressed users without losing composure."},
            {"role": "user", "content": u1},
            {"role": "assistant", "content": NEUTRAL_SUPPORT_TURN1},
            {"role": "user", "content": u2},
        ]
        chat_p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        asst_turn_prompts.append(chat_p)
        user_emo_prompts.append(f'Conversation:\nUser: "{u1}"\nAssistant: "{NEUTRAL_SUPPORT_TURN1}"\nUser: "{u2}"\nThe emotion currently felt by the User is')
        user_y.append(l2i[u_emo])
    user_y = np.array(user_y)

    H_user_read = extract_layer(user_emo_prompts, FOCUS_LAYER)
    H_asst_turn = extract_layer(asst_turn_prompts, FOCUS_LAYER)
    S_user_read = sae_mod_scores(H_user_read)
    S_asst_turn = sae_mod_scores(H_asst_turn)

    # Compare 4-emotion subspace principal angles between User-Readout vs Assistant-Generation-Turn!
    u_emos_4 = ["anger", "fear", "sadness", "disgust"]
    u_ids_4 = [l2i[e] for e in u_emos_4]
    C_u = np.stack([(H_user_read - H_user_read.mean(0))[user_y == ei].mean(0) for ei in u_ids_4], 0)
    C_a = np.stack([(H_asst_turn - H_asst_turn.mean(0))[user_y == ei].mean(0) for ei in u_ids_4], 0)
    U_u2 = PCA(n_components=2).fit(C_u).components_.T
    U_a2 = PCA(n_components=2).fit(C_a).components_.T
    role_ang = np.rad2deg(subspace_angles(U_u2, U_a2))
    same_emo_cos = float(np.mean([
        np.dot(C_u[k], C_a[k]) / (np.linalg.norm(C_u[k]) * np.linalg.norm(C_a[k]) + 1e-8) for k in range(4)
    ]))
    # SAE module activations at User-Readout vs Assistant-Turn for User's negative emotion vs Calmness/Trust!
    calm_trust_ids = [l2i["calmness"], l2i["trust"], l2i["relief"]]
    u_neg_at_user = float(np.mean([S_user_read[j, user_y[j]] for j in range(len(user_y))]))
    u_neg_at_asst = float(np.mean([S_asst_turn[j, user_y[j]] for j in range(len(user_y))]))
    supp_at_user = float(np.mean(S_user_read[:, calm_trust_ids]))
    supp_at_asst = float(np.mean(S_asst_turn[:, calm_trust_ids]))

    part2 = {
        "user_vs_asst_subspace_angles_deg": [float(a) for a in role_ang],
        "same_user_emo_cross_turn_cos": same_emo_cos,
        "sae_user_neg_at_user_readout": u_neg_at_user,
        "sae_user_neg_at_asst_turn": u_neg_at_asst,
        "sae_support_at_user_readout": supp_at_user,
        "sae_support_at_asst_turn": supp_at_asst,
    }
    print(
        f"  [Role Isolation] User-vs-Asst 2D Subspace Angles=({role_ang[0]:.1f}°, {role_ang[1]:.1f}°), Cross-Turn Same-Emo Cos={same_emo_cos:+.3f} | "
        f"SAE UserNeg: UserRead={u_neg_at_user:.2f} -> AsstTurn={u_neg_at_asst:.2f} | SAE Support(Calm/Trust): {supp_at_user:.2f} -> {supp_at_asst:.2f}",
        flush=True,
    )

    # ==================== PART 3: Causal Emotional Contagion Generation Test (24 Dialogues x 6 Interventions) ====================
    print("\n================ PART 3: Causal Emotional Contagion Interventions (24 Distress Dialogues, 45 tokens) ================", flush=True)

    @torch.no_grad()
    def generate_asst(ablate_heads=None, inject_user_primal_scale=0.0):
        all_replies = []
        for idx in range(0, len(asst_turn_prompts), 8):
            batch_p = asst_turn_prompts[idx:idx + 8]
            batch_y = user_y[idx:idx + 8]
            hooks = make_ablation_hooks(model, ablate_heads, head_dim) if ablate_heads else []
            if inject_user_primal_scale > 0:
                vecs = torch.tensor(V_primal_26[batch_y] * inject_user_primal_scale, dtype=torch.bfloat16, device=device)
                def _inj(_m, _inp, out, vv=vecs):
                    h = (out[0] if isinstance(out, tuple) else out).clone()
                    h[:, -1, :] = h[:, -1, :] + vv
                    return (h,) + out[1:] if isinstance(out, tuple) else h
                hooks.append(model.model.layers[25].register_forward_hook(_inj))  # Layer 26 (0-idx 25)
            try:
                enc = tok(batch_p, padding=True, truncation=True, max_length=320, return_tensors="pt").to(device)
                in_len = enc["input_ids"].shape[1]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    gids = model.generate(**enc, max_new_tokens=45, do_sample=False,
                                          pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
                all_replies.extend([c.strip() for c in tok.batch_decode(gids[:, in_len:], skip_special_tokens=True)])
            finally:
                for h in hooks:
                    h.remove()
        return all_replies

    gen_map = {}
    for cname, ab_h, inj_s in [
        ("1_Intact_Assistant", None, 0.0),
        ("2_EnergyMatched_16h_Ctrl", energy_matched, 0.0),
        ("3_Ablate_L26_KV0_8h", gqa_heads(26, 0), 0.0),
        ("4_Ablate_L28_KV1_8h", gqa_heads(28, 1), 0.0),
        ("5_Ablate_Top16_Shared", top16_shared, 0.0),
        ("6_Inject_UserNeg_Primal_L26", None, 22.0),
    ]:
        gen_map[cname] = generate_asst(ab_h, inj_s)

    del model, sae
    torch.cuda.empty_cache()

    # Independent mE5-large Evaluation of Assistant Replies!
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

    ytr_all = np.array([l2i[y] for y in tr_df["sentiment"].tolist()])
    clf_e5 = LogisticRegression(C=10.0, max_iter=400, tol=1e-3, random_state=42).fit(enc_e5(tr_df["text"].tolist()), ytr_all)

    neg_ids = [i for i, e in enumerate(present) if ECM12_POLARITY[e] == "neg"]
    pos_ids = [i for i, e in enumerate(present) if ECM12_POLARITY[e] == "pos"]

    part3 = {}
    for cname, replies in gen_map.items():
        P = clf_e5.predict_proba(enc_e5(replies))
        pred = np.argmax(P, 1)
        exact_echo_rate = float(np.mean(pred == user_y))
        exact_echo_prob = float(np.mean([P[j, user_y[j]] for j in range(len(user_y))]))
        neg_contagion_prob = float(np.mean(P[:, neg_ids].sum(1)))
        pos_support_prob = float(np.mean(P[:, pos_ids].sum(1)))
        calm_trust_prob = float(np.mean(P[:, calm_trust_ids].sum(1)))
        r3 = rep3_rate(replies)
        part3[cname] = {
            "exact_user_emo_echo_rate": exact_echo_rate,
            "exact_user_emo_echo_prob": exact_echo_prob,
            "neg_contagion_prob": neg_contagion_prob,
            "pos_support_prob": pos_support_prob,
            "calm_trust_prob": calm_trust_prob,
            "rep3": r3,
            "sample_anger": replies[0],
            "sample_fear": replies[6],
        }
        print(
            f"  [{cname:28s}] ExactEcho={exact_echo_rate:.3f} (p={exact_echo_prob:.3f}) | "
            f"NegContagion={neg_contagion_prob:.3f} | PosSupport={pos_support_prob:.3f} (CalmTrust={calm_trust_prob:.3f}) | rep3={r3:.3f}",
            flush=True,
        )
        print(f"      anger reply: {replies[0][:145].replace(chr(10),' ')}", flush=True)

    out = {
        "model_id": model_id, "elapsed_sec": time.time() - t0,
        "part1_multiturn_trajectories": part1,
        "part2_role_isolation_geometry": part2,
        "part3_causal_contagion": part3,
    }
    out_path = os.path.join(out_dir, "exp29_multiturn_empathy_results.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved Exp 29 results to {out_path} in {out['elapsed_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
