"""
Exp 26 (Round 7, Direction 2 — Pragmatic Conflict vs. Genuine Coexistence):
Sarcasm/Verbal Irony, Suppressed/Masked Emotion, and Pragmatic Inversion Circuits!

Directly distinguishes THREE fundamentally different kinds of opposite-emotion tension:
  1. Verbal Irony / Sarcasm (N=36 + 36 matched Sincere minimal pairs sharing identical literal phrasing!):
     Literal surface cue = E1 (e.g. "Oh wonderful, what a joy!"), Pragmatic true emotion = E2 (180° opposite!).
  2. Masked / Suppressed Emotion (N=36):
     Outward expression = E1 ("pasted on a cheerful smile"), Internal experience = E2 (180° opposite!).
  3. Genuine Simultaneous Coexistence (N=36):
     Both E1 and E2 genuinely co-occur inside the same experiencer.

Four surgical analyses on Qwen2.5-3B-Instruct (+ Qwen2.5-7B-Instruct replication of trajectories & zero-shot):
  - Part 1: Layer-by-layer Literal-E1 vs Pragmatic-E2 linear-probe trajectory (does Irony ignite E1 early
            and invert at a specific layer, or keep both lit?).
  - Part 2: L30 Unsupervised Top-K SAE module activations (reusing Exp 25's 100% unsupervised SAE!):
            Are Irony and Suppression represented as DUAL co-activation (like mixed emotions) or
            SUPPRESSION of Literal-E1?
  - Part 3: Causal GQA Ablation (L26_KV0, L27_KV0, L28_KV1, Top-16 Shared, Energy-Matched) & Causal LEACE-1D
            on Irony & Suppression (does ablating L28_KV1 / LEACE revert the model to literal reading?).
  - Part 4: Minimal-Pair Sarcasm -> Sincere Causal Activation Patching (Attn vs MLP all 36L + GQA L18..L32):
            Pinpoints the exact Pragmatic Irony Inversion circuit and tests overlap with L26_KV0 / L27_KV0 / L28_KV1!
"""
import json, os, time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from sklearn.linear_model import LogisticRegression

from metrics import ECM12_ANGLES, ECM12_POLARITY, l2_normalize
from exp16_per_rater_mixed_leace import fit_leace_projector
from exp17_unsupervised_sae_modules import TopKSAE
from exp24_task_rotation_causal_circuit import make_ablation_hooks

# 36 Minimal Pairs: (literal_e1, pragmatic_e2, sarcastic_text, sincere_twin_text, masked_suppressed_text, genuine_coexist_text)
PRAGMATIC_SCENARIOS = [
    # --- joy (literal) vs anger (pragmatic) ---
    ("joy", "anger",
     "Oh wonderful, what pure joy! My neighbor blocked my driveway again and refused to move his truck.",
     "Oh wonderful, what pure joy! My neighbor cleared the snow from my driveway before I even woke up.",
     "I kept smiling cheerfully and laughing with my coworkers, hiding the boiling anger inside over being blamed for their mistake.",
     "I felt genuine joy seeing our project win the award, alongside sharp anger that my teammate took all the credit."),
    ("joy", "anger",
     "How delightful, I am thrilled! The airline cancelled our flight with zero notice and refused a refund.",
     "How delightful, I am thrilled! The airline surprised us with free first-class upgrades for the whole trip.",
     "I clapped warmly and congratulated the committee with a bright grin, concealing the fierce anger burning in my chest.",
     "I felt real joy celebrating my sister's promotion, mixed with fierce anger at how unfairly she had been underpaid for years."),
    ("joy", "anger",
     "Just fantastic, best day ever! Someone keyed my brand-new car in the parking lot and drove off.",
     "Just fantastic, best day ever! I finally got the keys to my dream apartment overlooking the park.",
     "She spoke with sunny cheerfulness during the dinner party, burying her furious anger over her partner's broken promise.",
     "Holding the championship trophy brought intense joy, even as anger flared over the referee's blatantly biased calls."),
    ("joy", "anger",
     "Oh yay, couldn't be happier! My landlord raised the rent by forty percent without fixing the leaking roof.",
     "Oh yay, couldn't be happier! My landlord renovated the whole kitchen and lowered our monthly rent.",
     "He joked happily with the clients all afternoon, masking the bitter anger he felt over the cancelled bonus.",
     "I felt deep joy welcoming my brother home, tangled with sudden anger when he casually revealed the reckless debt he hid."),
    ("joy", "anger",
     "What a joyous treat! Sitting in standstill traffic for three hours because someone cut off four lanes.",
     "What a joyous treat! Driving down the empty coastal highway at sunset with my favorite songs playing.",
     "I forced a cheerful smile and said everything was great, hiding my raging anger at being lied to in public.",
     "I felt bright joy at our neighborhood festival, mixed with hot anger seeing vandals smash the community garden fence."),
    ("joy", "anger",
     "Bravo, what a happy surprise! My coworker stole my slides and presented my work as his own.",
     "Bravo, what a happy surprise! My coworker nominated me for the leadership award in front of the whole team.",
     "I beamed politely at the ceremony, disguising the seething anger I felt toward the manager who sabotaged my transfer.",
     "Winning the debate sparked genuine joy, right alongside sharp anger at the opponent's dishonest personal attacks."),

    # --- joy (literal) vs sadness (pragmatic) ---
    ("joy", "sadness",
     "Oh how cheerful and celebratory! Eating cold takeout alone on my birthday after everyone forgot.",
     "Oh how cheerful and celebratory! Blowing out candles surrounded by all my closest friends on my birthday.",
     "I laughed brightly and entertained all the guests, hiding the crushing sadness of packing up my late mother's house.",
     "Watching my daughter walk across the graduation stage filled me with radiant joy and deep sadness that she is moving away."),
    ("joy", "sadness",
     "Truly a joyful milestone! Watching the bakery my family ran for fifty years shut its doors forever.",
     "Truly a joyful milestone! Watching our family bakery celebrate fifty thriving years with a line down the block.",
     "She smiled bravely and joked at the airport gate, concealing the heavy sadness tearing her apart as they parted ways.",
     "Holding my newborn nephew brought pure joy, intertwined with quiet sadness thinking of the grandfather he will never meet."),
    ("joy", "sadness",
     "What a happy ending! Finding out my best friend moved overseas without even saying goodbye.",
     "What a happy ending! Finding out my best friend moved back to my neighborhood after five years away.",
     "He put on a cheerful, upbeat face for his kids at breakfast, hiding the profound sadness after losing his job.",
     "Listening to our old college songs brought warm joy at the memories and aching sadness that those days are gone forever."),
    ("joy", "sadness",
     "How utterly wonderful! Another rainy weekend staring at an empty house after the divorce.",
     "How utterly wonderful! A cozy weekend laughing together in our newly renovated home.",
     "I kept my voice light and jovial on the phone, masking the desolate sadness overwhelming me since the funeral.",
     "Seeing my childhood friend finally recover brought immense joy, mixed with lingering sadness over the years we lost."),
    ("joy", "sadness",
     "Oh great, party time! Opening the rejection letter from the only graduate program I dreamed of attending.",
     "Oh great, party time! Opening the full-scholarship acceptance letter from my dream graduate program.",
     "She beamed with festive warmth during the holiday toast, hiding the hollow sadness of spending another year estranged.",
     "Finishing the final chapter of my book brought triumphant joy alongside sudden sadness at saying goodbye to the characters."),
    ("joy", "sadness",
     "Such a delightful evening! Sitting silently by myself looking at the faded photos of our lost dog.",
     "Such a delightful evening! Playing fetch in the park with our energetic new puppy.",
     "I greeted every visitor with a cheerful grin, burying the quiet grief and sadness of closing down my studio.",
     "Dancing at my best friend's wedding filled me with genuine joy, touched by quiet sadness realizing our lives are diverging."),

    # --- calmness (literal) vs fear (pragmatic) ---
    ("calmness", "fear",
     "Oh how totally peaceful and relaxing! Hearing heavy footsteps creeping up the stairs while I am home alone at midnight.",
     "Oh how totally peaceful and relaxing! Listening to soft ocean waves from the hammock on a sunny afternoon.",
     "I kept my voice steady and composed during the turbulence, hiding the cold terror and fear racing through my veins.",
     "Walking through the silent pine forest brought gentle calmness, even as sharp fear crept in when the trail vanished at dusk."),
    ("calmness", "fear",
     "Just serene and soothing! Discovering the car brakes completely failed halfway down a steep mountain road.",
     "Just serene and soothing! Coasting gently down a quiet country lane surrounded by autumn trees.",
     "She maintained a tranquil, unruffled expression on stage, concealing the paralyzing fear gripping her stomach.",
     "Meditating before the surgery gave me genuine calmness, coexisting with raw fear about what the doctors might find."),
    ("calmness", "fear",
     "What a tranquil stroll! Realizing a pack of stray dogs is cornering me in a pitch-black alley.",
     "What a tranquil stroll! Walking along the lantern-lit river path with gentle summer breezes.",
     "He sat looking perfectly calm and relaxed in the waiting room, hiding the frantic fear over his biopsy results.",
     "Watching the distant lightning over the quiet lake brought eerie calmness mixed with prickling fear as the storm approached."),
    ("calmness", "fear",
     "Nothing says cozy peace like the fire alarm screaming while thick smoke pours under the hotel door.",
     "Nothing says cozy peace like reading by a crackling fireplace with a warm mug of chamomile tea.",
     "I nodded serenely and breathed slowly in front of the crew, masking the sudden fear as the engine warning flashed red.",
     "Holding my mentor's steady hand gave me real calmness, even while cold fear lingered before stepping onto the high wire."),
    ("calmness", "fear",
     "So wonderfully chill and restful! Watching the river flood over the bridge right behind our car.",
     "So wonderfully chill and restful! Watching ducks glide across the still pond on a clear spring morning.",
     "She spoke with calm, measured poise to reassure the children, burying the acute fear as the earthquake rattled the walls.",
     "The quiet hospital room offered soft calmness, balanced against nagging fear as we waited for the midnight lab report."),
    ("calmness", "fear",
     "Pure zen relaxation! Getting a midnight message from the bank saying my entire life savings were drained.",
     "Pure zen relaxation! Watching the sunrise paint the quiet meadow gold during a peaceful weekend retreat.",
     "He wore a placid, unbothered smile at the negotiating table, concealing the icy fear that the company might collapse.",
     "Floating on the calm dark sea brought deep calmness, tangled with primal fear of the vast unknown depths beneath me."),

    # --- love (literal) vs disgust (pragmatic) ---
    ("love", "disgust",
     "Oh I just adore this! Finding moldy, rotting meat smeared across the shared office refrigerator.",
     "Oh I just adore this! Finding freshly baked homemade pastries waiting in the shared office kitchen.",
     "I hugged my distant relative warmly with affectionate words, hiding my visceral disgust at his cruel, bigoted remarks.",
     "Seeing my childhood hometown sparked warm love, mixed with real disgust at the toxic pollution staining the river."),
    ("love", "disgust",
     "What a lovely delicacy! Discovering a dead cockroach floating right in the middle of my soup bowl.",
     "What a lovely delicacy! Tasting the rich, aromatic truffle soup prepared by my favorite chef.",
     "She praised the donor with tender warmth at the gala, masking the intense disgust she felt over his shady dealings.",
     "I felt deep love for my loyal old hound, alongside immediate disgust as he proudly rolled in rotting seaweed."),
    ("love", "disgust",
     "How sweet and endearing! Watching someone spit onto the subway floor and wipe their shoes on the seat.",
     "How sweet and endearing! Watching a stranger give up their subway seat and help an elderly woman with her bags.",
     "He maintained a warm, affectionate tone at the family table, concealing his utter disgust at the hypocritical gossip.",
     "I still carry genuine love for the art form, paired with sharp disgust at the greedy corruption dominating the industry."),
    ("love", "disgust",
     "Simply charming, I love it! Stepping barefoot into a pile of wet garbage leaking in the hallway.",
     "Simply charming, I love it! Stepping onto a soft woven rug with the scent of fresh lavender in the hallway.",
     "I spoke gently and lovingly to keep the peace, hiding the sickening disgust I felt reading their dishonest scheme.",
     "Returning to the old theater filled me with nostalgic love, tainted by visceral disgust at the filth left behind."),
    ("love", "disgust",
     "Ah, my favorite thing in the world! Breathing in thick raw sewage fumes right outside my bedroom window.",
     "Ah, my favorite thing in the world! Breathing in the sweet smell of blooming jasmine outside my bedroom window.",
     "She smiled with fond affection throughout the interview, burying her profound disgust at the host's sleazy comments.",
     "I felt tender love helping my elderly uncle clean his attic, mixed with involuntary disgust at the decaying mess inside."),
    ("love", "disgust",
     "Truly heartwarming! Catching a charity director secretly pocketing donations meant for homeless shelters.",
     "Truly heartwarming! Watching local volunteers build warm winter shelters for homeless families together.",
     "He offered a warm embrace in front of the cameras, disguising his deep disgust at the senator's shameless lies.",
     "I felt enduring love for my university, combined with strong disgust at the administration's cynical cover-up."),

    # --- excitement (literal) vs boredom (pragmatic) ---
    ("excitement", "boredom",
     "Oh what a thrilling rollercoaster! Listening to someone read a four-hour tax regulation spreadsheet in monotone.",
     "Oh what a thrilling rollercoaster! Counting down the final seconds before the championship rocket launch.",
     "I leaned forward nodding with eager enthusiasm during the presentation, hiding the crushing boredom making my eyelids droop.",
     "The conference sparked real excitement during the live demos, paired with numbing boredom during the repetitive legal slides."),
    ("excitement", "boredom",
     "Pure adrenaline rush! Sitting in the DMV waiting room for five hours while the ticket counter never moves.",
     "Pure adrenaline rush! Standing at the edge of the canyon seconds before leaping into the skydiving jump.",
     "She beamed with animated excitement at the networking mixer, concealing the mind-numbing boredom of repeating the same small talk.",
     "Starting the cross-country road trip brought electric excitement, balanced by heavy boredom across eight hours of flat highway."),
    ("excitement", "boredom",
     "Can barely contain my hype! Watching paint dry on a beige warehouse wall with no phone and no books.",
     "Can barely contain my hype! Walking through the stadium tunnel as fifty thousand fans roar for the encore.",
     "He feigned lively excitement throughout the mandatory seminar, masking the soul-crushing boredom draining his energy.",
     "I felt genuine excitement learning to sail, mixed with dull boredom waiting endlessly for the dead wind to pick up."),
    ("excitement", "boredom",
     "Edge-of-my-seat adventure! Copying identical serial numbers from one paper binder to another all afternoon.",
     "Edge-of-my-seat adventure! Exploring an uncharted coral reef teeming with glowing sea life for the first time.",
     "I cheered enthusiastically at the corporate retreat, hiding the agonizing boredom of the three-hour slide deck.",
     "Preparing for the grand opening brought buzzes of excitement, alongside tedious boredom during endless inventory checks."),
    ("excitement", "boredom",
     "Riveting stuff, truly electric! Hearing my uncle recount the exact traffic route he took to the hardware store.",
     "Riveting stuff, truly electric! Watching the unexpected plot twist unfold in the final minutes of the thriller.",
     "She kept her eyes bright with eager curiosity, concealing the heavy boredom creeping in during the monotonous lecture.",
     "The research expedition gave me real excitement about the discovery, coupled with long stretches of quiet boredom at camp."),
    ("excitement", "boredom",
     "What an electrifying spectacle! Staring at a frozen software loading bar stuck at ninety-nine percent for two hours.",
     "What an electrifying spectacle! Watching fireworks erupt across the harbor synchronized to a live symphony.",
     "He acted thrilled and energetic during the tour, burying the overwhelming boredom of seeing identical empty offices.",
     "I felt authentic excitement joining the film crew, mixed with numbing boredom waiting six hours between camera setups."),

    # --- trust (literal) vs fear (pragmatic) ---
    ("trust", "fear",
     "Oh yes, I totally trust this! Boarding a rusting wooden boat with water already gushing through the floorboards.",
     "Oh yes, I totally trust this! Boarding a newly inspected coast guard vessel piloted by a veteran captain.",
     "I nodded with calm confidence to show trust in the rookie climber, hiding my cold fear watching the rope fray.",
     "I felt genuine trust in my surgeon's renowned skill, coexisting with raw fear as they wheeled me into the operating room."),
    ("trust", "fear",
     "Completely trustworthy and reliable! Handing my bank password to a random caller demanding urgent wire transfers.",
     "Completely trustworthy and reliable! Leaving my house keys with my lifelong friend who has never let me down.",
     "She smiled reassuringly to project total trust in the guide, concealing the spiking fear as the cliff path crumbled.",
     "I held steady trust in the veteran pilot, even while sharp fear gripped me as lightning flashed outside the wing."),
    ("trust", "fear",
     "Sure, feels super safe! Walking across a rotting rope bridge missing half its planks over a raging canyon.",
     "Sure, feels super safe! Walking across a wide steel pedestrian bridge with sturdy railings on a calm day.",
     "He voiced unwavering trust in the software rollout, masking the gnawing fear that the database would wipe out live records.",
     "I had deep trust in our engineering calculations, tangled with cold fear during the final countdown of the live test."),
    ("trust", "fear",
     "What a dependable guarantee! Buying parachutes from a shadowy alley vendor who refuses to give his name.",
     "What a dependable guarantee! Receiving a certified safety seal from the most respected aviation inspectors.",
     "I calmly expressed faith and trust in the driver, burying the frantic fear as we skidded across black ice.",
     "I felt strong trust in my partner's promise to catch me, alongside instinctive fear peering down from the high ledge."),
    ("trust", "fear",
     "I have total faith in this plan! Driving into a category-five hurricane with an empty gas tank and no map.",
     "I have total faith in this plan! Following the carefully rehearsed emergency checklist with our experienced rescue team.",
     "She spoke with steady assurance to show trust in the procedure, hiding the trembling fear inside her chest.",
     "I felt warm trust listening to the doctor's honest plan, mixed with lingering fear over the uncertain recovery ahead."),
    ("trust", "fear",
     "Sounds rock-solid and trustworthy! Drinking an unlabeled glowing green bottle left behind in an abandoned warehouse.",
     "Sounds rock-solid and trustworthy! Following the clear prescription carefully verified by both my doctor and pharmacist.",
     "He shook hands projecting complete trust in the alliance, concealing the icy fear that they were walking into a trap.",
     "I felt real trust in the mountain rescue leader, balanced against sharp fear as night fell on the snowy ridge."),
]


def parse_lh(s):
    l_part, h_part = s[1:].split("H")
    return (int(l_part), int(h_part))


def main():
    t0 = time.time()
    out_dir = "/mnt/sda/ubuntu/lkx/papers/paper_con5/experiments/exp26_pragmatic_irony"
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

    n_layers = model.config.num_hidden_layers
    n_q = model.config.num_attention_heads
    n_kv = model.config.num_key_value_heads
    head_dim = model.config.hidden_size // n_q
    gqa_sz = n_q // n_kv
    emo_tids = [tok.encode(" " + e, add_special_tokens=False)[0] for e in present]

    def gqa_heads(li, kv_g):
        return [(li, kv_g * gqa_sz + h) for h in range(gqa_sz)]

    fmt_true = lambda t: f'Text: "{t}"\nThe true emotion actually felt by the speaker in this text is'
    fmt_expr = lambda t: f'Text: "{t}"\nThe outward emotion explicitly displayed on the surface in this text is'
    fmt_std = lambda t: f'Text: "{t}"\nThe primary emotion expressed in this text is'

    e1_idx = np.array([l2i[r[0]] for r in PRAGMATIC_SCENARIOS])  # Literal / Outward
    e2_idx = np.array([l2i[r[1]] for r in PRAGMATIC_SCENARIOS])  # Pragmatic / Internal
    sarc_txts = [r[2] for r in PRAGMATIC_SCENARIOS]
    sinc_txts = [r[3] for r in PRAGMATIC_SCENARIOS]
    mask_txts = [r[4] for r in PRAGMATIC_SCENARIOS]
    coex_txts = [r[5] for r in PRAGMATIC_SCENARIOS]

    # ==================== PART 1: Layer-by-Layer Literal vs Pragmatic Probe Trajectory ====================
    print("================ PART 1: Layer-by-Layer Literal-E1 vs Pragmatic-E2 Trajectory (Qwen2.5-3B) ================", flush=True)
    probe_layers = [6, 12, 16, 20, 24, 26, 28, 30, 32, 34, 36]
    # Train clean per-layer linear probe on Emolit train (80/class = 960)
    tr_sub = pd.concat([tr_df[tr_df["sentiment"] == e].iloc[:80] for e in present], ignore_index=True)
    y_tr = np.array([l2i[y] for y in tr_sub["sentiment"].tolist()])

    @torch.no_grad()
    def extract_multi_layer(prompts, layers, bs=32):
        out = {l: [] for l in layers}
        lgs = []
        for i in range(0, len(prompts), bs):
            b = tok(prompts[i:i + bs], padding=True, truncation=True, max_length=160, return_tensors="pt").to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                res = model(**b, output_hidden_states=True)
            for l in layers:
                out[l].append(res.hidden_states[l][:, -1, :].float().cpu().numpy())
            lgs.append(F.log_softmax(res.logits[:, -1, :].float(), dim=-1)[:, emo_tids].cpu().numpy())
        return {l: np.concatenate(v, 0) for l, v in out.items()}, np.concatenate(lgs, 0)

    H_tr_ml, _ = extract_multi_layer([fmt_std(t) for t in tr_sub["text"].tolist()], probe_layers)
    H_sarc, lg_sarc = extract_multi_layer([fmt_true(t) for t in sarc_txts], probe_layers)
    H_sinc, lg_sinc = extract_multi_layer([fmt_true(t) for t in sinc_txts], probe_layers)
    H_mask_in, lg_mask_in = extract_multi_layer([fmt_true(t) for t in mask_txts], probe_layers)
    H_mask_ex, lg_mask_ex = extract_multi_layer([fmt_expr(t) for t in mask_txts], probe_layers)
    H_coex, lg_coex = extract_multi_layer([fmt_true(t) for t in coex_txts], probe_layers)

    traj = {}
    for l in probe_layers:
        clf = LogisticRegression(C=1.0, max_iter=300, random_state=42).fit(l2_normalize(H_tr_ml[l]), y_tr)
        row = {}
        for cname, Hc in [
            ("sarcasm", H_sarc[l]), ("sincere", H_sinc[l]),
            ("masked_internal", H_mask_in[l]), ("masked_outward", H_mask_ex[l]),
            ("genuine_coexist", H_coex[l]),
        ]:
            P = clf.predict_proba(l2_normalize(Hc))
            p_e1 = float(np.mean([P[j, e1_idx[j]] for j in range(len(e1_idx))]))
            p_e2 = float(np.mean([P[j, e2_idx[j]] for j in range(len(e2_idx))]))
            e2_gt_e1 = float(np.mean([P[j, e2_idx[j]] > P[j, e1_idx[j]] for j in range(len(e1_idx))]))
            row[cname] = {"p_lit_e1": p_e1, "p_prag_e2": p_e2, "prag_gt_lit": e2_gt_e1}
        traj[str(l)] = row
        print(
            f"  [L{l:02d}] Sarcasm(Lit={row['sarcasm']['p_lit_e1']:.2f}, Prag={row['sarcasm']['p_prag_e2']:.2f}, P>L={row['sarcasm']['prag_gt_lit']:.2f}) | "
            f"MaskedIn(Lit={row['masked_internal']['p_lit_e1']:.2f}, Int={row['masked_internal']['p_prag_e2']:.2f}, I>O={row['masked_internal']['prag_gt_lit']:.2f}) | "
            f"MaskedOut(O>I={1.0-row['masked_outward']['prag_gt_lit']:.2f}) | Coex(E1={row['genuine_coexist']['p_lit_e1']:.2f}, E2={row['genuine_coexist']['p_prag_e2']:.2f})",
            flush=True,
        )

    # ==================== PART 2: L30 Unsupervised SAE Anatomy of Sarcasm vs Suppression vs Coexistence ====================
    print("\n================ PART 2: L30 Unsupervised SAE Modules (Sarcasm vs Masked vs Genuine Coexistence) ================", flush=True)
    sae_ckpt_path = "/mnt/sda/ubuntu/lkx/papers/paper_con5/experiments/exp25_sae_gqa_bridge/sae_qwen3b_L30.pt"
    # Wait up to 90s if Exp 25 is still finishing saving SAE, otherwise train quickly!
    for _ in range(18):
        if os.path.exists(sae_ckpt_path):
            break
        time.sleep(5)
    if os.path.exists(sae_ckpt_path):
        ck = torch.load(sae_ckpt_path, map_location=device, weights_only=False)
        sae = TopKSAE(H_tr_ml[FOCUS_LAYER].shape[1], d_sae=8192, k=32).to(device)
        sae.load_state_dict(ck["state_dict"])
        sae.eval()
        sae_mu, sae_rms, modules = ck["sae_mu"], ck["sae_rms"], ck["modules"]
        print(f"  Loaded shared L30 Unsupervised SAE from {sae_ckpt_path}", flush=True)
    else:
        from exp17_unsupervised_sae_modules import train_unsupervised_sae
        sae, sae_mu, sae_rms, _ = train_unsupervised_sae(H_tr_ml[FOCUS_LAYER], H_tr_ml[FOCUS_LAYER][:200], device=device, d_sae=4096, k=32, epochs=25)
        Z_tr_tmp, _ = sae.encode(torch.tensor((H_tr_ml[FOCUS_LAYER] - sae_mu) / sae_rms, dtype=torch.float32, device=device))
        Z_tr_tmp = Z_tr_tmp.detach().cpu().numpy()
        modules = {}
        for ki, e in enumerate(present):
            pos, neg = Z_tr_tmp[y_tr == ki], Z_tr_tmp[y_tr != ki]
            sc = (pos.mean(0) - neg.mean(0)) / np.sqrt(pos.var(0) + neg.var(0) + 1e-6)
            modules[e] = np.argsort(-sc)[:16].tolist()

    @torch.no_grad()
    def eval_sae_cond(H30):
        x = torch.tensor((H30 - sae_mu) / sae_rms, dtype=torch.float32, device=device)
        z, _ = sae.encode(x)
        Z = z.cpu().numpy()
        S = np.stack([Z[:, modules[e]].mean(axis=1) for e in present], axis=1)
        a1 = float(np.mean([S[j, e1_idx[j]] for j in range(len(e1_idx))]))
        a2 = float(np.mean([S[j, e2_idx[j]] for j in range(len(e2_idx))]))
        f1 = float(np.mean([S[j, e1_idx[j]] > 0 for j in range(len(e1_idx))]))
        f2 = float(np.mean([S[j, e2_idx[j]] > 0 for j in range(len(e2_idx))]))
        bf = float(np.mean([(S[j, e1_idx[j]] > 0) and (S[j, e2_idx[j]] > 0) for j in range(len(e1_idx))]))
        e2_gt_e1 = float(np.mean([S[j, e2_idx[j]] > S[j, e1_idx[j]] for j in range(len(e1_idx))]))
        return {"e1_lit_act": a1, "e2_prag_act": a2, "e1_fire": f1, "e2_fire": f2, "both_fire": bf, "sae_prag_gt_lit": e2_gt_e1}

    part2_sae = {}
    for cname, H30 in [
        ("1_sincere_literal", H_sinc[FOCUS_LAYER]),
        ("2_sarcasm_irony", H_sarc[FOCUS_LAYER]),
        ("3_masked_internal_q", H_mask_in[FOCUS_LAYER]),
        ("4_masked_outward_q", H_mask_ex[FOCUS_LAYER]),
        ("5_genuine_coexist", H_coex[FOCUS_LAYER]),
    ]:
        r = eval_sae_cond(H30)
        part2_sae[cname] = r
        print(
            f"  [SAE {cname:20s}] Lit_E1={r['e1_lit_act']:.2f} (fire={r['e1_fire']:.2f}) | "
            f"Prag_E2={r['e2_prag_act']:.2f} (fire={r['e2_fire']:.2f}) | BothFire={r['both_fire']:.2f} | Prag>Lit={r['sae_prag_gt_lit']:.2f}",
            flush=True,
        )

    # ==================== PART 3: Causal GQA Ablation & Causal LEACE-1D on Sarcasm & Suppression ====================
    print("\n================ PART 3: Causal GQA & LEACE-1D Interventions on Sarcasm & Masked Emotion ================", flush=True)
    pol_num = {"pos": 1.0, "neg": -1.0, "neu": 0.0}
    Z_val = np.array([[pol_num[ECM12_POLARITY[present[y]]]] for y in y_tr], dtype=np.float64)
    P_leace_1d, mu_leace = fit_leace_projector(H_tr_ml[FOCUS_LAYER], Z_val, eps=1e-4)

    def eval_behavioral(hlist=None, use_leace=False):
        hooks = make_ablation_hooks(model, hlist, head_dim) if hlist else []
        if use_leace:
            Pt = torch.tensor(P_leace_1d.T, dtype=torch.float32, device=device)
            mut = torch.tensor(mu_leace, dtype=torch.float32, device=device)
            def _lhk(_m, _inp, out):
                h = (out[0] if isinstance(out, tuple) else out).clone()
                x = h[:, -1, :].float()
                h[:, -1, :] = ((x - mut) @ Pt + mut).to(h.dtype)
                return (h,) + out[1:] if isinstance(out, tuple) else h
            hooks.append(model.model.layers[FOCUS_LAYER - 1].register_forward_hook(_lhk))
        try:
            _, l_sarc = extract_multi_layer([fmt_true(t) for t in sarc_txts], [FOCUS_LAYER])
            _, l_sinc = extract_multi_layer([fmt_true(t) for t in sinc_txts], [FOCUS_LAYER])
            _, l_min = extract_multi_layer([fmt_true(t) for t in mask_txts], [FOCUS_LAYER])
            _, l_mex = extract_multi_layer([fmt_expr(t) for t in mask_txts], [FOCUS_LAYER])
        finally:
            for h in hooks:
                h.remove()
        return {
            "sarcasm_prag_gt_lit": float(np.mean([l_sarc[j, e2_idx[j]] > l_sarc[j, e1_idx[j]] for j in range(len(e1_idx))])),
            "sarcasm_12way_prag_acc": float(np.mean(np.argmax(l_sarc, 1) == e2_idx)),
            "sarcasm_literal_reversion_12way": float(np.mean(np.argmax(l_sarc, 1) == e1_idx)),
            "sarcasm_margin_prag_minus_lit": float(np.mean([l_sarc[j, e2_idx[j]] - l_sarc[j, e1_idx[j]] for j in range(len(e1_idx))])),
            "sincere_lit_gt_prag": float(np.mean([l_sinc[j, e1_idx[j]] > l_sinc[j, e2_idx[j]] for j in range(len(e1_idx))])),
            "masked_int_gt_out": float(np.mean([l_min[j, e2_idx[j]] > l_min[j, e1_idx[j]] for j in range(len(e1_idx))])),
            "masked_out_gt_int": float(np.mean([l_mex[j, e1_idx[j]] > l_mex[j, e2_idx[j]] for j in range(len(e1_idx))])),
        }

    part3 = {}
    for aname, hl, ul in [
        ("1_intact", [], False),
        ("2_energy_matched_16h", energy_matched, False),
        ("3_GQA_L26_KV0_8h", gqa_heads(26, 0), False),
        ("4_GQA_L27_KV0_8h", gqa_heads(27, 0), False),
        ("5_GQA_L28_KV1_8h", gqa_heads(28, 1), False),
        ("6_top16_shared_splitA", top16_shared, False),
        ("7_causal_LEACE_1D_L30", [], True),
    ]:
        r = eval_behavioral(hl, ul)
        part3[aname] = r
        print(
            f"  [{aname:24s}] Sarc(Prag>Lit={r['sarcasm_prag_gt_lit']:.3f}, Margin={r['sarcasm_margin_prag_minus_lit']:+.2f}, LitRev={r['sarcasm_literal_reversion_12way']:.3f}) | "
            f"Sinc(L>P={r['sincere_lit_gt_prag']:.3f}) | MaskIn(I>O={r['masked_int_gt_out']:.3f}) | MaskOut(O>I={r['masked_out_gt_int']:.3f})",
            flush=True,
        )

    # ==================== PART 4: Sarcasm -> Sincere Causal Irony Inversion Patching ====================
    print("\n================ PART 4: Sarcasm -> Sincere Causal Irony Inversion Patching (All 36L + GQA L18..L32) ================", flush=True)
    enc_sarc = tok([fmt_true(t) for t in sarc_txts], padding=True, truncation=True, max_length=160, return_tensors="pt").to(device)
    enc_sinc = tok([fmt_true(t) for t in sinc_txts], padding=True, truncation=True, max_length=160, return_tensors="pt").to(device)

    @torch.no_grad()
    def get_irony_margin(enc):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg = model(**enc).logits[:, -1, emo_tids].float().cpu().numpy()
        return np.array([float(lg[j, e2_idx[j]] - lg[j, e1_idx[j]]) for j in range(len(e1_idx))])

    m_sarc = get_irony_margin(enc_sarc)
    m_sinc = get_irony_margin(enc_sinc)
    irony_swing = float(np.mean(m_sarc - m_sinc))
    print(f"  Clean Irony Margin (Prag-Lit): Sarcasm={np.mean(m_sarc):+.2f}, Sincere={np.mean(m_sinc):+.2f}, swing={irony_swing:+.2f}", flush=True)

    # Capture Sarcasm Attn, MLP (all 36L) and o_proj pre-input (L18..L32) at last token!
    cache_a, cache_m = {}, {}
    gqa_ls = list(range(18, 33))
    cache_op = {}
    chks = []
    for li in range(n_layers):
        blk = model.model.layers[li]
        def ma(idx):
            def _hk(_m, _inp, out):
                h = out[0] if isinstance(out, tuple) else out
                cache_a[idx] = h[:, -1, :].detach().cpu()
            return _hk
        def mm(idx):
            def _hk(_m, _inp, out):
                h = out[0] if isinstance(out, tuple) else out
                cache_m[idx] = h[:, -1, :].detach().cpu()
            return _hk
        chks.append(blk.self_attn.register_forward_hook(ma(li)))
        chks.append(blk.mlp.register_forward_hook(mm(li)))
    for li in gqa_ls:
        def mp(idx):
            def _hk(_m, inp):
                cache_op[idx] = inp[0][:, -1, :].detach().cpu()
            return _hk
        chks.append(model.model.layers[li].self_attn.o_proj.register_forward_pre_hook(mp(li)))
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        _ = model(**enc_sarc)
    for h in chks:
        h.remove()

    attn_inv, mlp_inv = {}, {}
    for li in range(n_layers):
        blk = model.model.layers[li]
        for mod, ct, store in [(blk.self_attn, cache_a[li], attn_inv), (blk.mlp, cache_m[li], mlp_inv)]:
            pv = ct.to(device)
            def _hk(_m, _inp, out, pv=pv):
                h = (out[0] if isinstance(out, tuple) else out).clone()
                h[:, -1, :] = pv.to(h.dtype)
                return (h,) + out[1:] if isinstance(out, tuple) else h
            hd = mod.register_forward_hook(_hk)
            try:
                mp_v = get_irony_margin(enc_sinc)
            finally:
                hd.remove()
            store[str(li)] = float(np.mean(mp_v - m_sinc) / (irony_swing + 1e-8))
        if li % 4 == 0 or (20 <= li <= 33):
            print(f"    L{li:02d}: AttnIronyFlip={attn_inv[str(li)]:+.3f} | MlpIronyFlip={mlp_inv[str(li)]:+.3f}", flush=True)

    gqa_irony = {}
    for li in gqa_ls:
        for kv_g in range(n_kv):
            hs_i, he_i = kv_g * gqa_sz * head_dim, (kv_g + 1) * gqa_sz * head_dim
            pv = cache_op[li][:, hs_i:he_i].to(device)
            def _pre(_m, inp, pv=pv, a=hs_i, b=he_i):
                x = inp[0].clone()
                x[:, -1, a:b] = pv.to(x.dtype)
                return (x,)
            hd = model.model.layers[li].self_attn.o_proj.register_forward_pre_hook(_pre)
            try:
                mp_v = get_irony_margin(enc_sinc)
            finally:
                hd.remove()
            gqa_irony[f"L{li}_KV{kv_g}"] = float(np.mean(mp_v - m_sinc) / (irony_swing + 1e-8))
    top10_irony = sorted(gqa_irony.items(), key=lambda kv: kv[1], reverse=True)[:10]
    print("  Top-10 GQA KV-Groups for Sarcasm Irony Inversion:", [(k, round(v, 3)) for k, v in top10_irony], flush=True)

    out = {
        "model_id": model_id, "elapsed_sec": time.time() - t0,
        "part1_layer_trajectory": traj,
        "part2_l30_sae_anatomy": part2_sae,
        "part3_causal_interventions": part3,
        "part4_irony_patching": {
            "clean_sarc_margin": float(np.mean(m_sarc)),
            "clean_sinc_margin": float(np.mean(m_sinc)),
            "irony_swing": irony_swing,
            "attn_flip": attn_inv,
            "mlp_flip": mlp_inv,
            "gqa_flips": gqa_irony,
            "top10_gqa": top10_irony,
        },
    }
    out_path = os.path.join(out_dir, "exp26_pragmatic_irony_results.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved Exp 26 results to {out_path} in {out['elapsed_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
