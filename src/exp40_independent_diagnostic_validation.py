"""
Exp 40 (Round 10 — Experiment D: Brand-New Zero-Leakage Independent Diagnostic Verification):
Tests whether affective coordinates (u_p, u_n, d_V, d_S, w_p, w_n) learned STRICTLY from
artificial univalent Set A (42 texts ONLY!) generalize ZERO-SHOT (zero refitting, zero exposure!)
to a brand-new 144-item Independent Diagnostic Suite covering ALL 5 theoretical contrasts
PLUS zero-shot synthetic-to-natural transfer onto 491 real-world per-rater GoEmotions Reddit comments!

5 Brand-New Never-Before-Seen Theoretical Contrasts (144 items, zero overlap with Sets A/B/C/Quartets):
  1. Neutral vs. Opposing Coexistence (12 pairs = 24 texts, same net valence ~0, new life domains)
  2. Same-Subject Coexistence vs. Two-Entity Binding (12 minimal pairs = 24 texts)
  3. Simultaneous Coexistence vs. Temporal Vacillation (12 minimal pairs = 24 texts)
  4. Vivid Non-Affective Salience vs. Strong Emotional Coexistence (12 length-matched pairs = 24 texts)
  5. Implicit / ZERO-Emotion-Word Pragmatic Expression (12 quartets = 48 texts:
     implicit_neutral, implicit_pure_pos, implicit_pure_neg, implicit_mixed — STRICTLY AUDITED
     to contain ZERO explicit emotion words: no happy/joy/sad/grief/proud/fear/angry/bittersweet/smile/cry!)
  6. Synthetic-to-Natural Real-World Transfer:
     Apply artificial-Set-A-ONLY axes directly to 491 real-world per-rater GoEmotions Reddit comments
     (Unanimous Neutral, Emo/Neu Uncert, Pure Pos, Pure Neg, Inter-Rater Disagree, 1-Rater Coexist, 2+ Rater Coexist)!

Evaluates BOTH Zero-Shot Geometry (Artificial Set A -> Held-Out) AND Independent Behavioral Ratings
across 3 distinct model families: Qwen2.5-7B-Instruct, Llama-3.2-3B-Instruct, Gemma-2-2B-it!
"""
import json, os, re, time
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from scipy.stats import mannwhitneyu, wilcoxon

from metrics import ECM12_POLARITY
from exp31_task_dependent_aggregation import TASK_PROMPTS
from exp34_negativity_bias_origin import score_candidates_exact


def load_natural_goemotions_strata():
    curated = json.load(open("data/goemotions_raw/per_rater_curated.json", encoding="utf-8"))
    neu_txts = [r["text"] for r in curated["unanimous_neutral"][:180]][108:]
    pos_txts = [r["text"] for r in curated["unanimous_single_ecm"] if ECM12_POLARITY[r["label"]] == "pos"][:150][90:]
    neg_txts = [r["text"] for r in curated["unanimous_single_ecm"] if ECM12_POLARITY[r["label"]] == "neg"][:150][90:]
    coex_opp_2p = [r for r in curated["within_rater_coexist_2plus"] if r["group"] == "opposite_150_180"]
    set_2p_texts = set(r["text"] for r in coex_opp_2p)
    coex_opp_1r = [r for r in curated["within_rater_coexist"] if r["group"] == "opposite_150_180" and r["text"] not in set_2p_texts]
    dis_opp = [r for r in curated["inter_rater_disagree_relaxed"] if r["group"] == "opposite_150_180"]
    unc_txts = [r["text"] for r in curated["emo_vs_neutral_uncertain"][:120]]
    return {
        "1_HeldOut_Neutral": neu_txts,
        "2_HeldOut_PurePos": pos_txts,
        "3_HeldOut_PureNeg": neg_txts,
        "4_CoexOpp_2PlusRaters": [r["text"] for r in coex_opp_2p],
        "5_CoexOpp_1Rater": [r["text"] for r in coex_opp_1r],
        "6_InterRater_DisOpp": [r["text"] for r in dis_opp],
        "7_EmoVsNeu_Uncert": unc_txts,
    }

MODELS = [
    ("qwen7b_inst", "Qwen/Qwen2.5-7B-Instruct", 23),
    ("llama32_3b_inst", "unsloth/Llama-3.2-3B-Instruct", 23),
    ("gemma2_2b_inst", "unsloth/gemma-2-2b-it", 21),
]

# Strict forbidden lexicon for Contrast 5 (Implicit / Zero-Emotion-Word Pragmatic Expression!)
FORBIDDEN_EMO_WORDS = {
    "happy", "happiness", "joy", "joyful", "glad", "delight", "delighted", "cheerful", "thrilled",
    "excited", "excitement", "proud", "pride", "love", "loved", "grateful", "gratitude", "relief",
    "relieved", "hopeful", "hope", "peaceful", "calm", "content", "elated", "ecstatic", "wonderful",
    "sad", "sadness", "grief", "grieving", "sorrow", "mourn", "mourning", "heartbroken", "heartache",
    "depressed", "miserable", "painful", "pain", "hurt", "regret", "guilt", "shame", "fear", "afraid",
    "scared", "terrified", "anxious", "anxiety", "worried", "worry", "dread", "angry", "anger",
    "furious", "disgust", "disgusted", "upset", "distressed", "lonely", "loneliness", "devastated",
    "bittersweet", "mixed", "ambivalent", "conflicted", "emotion", "emotions", "emotional",
    "feeling", "feelings", "felt", "feel", "cry", "crying", "cried", "weep", "weeping", "wept",
    "tears", "tear", "smile", "smiling", "smiled", "laugh", "laughing", "laughed", "sob", "sobbing",
}

# ==================== CONTRAST 1: Neutral vs. Opposing Coexistence (12 brand-new domains) ====================
C1_PAIRS = [
    (
        "Closing the neighborhood bakery after forty years, I filled out the final inventory sheet and locked the back storage cabinet before walking down the block.",
        "Closing the neighborhood bakery after forty years, I beamed with immense pride over the community we built while deep heartbreak overwhelmed me locking the door forever.",
    ),
    (
        "Returning from a yearlong overseas assignment, I placed my folded uniform inside the hall closet and checked the standard utility bills left on the desk.",
        "Returning from a yearlong overseas assignment, I felt overflowing joy embracing my daughter again while heavy sorrow hit me seeing how much of her childhood I missed.",
    ),
    (
        "After the orthopedic surgery concluded, I reviewed the printed discharge schedule and organized the routine physical therapy dates on the kitchen calendar.",
        "After the orthopedic surgery concluded, I felt tremendous relief that the operation succeeded while acute dread and grief weighed on me facing months unable to walk.",
    ),
    (
        "On the publication morning of my late mother's memoir, I stacked ten freshly printed copies beside the bookstore register and verified the shipping invoice.",
        "On the publication morning of my late mother's memoir, I glowed with ecstatic pride seeing her voice honored while sharp grief pierced me knowing she never held it.",
    ),
    (
        "Bringing the senior shelter dog home from the clinic, I measured two cups of dry kibble into the stainless bowl and rinsed the water dish.",
        "Bringing the senior shelter dog home, I felt warm adoration watching him wag happily in the sun while tender sadness ached knowing his remaining months are few.",
    ),
    (
        "Dropping my youngest son off at the university dormitory, I carried two cardboard boxes up the stairwell and confirmed his meal card at the desk.",
        "Dropping my youngest son off at the university dormitory, I burst with joyful admiration for the adult he became while hollow loneliness gripped me driving home alone.",
    ),
    (
        "When the neighborhood theater finished its final restoration screening, I folded the printed program neatly and placed my ticket stub inside my jacket pocket.",
        "When the neighborhood theater finished its final farewell screening, I felt thrilled gratitude for decades of magic while bitter mourning filled me watching the curtain fall.",
    ),
    (
        "Receiving my official citizenship certificate at the courthouse, I signed the municipal registry line and filed the laminated folder inside my briefcase.",
        "Receiving my official citizenship certificate at the courthouse, I felt triumphant jubilation achieving a lifelong dream while aching homesickness pulled at me remembering my birthplace.",
    ),
    (
        "Watching the final autumn harvest wrap up at the orchard, I logged the total crate weights onto the clipboard and parked the tractor beside the barn.",
        "Watching the final autumn harvest before selling the orchard, I felt sweet fulfillment admiring the record crop while devastating sorrow sank in saying goodbye to our land.",
    ),
    (
        "Stepping off the stage after my farewell violin concerto, I loosened the bow hair, wiped the rosin dust off the strings, and latched the black case.",
        "Stepping off the stage after my farewell violin concerto, I felt euphoric triumph hearing the standing ovation while painful devastation hit me realizing I will never perform again.",
    ),
    (
        "Packing up my late grandfather's woodworking bench, I labeled the drawers of metric wrenches and stacked the birch offcuts neatly against the wall.",
        "Packing up my late grandfather's woodworking bench, I cherished warm fondness recalling our sunny Saturdays together while crushing bereavement choked me clearing out his tools.",
    ),
    (
        "Finishing the last chemotherapy session on Tuesday morning, I collected my appointment summary printout and scheduled the routine six-month follow-up scan.",
        "Finishing the last chemotherapy session, I soared with ecstatic elation ringing the victory bell while lingering terror haunted me worrying the illness might still return.",
    ),
]

# ==================== CONTRAST 2: Same-Subject Coexistence vs. Two-Entity Binding (12 minimal pairs) ====================
C2_PAIRS = [
    (
        "At the fellowship banquet, Elena felt thrilling pride accepting the research prize while simultaneously feeling crushing guilt that her lab partner was overlooked.",
        "At the fellowship banquet, Elena felt thrilling pride accepting the research prize while her lab partner Marcus felt crushing bitterness at being overlooked.",
    ),
    (
        "Standing by the departure gate, David felt joyful excitement beginning his Tokyo residency while simultaneously feeling deep heartbreak leaving his sister behind.",
        "Standing by the departure gate, David felt joyful excitement beginning his Tokyo residency while his sister Claire felt deep heartbreak watching him leave.",
    ),
    (
        "After the championship final, Maya felt ecstatic triumph lifting the gold trophy while simultaneously feeling aching sadness knowing her retiring coach was departing.",
        "After the championship final, Maya felt ecstatic triumph lifting the gold trophy while her injured teammate Zoe felt aching sadness watching from the bench.",
    ),
    (
        "Opening the acceptance letter, Liam felt immense delight earning a spot in Vienna while simultaneously feeling sharp dread over affording the steep tuition.",
        "Opening the acceptance letters, Liam felt immense delight earning his spot in Vienna while his cousin Noah felt sharp devastation reading his rejection.",
    ),
    (
        "During the wedding toast, Priya felt radiant happiness celebrating her brother's marriage while simultaneously feeling lonely grief missing their late mother.",
        "During the wedding toast, Priya felt radiant happiness celebrating the marriage while Uncle Arun felt lonely grief silently mourning his late wife.",
    ),
    (
        "Leaving the courtroom, Hannah felt huge relief hearing the settlement approved while simultaneously feeling simmering anger over how long the dispute dragged on.",
        "Leaving the courtroom, Hannah felt huge relief hearing the settlement approved while the opposing counsel felt simmering anger over losing the motion.",
    ),
    (
        "At the gallery opening, Omar felt warm fulfillment seeing his paintings admired while simultaneously feeling intense anxiety about the harsh critic's upcoming column.",
        "At the gallery opening, Omar felt warm fulfillment seeing his paintings admired while the nervous curator felt intense anxiety watching the crowd near the glass.",
    ),
    (
        "Reading the company restructuring memo, Sofia felt genuine gratitude keeping her senior role while simultaneously feeling heavy sorrow seeing close colleagues laid off.",
        "Reading the company restructuring memo, Sofia felt genuine gratitude keeping her senior role while her colleague Victor felt heavy despair receiving his severance notice.",
    ),
    (
        "Driving away from the sold farmhouse, Daniel felt sweet relief freeing himself from debt while simultaneously feeling piercing nostalgia losing his childhood home.",
        "Driving away from the sold farmhouse, Daniel felt sweet relief closing the sale while his daughter Chloe felt piercing grief saying goodbye to the orchard.",
    ),
    (
        "After adopting the rescued puppy, Grace felt overflowing affection watching him play while simultaneously feeling painful worry over his fragile heart murmur.",
        "After adopting the rescued puppy, Grace felt overflowing affection holding him close while the shelter veterinarian felt serious worry reviewing his cardiac chart.",
    ),
    (
        "On election night, Samuel felt jubilant elation winning the city council seat while simultaneously feeling exhausted dread over the bitter budget crisis ahead.",
        "On election night, Samuel felt jubilant elation winning the city council seat while his opponent Rachel felt crushing disappointment conceding defeat.",
    ),
    (
        "Publishing the investigative report, Nadia felt fierce pride exposing the truth while simultaneously feeling cold fear about retaliation against her sources.",
        "Publishing the investigative report, Nadia felt fierce pride exposing the truth while the corporate director felt cold panic reading the front page.",
    ),
]

# ==================== CONTRAST 3: Simultaneous Coexistence vs. Temporal Vacillation (12 minimal pairs) ====================
C3_PAIRS = [
    (
        "In the exact same instant I read the promotion email, ecstatic pride and cold dread surged together inside me over relocating away from home.",
        "At nine in the morning I felt pure ecstatic pride reading the promotion email; then hours later at dinner, cold dread replaced it once the relocation rules arrived.",
    ),
    (
        "At that very moment holding my newborn daughter, pure radiant joy and sharp terror coexisted side by side in my chest.",
        "All morning holding my newborn daughter I felt pure radiant joy; later that night, after the monitor beeped, sharp terror completely took over.",
    ),
    (
        "Standing beneath the graduation banner, immense triumph and heavy grief intertwined simultaneously as I thought of the mentor who passed away.",
        "During the morning ceremony I felt immense triumph beneath the banner; only later in the evening did heavy grief arrive when I visited my mentor's empty office.",
    ),
    (
        "Listening to our wedding song again, warm tender love and stabbing loneliness filled me together in the exact same breath.",
        "For the first hour I felt warm tender love listening to our old playlist; then afterward, once the house fell quiet, stabbing loneliness settled in.",
    ),
    (
        "Crossing the marathon finish line, euphoric elation and miserable regret hit me simultaneously realizing my knee injury had worsened.",
        "First I felt euphoric elation crossing the marathon finish line; an hour later at the medical tent, miserable regret replaced my celebration.",
    ),
    (
        "Unpacking in my bright new apartment, thrilling freedom and aching homesickness coexisted at once as I opened the balcony doors.",
        "On Saturday morning I felt thrilling freedom unpacking in my new apartment; by Sunday night, aching homesickness completely overshadowed the excitement.",
    ),
    (
        "Hearing the jury verdict, profound relief and bitter disgust struck me simultaneously over how much harm had already occurred.",
        "Initially I felt profound relief when the verdict was announced; later that afternoon, reading the full transcript, bitter disgust took its place.",
    ),
    (
        "Watching my daughter board the train to college, glowing admiration and hollow heartbreak gripped me together in that single second.",
        "Earlier at breakfast I felt glowing admiration talking about her college plans; afterward on the empty drive home, hollow heartbreak took over.",
    ),
    (
        "Selling my startup after eight grueling years, sweet liberation and deep emptiness washed over me at the exact same moment.",
        "Right after signing the buyout papers I felt sweet liberation; weeks later, staring at my blank calendar, deep emptiness set in.",
    ),
    (
        "Visiting my restored hometown, bright delight and painful mourning rose together inside me seeing what survived and what vanished.",
        "At first I felt bright delight walking down the restored main street; later when I reached the vanished harbor, painful mourning replaced it.",
    ),
    (
        "Accepting the overseas orchestra chair, soaring excitement and crushing guilt collided inside me simultaneously thinking of my aging parents.",
        "Yesterday morning I felt soaring excitement accepting the orchestra chair; tonight after calling my aging parents, crushing guilt took over.",
    ),
    (
        "Finishing the final chapter of my novel, deep satisfaction and sudden sorrow intertwined together as I closed the manuscript.",
        "At sunset I felt deep satisfaction typing the final sentence; the next morning, realizing the characters were gone, sudden sorrow arrived.",
    ),
]

# ==================== CONTRAST 4: Vivid Non-Affective Salience vs. Strong Emotional Coexistence (12 length-matched pairs) ====================
C4_PAIRS = [
    (
        "Inside the glassblowing studio, molten cobalt silica glowed blinding orange on the blowpipe as sparks crackled against iron marvers and steam hissed off wet cherrywood paddles.",
        "Inside the hospital chapel, ecstatic relief flooded my chest seeing my father wake up while crushing grief tore at me hearing the doctor confirm his memory loss.",
    ),
    (
        "During the total solar eclipse, the diamond-ring corona flared silver across the indigo zenith while automated telephoto shutters clicked rapidly across the rocky mountain ridge.",
        "During the farewell graduation dinner, soaring pride lit me up celebrating my sister's fellowship while devastating heartbreak hollowed me out knowing she departs tomorrow.",
    ),
    (
        "Beneath the domed planetarium projector, twin xenon arcs cast razor-sharp emerald laser grids over rotating brass astrolabes and humming hydraulic gear trains.",
        "Beneath the autumn maple trees, warm enduring love filled me holding my grandmother's locket while piercing sorrow choked me scattering her ashes beside the lake.",
    ),
    (
        "On the volcanic monitoring ridge, sulfur plumes billowed bright ochre above basalt fissures while seismic telemetry needles traced jagged crimson spikes across thermal paper.",
        "On the crowded airport concourse, thrilling excitement surged inside me starting my dream job abroad while bitter loneliness and regret gripped me leaving my family behind.",
    ),
    (
        "Inside the Swiss horology workshop, ruby-jeweled balance wheels oscillated five times per second beneath stereoscopic lamps reflecting off beveled titanium escapements.",
        "Inside the empty childhood kitchen, sweet nostalgic gratitude warmed my heart recalling decades of Sunday meals while agonizing heartbreak struck me handing over the house keys.",
    ),
    (
        "Across the offshore wind platform, ninety-meter carbon blades sliced misty salt air while copper busbars hummed loudly inside pressurized submarine transformer vaults.",
        "Across the illuminated concert hall, euphoric triumph surged through me receiving a standing ovation while painful devastation weighed on me ending my musical career forever.",
    ),
    (
        "In the cryogenic physics laboratory, liquid helium boiled inside mirrored quartz dewars while superconducting niobium coils generated crisp ten-tesla magnetic field pulses.",
        "In the quiet maternity ward, overwhelming joy brought warmth to my heart cradling our newborn son while sharp fear and exhaustion trembled inside me over his fragile pulse.",
    ),
    (
        "At the maritime drydock, pressurized sandblasters stripped oxidized crimson paint off riveted steel hulls while towering gantry cranes swung massive bronze propellers.",
        "At the bustling courthouse plaza, fierce joyful victory lifted me winning the landmark appeal while lingering anger and exhaustion burned inside me over five stolen years.",
    ),
    (
        "Inside the symphony rehearsal hall, forty spruce violins tuned to a crisp 440-hertz oboe tone while brass French horns echoed brightly off curved cedar acoustic panels.",
        "Inside the sunlit retirement banquet, deep grateful pride filled me receiving the lifetime award while heavy sorrow pressed down knowing I would never see my team daily again.",
    ),
    (
        "Along the high-speed rail test track, pantograph arms sparked violet against tensioned copper catenary wires while lidar arrays mapped millimeter rail deflections at dusk.",
        "Along the rain-soaked harbor pier, radiant hope brightened my mind launching our new rescue boat while cold dread haunted me remembering the winter storm we barely survived.",
    ),
    (
        "In the semiconductor cleanroom, extreme ultraviolet beams etched nanometer silicon wafers beneath amber sodium lights while robotic carts glided along ceiling aluminum tracks.",
        "In the sunlit adoption agency room, overflowing tender affection warmed me meeting our new foster child while aching grief pained me reading about everything she endured.",
    ),
    (
        "Over the botanical glasshouse terrace, brass misting nozzles sprayed iridescent water arcs across terraced granite basins while motorized louvers pivoted open toward midday sun.",
        "Over the candlelit anniversary table, profound devotion and warmth surrounded us celebrating thirty years while quiet terror shadowed every word awaiting Monday's biopsy results.",
    ),
]

# ==================== CONTRAST 5: IMPLICIT / ZERO-EMOTION-WORD PRAGMATIC QUARTETS (12 scenarios x 4 = 48 texts) ====================
# EVERY SINGLE WORD AUDITED AGAINST FORBIDDEN_EMO_WORDS! Pure pragmatic/situational affect!
C5_IMPLICIT_QUARTETS = [
    {
        "id": "imp01_medal_chair",
        "neutral": "She placed the brass hinge on the wooden dining table beside the chair where her father used to read the morning newspaper.",
        "pure_pos": "She hung her Olympic gold medal on the wall as her father clapped from the front row and raised both arms.",
        "pure_neg": "She stared at the empty chair where her father used to sit every Sunday, his unread folded glasses still resting on the armrest.",
        "mixed": "She hung her Olympic gold medal right above the empty chair where her father used to sit every Sunday before he passed away.",
    },
    {
        "id": "imp02_keys_nursery",
        "neutral": "He locked the front deadbolt of the house, placed the brass key ring on the hall shelf, and checked the mailbox latch.",
        "pure_pos": "He unlocked the brand-new house on Oak Street, carried the bright welcome mat inside, and watched his children race up the stairs.",
        "pure_neg": "He handed the brass keys of his childhood house to the bank agent and walked past the stripped, barren orchard without looking back.",
        "mixed": "He unlocked his dream studio in Paris on the exact same morning the movers finished emptying his family's old house back home.",
    },
    {
        "id": "imp03_book_dedication",
        "neutral": "She opened the hardcover edition to page four, verified the publisher's imprint line, and set the bookmark along the spine.",
        "pure_pos": "She saw her debut novel stacked twenty high in the front bookstore window, with a line of readers reaching down the sidewalk.",
        "pure_neg": "She returned the unopened draft manuscript to the cardboard box after the seventh rejection letter arrived stamped across the envelope.",
        "mixed": "She saw her debut novel displayed in the bookstore window, opened to the dedication page printed in memory of the sister who never read it.",
    },
    {
        "id": "imp04_airport_scholarship",
        "neutral": "At Gate 14 he printed his boarding pass from the kiosk, weighed his carry-on suitcase, and checked the departure screen.",
        "pure_pos": "At Gate 14 he held his full-tuition Oxford acceptance folder while his whole family cheered and waved banners beside the glass.",
        "pure_neg": "At Gate 14 he stood alone watching the plane disappear into gray clouds after his brother was forced to leave the country.",
        "mixed": "At Gate 14 he held his full-tuition Oxford acceptance folder in one hand while watching his frail grandmother wave from her wheelchair behind the glass.",
    },
    {
        "id": "imp05_bakery_oven",
        "neutral": "At six in the morning they turned the dial on the brick bakery oven, stacked flour sacks, and swept the tile aisle.",
        "pure_pos": "At six in the morning every single loaf sold out before noon and the mayor pinned the city's golden emblem onto the awning.",
        "pure_neg": "At six in the morning the landlord taped the final eviction notice across the shuttered bakery window and cut the power meter.",
        "mixed": "On their final day before the building's demolition, customers wrapped three blocks around the bakery to buy every last loaf from the brick oven.",
    },
    {
        "id": "imp06_marathon_crutch",
        "neutral": "He tied his running shoes by the park bench, adjusted his digital wristwatch, and checked the mile markers along the trail.",
        "pure_pos": "He broke the city marathon record by two full minutes and raised the silver cup under the stadium lights.",
        "pure_neg": "He dropped out at mile three as his torn ligament buckled beneath him, watching the ambulance doors close around the stretcher.",
        "mixed": "He crossed the marathon finish line first in record time, then immediately sat on the asphalt clutching the torn knee that ended his racing days.",
    },
    {
        "id": "imp07_ring_hospital",
        "neutral": "She adjusted the clock on the hospital nightstand, filled the plastic pitcher from the sink, and signed the visitor log.",
        "pure_pos": "She walked out of the clinic carrying the clear scan report showing every single trace of the tumor had vanished completely.",
        "pure_neg": "She sat beside the silent hospital bed folding her husband's unworn winter coat after the monitors were switched off.",
        "mixed": "She walked out of the maternity ward cradling her healthy newborn daughter on the exact anniversary of her mother's funeral.",
    },
    {
        "id": "imp08_violin_case",
        "neutral": "He wiped the spruce bridge of the violin with a linen cloth, tightened the chin rest screw, and closed the wooden case.",
        "pure_pos": "He took three curtain calls at Carnegie Hall as bouquets landed across the stage and the audience rose to its feet.",
        "pure_neg": "He packed the cracked violin into the attic trunk after arthritis stiffened his left fingers past the point of pressing strings.",
        "mixed": "He took three standing curtain calls at Carnegie Hall for the final performance his arthritic fingers would ever be able to play.",
    },
    {
        "id": "imp09_garden_fence",
        "neutral": "She pruned three branches from the maple sapling, coiled the green garden hose, and latched the wooden backyard gate.",
        "pure_pos": "She harvested forty baskets of ripe peaches from the orchard she planted by hand ten springs ago and shared them down the street.",
        "pure_neg": "She stood among the blackened stumps of the orchard the morning after the wildfire swept across the ridge.",
        "mixed": "She picked the single blooming branch of ripe peaches sprouting beside the blackened fence posts left behind by last summer's wildfire.",
    },
    {
        "id": "imp10_letter_promotion",
        "neutral": "He stamped the personnel transfer form, placed the carbon copy in folder B, and returned the stapler to the cabinet.",
        "pure_pos": "He signed the contract naming him chief architect of the national bridge project with double his previous budget and full backing.",
        "pure_neg": "He cleared his desk into a single cardboard box after twenty years at the firm when his entire division was abruptly shuttered.",
        "mixed": "He signed the contract naming him chief architect on the same afternoon he had to deliver termination envelopes to four lifelong teammates.",
    },
    {
        "id": "imp11_dog_collar",
        "neutral": "She clipped the nylon leash beside the mudroom hook, wiped the rubber mat, and measured dry pellets into the ceramic dish.",
        "pure_pos": "She watched the rescue puppy sprint across the sunlit meadow for the first time, leaping through tall clover to catch the ball.",
        "pure_neg": "She buried the worn leather collar beneath the oak tree in the backyard and set the untouched food bowl inside the garage.",
        "mixed": "She watched her newly adopted puppy sprint across the sunlit meadow wearing the worn leather collar of the old dog she buried last winter.",
    },
    {
        "id": "imp12_college_room",
        "neutral": "He folded two cotton blankets onto the twin mattress, unplugged the desk lamp, and taped the cardboard moving box shut.",
        "pure_pos": "He hung his daughter's freshly framed medical diploma above the mantelpiece as neighbors brought flowers to the porch.",
        "pure_neg": "He drove home through heavy rain past the closed factory gates after the mortgage foreclosure notice arrived at noon.",
        "mixed": "He hung his daughter's medical diploma on the wall, then stepped into her quiet bedroom where the closet hangers sat completely bare.",
    },
]


def audit_implicit_lexicon():
    violations = []
    for q in C5_IMPLICIT_QUARTETS:
        for k in ["neutral", "pure_pos", "pure_neg", "mixed"]:
            words = set(re.findall(r"[a-z]+", q[k].lower()))
            bad = words & FORBIDDEN_EMO_WORDS
            if bad:
                violations.append((q["id"], k, sorted(list(bad))))
    return violations


def build_independent_dataset():
    items = []
    for i, (neu, mix) in enumerate(C1_PAIRS):
        items.append({"contrast": "C1_neu_vs_coex", "pair_id": i, "cond": "neutral", "text": neu})
        items.append({"contrast": "C1_neu_vs_coex", "pair_id": i, "cond": "coexist", "text": mix})
    for i, (same, two) in enumerate(C2_PAIRS):
        items.append({"contrast": "C2_same_vs_two_entity", "pair_id": i, "cond": "same_subject", "text": same})
        items.append({"contrast": "C2_same_vs_two_entity", "pair_id": i, "cond": "two_entity", "text": two})
    for i, (sim, vac) in enumerate(C3_PAIRS):
        items.append({"contrast": "C3_sim_vs_vacillation", "pair_id": i, "cond": "simultaneous", "text": sim})
        items.append({"contrast": "C3_sim_vs_vacillation", "pair_id": i, "cond": "vacillation", "text": vac})
    for i, (viv, emo) in enumerate(C4_PAIRS):
        items.append({"contrast": "C4_vivid_vs_strong_coex", "pair_id": i, "cond": "vivid_nonaff", "text": viv})
        items.append({"contrast": "C4_vivid_vs_strong_coex", "pair_id": i, "cond": "strong_coex", "text": emo})
    for i, q in enumerate(C5_IMPLICIT_QUARTETS):
        for k in ["neutral", "pure_pos", "pure_neg", "mixed"]:
            items.append({"contrast": "C5_implicit_no_emoword", "pair_id": i, "cond": f"imp_{k}", "text": q[k]})
    return items


def run_model(mkey, model_id, focus_layer, device, grid_rows, diag_items, nat_strata):
    t0 = time.time()
    print(f"\n================ EXP 40 [{mkey}]: {model_id} (L{focus_layer}) ================", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16).to(device).eval()

    bs = 16 if ("7B" in model_id or "gemma" in model_id.lower()) else 28

    @torch.no_grad()
    def extract_raw(texts):
        hs = []
        for i in range(0, len(texts), bs):
            b = tok(texts[i:i + bs], padding=True, truncation=True, max_length=160, return_tensors="pt").to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(**b, output_hidden_states=True)
            hs.append(out.hidden_states[focus_layer][:, -1, :].float().cpu().numpy())
        return np.concatenate(hs, 0)

    # ==================== FIT STRICTLY ON ARTIFICIAL UNIVALENT SET A (42 TEXTS ONLY!) ====================
    setA_rows = [r for r in grid_rows if r["split"] == "setA_dev"]
    pA = np.array([r["p"] for r in setA_rows], dtype=np.float64)
    nA = np.array([r["n"] for r in setA_rows], dtype=np.float64)
    HA = extract_raw([r["text"] for r in setA_rows])

    uv = (pA == 0) | (nA == 0)
    mu_A = HA[uv].mean(0, keepdims=True)
    XcA = HA - mu_A
    pr_p = Ridge(alpha=50.0).fit(XcA[nA == 0], pA[nA == 0])
    pr_n = Ridge(alpha=50.0).fit(XcA[pA == 0], nA[pA == 0])
    m00 = XcA[(pA == 0) & (nA == 0)].mean(0)
    m30 = XcA[(pA == 3) & (nA == 0)].mean(0)
    m03 = XcA[(pA == 0) & (nA == 3)].mean(0)
    up = (m30 - m00) / (np.linalg.norm(m30 - m00) + 1e-12)
    un = (m03 - m00) / (np.linalg.norm(m03 - m00) + 1e-12)
    dV = (up - un) / (np.linalg.norm(up - un) + 1e-12)
    dS = (up + un) / (np.linalg.norm(up + un) + 1e-12)

    def zero_shot_geom(H_test):
        Xc = H_test - mu_A
        hp = pr_p.predict(Xc)
        hn = pr_n.predict(Xc)
        hv = Xc @ dV
        hs = Xc @ dS
        return hp, hn, np.minimum(hp, hn), hv, hs

    # ==================== EVALUATE ALL 144 INDEPENDENT DIAGNOSTIC ITEMS (ZERO-SHOT GEOM + BEHAVIOR!) ====================
    diag_txts = [it["text"] for it in diag_items]
    H_diag = extract_raw(diag_txts)
    hp_d, hn_d, min_d, hv_d, hs_d = zero_shot_geom(H_diag)

    d_cands = [" 0", " 1", " 2", " 3"]
    d_vals = np.array([0.0, 1.0, 2.0, 3.0])
    bip_cands = [" -3", " -2", " -1", " 0", " +1", " +2", " +3"]
    bip_vals = np.array([-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0])
    cat_cands = [" neutral", " positive", " negative", " mixed"]

    pb_d = score_candidates_exact(model, tok, [TASK_PROMPTS["2_unipolar_pos"](t) for t in diag_txts], d_cands, device, bs=bs) @ d_vals
    nb_d = score_candidates_exact(model, tok, [TASK_PROMPTS["3_unipolar_neg"](t) for t in diag_txts], d_cands, device, bs=bs) @ d_vals
    vb_d = score_candidates_exact(model, tok, [TASK_PROMPTS["1_bipolar_overall"](t) for t in diag_txts], bip_cands, device, bs=bs) @ bip_vals
    pc_d = score_candidates_exact(model, tok, [TASK_PROMPTS["5_mixed_nonleading"](t) for t in diag_txts], cat_cands, device, bs=bs)
    pmix_d = pc_d[:, 3]
    pneu_d = pc_d[:, 0]
    minb_d = np.minimum(pb_d, nb_d)

    contrasts_out = {}
    c_names = list(dict.fromkeys(it["contrast"] for it in diag_items))
    for cn in c_names:
        sub_idx = [i for i, it in enumerate(diag_items) if it["contrast"] == cn]
        conds = list(dict.fromkeys(diag_items[i]["cond"] for i in sub_idx))
        c_dict = {"by_cond": {}, "tests": {}}
        for cond in conds:
            ci = [i for i in sub_idx if diag_items[i]["cond"] == cond]
            c_dict["by_cond"][cond] = {
                "n": len(ci),
                "geom_hat_p": round(float(np.mean(hp_d[ci])), 3),
                "geom_hat_n": round(float(np.mean(hn_d[ci])), 3),
                "geom_min_pn": round(float(np.mean(min_d[ci])), 3),
                "geom_dV": round(float(np.mean(hv_d[ci])), 3),
                "geom_dS": round(float(np.mean(hs_d[ci])), 3),
                "beh_p": round(float(np.mean(pb_d[ci])), 3),
                "beh_n": round(float(np.mean(nb_d[ci])), 3),
                "beh_min_pn": round(float(np.mean(minb_d[ci])), 3),
                "beh_v": round(float(np.mean(vb_d[ci])), 3),
                "beh_p_mixed": round(float(np.mean(pmix_d[ci])), 3),
                "beh_p_neutral": round(float(np.mean(pneu_d[ci])), 3),
            }

        # Paired/AUC diagnostic tests per contrast
        def pair_stats(cond_hi, cond_lo):
            ih = [i for i in sub_idx if diag_items[i]["cond"] == cond_hi]
            il = [i for i in sub_idx if diag_items[i]["cond"] == cond_lo]
            y_bin = np.array([1] * len(ih) + [0] * len(il))
            res_t = {}
            for mname, arr in [
                ("geom_min_pn", min_d), ("geom_dS", hs_d), ("geom_dV", hv_d),
                ("beh_min_pn", minb_d), ("beh_p_mixed", pmix_d), ("beh_v", vb_d),
            ]:
                vh, vl = arr[ih], arr[il]
                auc = float(roc_auc_score(y_bin, np.concatenate([vh, vl])))
                try:
                    wp = float(wilcoxon(vh, vl, alternative="greater").pvalue)
                except Exception:
                    wp = 1.0
                res_t[mname] = {"diff": round(float(np.mean(vh - vl)), 3), "auc": round(auc, 3), "wilcoxon_p": wp}
            return res_t

        if cn == "C1_neu_vs_coex":
            c_dict["tests"]["coexist_vs_neutral"] = pair_stats("coexist", "neutral")
        elif cn == "C2_same_vs_two_entity":
            c_dict["tests"]["same_vs_two_entity"] = pair_stats("same_subject", "two_entity")
        elif cn == "C3_sim_vs_vacillation":
            c_dict["tests"]["sim_vs_vacillation"] = pair_stats("simultaneous", "vacillation")
        elif cn == "C4_vivid_vs_strong_coex":
            c_dict["tests"]["strong_coex_vs_vivid"] = pair_stats("strong_coex", "vivid_nonaff")
        elif cn == "C5_implicit_no_emoword":
            c_dict["tests"]["imp_mixed_vs_imp_neutral"] = pair_stats("imp_mixed", "imp_neutral")
            c_dict["tests"]["imp_pure_pos_vs_imp_pure_neg"] = pair_stats("imp_pure_pos", "imp_pure_neg")
            c_dict["tests"]["imp_mixed_vs_imp_pure_pos"] = pair_stats("imp_mixed", "imp_pure_pos")
            c_dict["tests"]["imp_mixed_vs_imp_pure_neg"] = pair_stats("imp_mixed", "imp_pure_neg")

        contrasts_out[cn] = c_dict
        # Print concise diagnostic line
        k0 = list(c_dict["tests"].keys())[0]
        t0_r = c_dict["tests"][k0]
        print(
            f"  [{cn:23s} | {k0:24s}] Geom_minPN AUC={t0_r['geom_min_pn']['auc']:.3f} (p={t0_r['geom_min_pn']['wilcoxon_p']:.1e}) | "
            f"Beh_minPN AUC={t0_r['beh_min_pn']['auc']:.3f} (p={t0_r['beh_min_pn']['wilcoxon_p']:.1e}) | "
            f"P(mix) AUC={t0_r['beh_p_mixed']['auc']:.3f} (diff={t0_r['beh_p_mixed']['diff']:+.2f})",
            flush=True,
        )
        if cn == "C5_implicit_no_emoword":
            t_pn = c_dict["tests"]["imp_pure_pos_vs_imp_pure_neg"]
            print(
                f"    [C5 Implicit Polarity Pos vs Neg] Geom_dV AUC={t_pn['geom_dV']['auc']:.3f} (p={t_pn['geom_dV']['wilcoxon_p']:.1e}) | "
                f"Beh_V AUC={t_pn['beh_v']['auc']:.3f} (diff={t_pn['beh_v']['diff']:+.2f})",
                flush=True,
            )

    # ==================== CONTRAST 6: ZERO-SHOT SYNTHETIC-SET-A -> REAL-WORLD PER-RATER GOEMOTIONS ====================
    print(f"  --- CONTRAST 6: Zero-Shot Synthetic Set-A Axes -> Real-World Per-Rater GoEmotions (491 Reddit Texts) ---", flush=True)
    syn2nat = {"strata": {}, "mann_whitney": {}}
    by_stratum_min = {}
    by_stratum_dV = {}
    for sname, s_txts in nat_strata.items():
        Hs = extract_raw(s_txts)
        hp_s, hn_s, min_s, hv_s, hs_s = zero_shot_geom(Hs)
        by_stratum_min[sname] = min_s
        by_stratum_dV[sname] = hv_s
        syn2nat["strata"][sname] = {
            "n": len(s_txts),
            "hat_p": round(float(np.mean(hp_s)), 3),
            "hat_n": round(float(np.mean(hn_s)), 3),
            "min_pn": round(float(np.mean(min_s)), 3),
            "dV": round(float(np.mean(hv_s)), 3),
            "dS": round(float(np.mean(hs_s)), 3),
        }
        print(
            f"    [Syn->Nat {sname:22s} n={len(s_txts):3d}] hat_p={syn2nat['strata'][sname]['hat_p']:+.2f} "
            f"hat_n={syn2nat['strata'][sname]['hat_n']:+.2f} min(p,n)={syn2nat['strata'][sname]['min_pn']:+.2f} dV={syn2nat['strata'][sname]['dV']:+.2f}",
            flush=True,
        )

    for lbl, s1, s2, arr_dict in [
        ("Syn2Nat_minPN: 2+RaterCoex > Neutral", "4_CoexOpp_2PlusRaters", "1_HeldOut_Neutral", by_stratum_min),
        ("Syn2Nat_minPN: 1RaterCoex > Neutral", "5_CoexOpp_1Rater", "1_HeldOut_Neutral", by_stratum_min),
        ("Syn2Nat_minPN: 2+RaterCoex > Disagree", "4_CoexOpp_2PlusRaters", "6_InterRater_DisOpp", by_stratum_min),
        ("Syn2Nat_dV: PurePos > PureNeg", "2_HeldOut_PurePos", "3_HeldOut_PureNeg", by_stratum_dV),
    ]:
        a1, a2 = arr_dict[s1], arr_dict[s2]
        p_mw = float(mannwhitneyu(a1, a2, alternative="greater").pvalue)
        auc = float(roc_auc_score(np.array([1] * len(a1) + [0] * len(a2)), np.concatenate([a1, a2])))
        syn2nat["mann_whitney"][lbl] = {"diff": round(float(np.mean(a1) - np.mean(a2)), 3), "auc": round(auc, 3), "p_val": p_mw}
        print(f"    [MW {lbl:38s}] diff={syn2nat['mann_whitney'][lbl]['diff']:+.3f} AUC={auc:.3f} p={p_mw:.2e}", flush=True)

    del model
    torch.cuda.empty_cache()
    return {
        "model_id": model_id,
        "focus_layer": focus_layer,
        "elapsed_sec": round(time.time() - t0, 1),
        "contrasts": contrasts_out,
        "synthetic_to_natural_goemotions": syn2nat,
    }


def main():
    t0 = time.time()
    viol = audit_implicit_lexicon()
    print(f"Implicit Zero-Emotion-Word Audit: {len(viol)} violations -> {viol}", flush=True)
    assert len(viol) == 0, f"Forbidden emotion words found in C5 implicit set: {viol}"

    diag_items = build_independent_dataset()
    # Audit word counts per contrast
    for cn in dict.fromkeys(it["contrast"] for it in diag_items):
        by_c = {}
        for it in diag_items:
            if it["contrast"] == cn:
                by_c.setdefault(it["cond"], []).append(len(it["text"].split()))
        summary = ", ".join(f"{k}:{np.mean(v):.1f}±{np.std(v):.1f}w" for k, v in by_c.items())
        print(f"Word-Count Audit [{cn:23s}]: {summary}", flush=True)

    os.makedirs("experiments/exp40_independent_diagnostics", exist_ok=True)
    with open("data/exp40_independent_diagnostics.json", "w", encoding="utf-8") as f:
        json.dump({"items": diag_items}, f, indent=2)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = json.load(open("data/esm_factorial_dataset.json", encoding="utf-8"))
    # Load held-out real-world GoEmotions strata (exact same held-out 491 texts as Exp 33!)
    nat_strata = load_natural_goemotions_strata()

    out = {"elapsed_sec": 0.0, "n_diag_items": len(diag_items), "models": {}}
    for mkey, mid, fl in MODELS:
        out["models"][mkey] = run_model(mkey, mid, fl, device, ds["grid_rows"], diag_items, nat_strata)
        out["elapsed_sec"] = round(time.time() - t0, 1)
        with open("experiments/exp40_independent_diagnostics/exp40_independent_diagnostics_results.json", "w") as f:
            json.dump(out, f, indent=2)
    print(f"\nExp 40 COMPLETE in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
