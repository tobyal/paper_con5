"""
Exp 44 (Round 11 — Direction D: Strictly Locked Confirmatory Benchmark + Cross-Family Semantic Calibration):
Strictly separates Exploratory data (Sets A/B/C & Exp 40's 144 items) from a BRAND-NEW, LOCKED
Confirmatory Benchmark (`data/locked_confirmatory_v1.json`, N=120 texts across 10 completely unseen
real-life scenarios NEVER used in any previous experiment!).

3 Locked Confirmatory Suites (ZERO tuning, ZERO refitting — probes frozen strictly from old Set A!):
  - Locked Set 1 (Iso-Valence Non-Neutral, v ≡ ±1, 10 scenarios x 4 = 40 texts):
      pure_pos_mild (v=+1) vs mixed_pos_dom (v=+1)  AND  pure_neg_mild (v=-1) vs mixed_neg_dom (v=-1)
      -> Directly tests whether frozen Set-A bivariate decoders beat 1D Bipolar Valence (AUC ≈ 0.50!)
  - Locked Set 2 (Iso-Total-Activation, s ≡ 3, 10 scenarios x 4 = 40 texts):
      pure_pos_hi (3,0), pure_neg_hi (0,3) vs mixed_hiP (2,1), mixed_hiN (1,2)
      -> Holds total activation s ≡ 3 constant AND word count balanced!
  - Locked Set 3 (Implicit Zero-Emotion-Word + Subject/Temporal/Vividness Audit, 10 scenarios x 4 = 40 texts):
      imp_same_simul (0 emotion words!) vs imp_two_entity vs imp_temporal_vac vs imp_vivid_nonaff!

PLUS Cross-Family Semantic Calibration Audit:
  Computes pairwise inter-model Spearman ρ across Qwen2.5-7B-Inst, Llama-3.2-3B-Inst, and Gemma-2-2B-it
  on unified 0..3 behavioral ratings (T_pos, T_neg, T_bip, T_mix) across all 120 locked items to verify
  high semantic clarity and inter-rater reliability of our locked confirmatory suite!
"""
import json, os, re, time
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr, wilcoxon

from exp34_negativity_bias_origin import score_candidates_exact
from exp40_independent_diagnostic_validation import FORBIDDEN_EMO_WORDS
from exp41_iso_activation_bivariate_test import UNIFIED_PROMPTS

MODELS = [
    ("qwen7b_inst", "Qwen/Qwen2.5-7B-Instruct", 23),
    ("llama32_3b_inst", "unsloth/Llama-3.2-3B-Instruct", 23),
    ("gemma2_2b_inst", "unsloth/gemma-2-2b-it", 21),
]

# ==================== LOCKED SET 1: 10 BRAND-NEW ISO-VALENCE (v ≡ ±1) SCENARIOS (40 texts) ====================
LOCKED_ISO_V1 = [
    {
        "id": "lk_v01_organ_recovery",
        "pure_pos_v1": "Leaving the transplant clinic after my routine checkup, I felt mild quiet contentment seeing my blood pressure readings stay right on target.",
        "mix_pos_v1": "Leaving the transplant clinic fully healed, I felt overwhelming ecstatic gratitude for my second chance at life while steady heavy sadness lingered thinking of the donor's grieving family.",
        "pure_neg_vm1": "Leaving the transplant clinic after my routine checkup, I felt mild quiet uneasiness noticing a small bruise along the bandage seam.",
        "mix_neg_vm1": "Leaving the transplant clinic after the complication notice, I felt crushing terrifying grief over the rejection risk while steady warm gratitude lingered for my devoted surgical nurse.",
    },
    {
        "id": "lk_v02_vintage_sailboat",
        "pure_pos_v1": "Signing the marina transfer slip for the restored wooden sloop, I felt mild pleasant satisfaction seeing the varnish finish pass inspection cleanly.",
        "mix_pos_v1": "Signing the transfer slip for our restored family sailboat, I felt thrilling joyous pride knowing a young captain will sail her across the coast while steady aching sorrow pulled at me letting go of forty summers.",
        "pure_neg_vm1": "Signing the marina transfer slip for the wooden sloop, I felt mild minor annoyance seeing the harbor clerk misspell the hull registration number.",
        "mix_neg_vm1": "Signing away our family sailboat to pay medical bills, I felt devastating bitter heartbreak losing my father's life work while steady gentle relief eased me knowing the debt is finally cleared.",
    },
    {
        "id": "lk_v03_firefighter_retire",
        "pure_pos_v1": "Hanging up my spare station jacket after the final shift, I felt mild pleasant calm looking forward to an unhurried Tuesday morning.",
        "mix_pos_v1": "Hanging up my firefighter helmet after thirty years, I felt soaring triumphant pride over every neighbor we saved while steady heavy sadness pressed on me leaving my crew behind.",
        "pure_neg_vm1": "Hanging up my spare station jacket after the shift, I felt mild quiet fatigue noticing the damp smoke odor still on the sleeve.",
        "mix_neg_vm1": "Hanging up my firefighter helmet after the spinal injury, I felt crushing unbearable devastation ending my calling abruptly while steady warm pride lingered over the medal ceremony.",
    },
    {
        "id": "lk_v04_rural_schoolhouse",
        "pure_pos_v1": "Walking out of the rural schoolhouse after the final county meeting, I felt mild simple pleasure noticing the newly paved bus turnaround outside.",
        "mix_pos_v1": "Closing the historic rural schoolhouse, I felt radiant joyful excitement seeing the children move to a bright modern science campus while steady tender sorrow weighed on me locking our old classroom.",
        "pure_neg_vm1": "Walking out of the rural schoolhouse after the county meeting, I felt mild slight gloom noticing the chipped white paint along the porch steps.",
        "mix_neg_vm1": "Closing the historic rural schoolhouse after sixty years, I felt piercing inconsolable grief watching our village heart disappear while steady quiet pride warmed me honoring our alumni teachers.",
    },
    {
        "id": "lk_v05_phd_abroad",
        "pure_pos_v1": "Stepping out of the Zurich examination hall after submitting the final binder, I felt mild quiet satisfaction completing the administrative checklist on time.",
        "mix_pos_v1": "Stepping out of the Zurich hall after passing my doctoral defense with distinction, I felt euphoric exhilarating pride achieving my dream while steady lonely homesickness ached being an ocean away from home.",
        "pure_neg_vm1": "Stepping out of the Zurich examination hall after submitting the binder, I felt mild brief discouragement noticing a small formatting typo in the appendix.",
        "mix_neg_vm1": "Stepping out of the Zurich hall right after hearing my grandfather fell critically ill, I felt agonizing panicked sorrow stuck overseas while steady warm relief flickered knowing my thesis passed.",
    },
    {
        "id": "lk_v06_family_piano",
        "pure_pos_v1": "Watching the movers tune the upright mahogany piano in the conservatory hall, I felt mild gentle pleasure hearing a clean middle C scale.",
        "mix_pos_v1": "Donating my late aunt's mahogany piano to the youth conservatory, I felt overflowing radiant joy hearing brilliant students bring it back to life while steady piercing grief returned seeing our empty living room.",
        "pure_neg_vm1": "Watching the movers lift the upright mahogany piano in the hall, I felt mild slight uneasiness seeing a tiny scratch along the lower pedal.",
        "mix_neg_vm1": "Donating my late aunt's mahogany piano as we empty her estate, I felt crushing overwhelming bereavement parting with her last keepsake while steady soft warmth arose hearing a child play her favorite etude.",
    },
    {
        "id": "lk_v07_long_distance_lease",
        "pure_pos_v1": "Folding the lease notice on my cramped commuter studio, I felt mild modest satisfaction saving two hours of weekly train paperwork.",
        "mix_pos_v1": "Ending my commuter lease to finally move in with my partner, I felt ecstatic boundless delight starting our shared home while steady wistful sadness lingered leaving the friendly neighborhood I grew to love.",
        "pure_neg_vm1": "Folding the lease notice on my commuter studio, I felt mild slight frustration realizing the landlord deducted a small cleaning fee.",
        "mix_neg_vm1": "Ending my studio lease after losing my city fellowship, I felt devastating humiliating sorrow packing up my failed plans while steady quiet gratitude softened the blow knowing my partner welcomed me back.",
    },
    {
        "id": "lk_v08_grandchild_after_loss",
        "pure_pos_v1": "Sitting in the sunlit hospital waiting room at noon, I felt mild pleasant warmth sipping a cup of fresh ginger tea.",
        "mix_pos_v1": "Holding my newborn granddaughter in the sunlit hospital room, I felt boundless radiant elation welcoming new life into our family while steady aching mourning returned wishing my late husband could hold her too.",
        "pure_neg_vm1": "Sitting in the hospital waiting room at noon, I felt mild quiet weariness waiting through the routine afternoon visiting delay.",
        "mix_neg_vm1": "Visiting the hospital wing on the anniversary of my husband's death, I felt crushing unbearable grief walking past the old corridor while steady tender joy flickered seeing our newborn granddaughter's tiny hand.",
    },
    {
        "id": "lk_v09_heirloom_watch",
        "pure_pos_v1": "Placing the serviced pocket watch inside the museum display velvet, I felt mild tidy satisfaction verifying the brass engraving date.",
        "mix_pos_v1": "Donating my grandfather's wartime pocket watch to the national archive, I felt immense thrilling pride seeing his courage preserved for millions while steady painful sadness tugged at me giving up his personal token.",
        "pure_neg_vm1": "Placing the serviced pocket watch inside the display velvet, I felt mild passing concern checking whether the glass clasp clicked completely shut.",
        "mix_neg_vm1": "Selling my grandfather's wartime pocket watch to cover emergency roof repairs, I felt shattering guilty anguish betraying his memory while steady modest relief kept our home dry before winter.",
    },
    {
        "id": "lk_v10_orchestra_conductor",
        "pure_pos_v1": "Closing the leather baton case after the afternoon civic rehearsal, I felt mild comfortable ease reviewing the tidy concert schedule.",
        "mix_pos_v1": "Stepping down after twenty-five seasons leading the civic orchestra, I felt euphoric glorious fulfillment hearing the thunderous final chord while steady deep heartbreak washed over me lowering the baton forever.",
        "pure_neg_vm1": "Closing the leather baton case after rehearsal, I felt mild minor irritation remembering a slight tempo slip in the second movement.",
        "mix_neg_vm1": "Stepping down from the civic orchestra after losing my hearing in one ear, I felt devastating hopeless despair over my silent future while steady warm gratitude shone for the musicians' standing salute.",
    },
]

# ==================== LOCKED SET 2: 10 BRAND-NEW ISO-TOTAL-ACTIVATION (s ≡ 3) SCENARIOS (40 texts) ====================
LOCKED_ISO_S3 = [
    {
        "id": "lk_s01_organ_recovery",
        "pure_pos_30": "Walking out of the transplant center with a clean bill of health, I soared with ecstatic boundless joy and triumphant gratitude celebrating my renewed life.",
        "pure_neg_03": "Walking out of the transplant center after the rejection warning, I sank into crushing inconsolable grief and paralyzing terror facing another grueling hospital stay.",
        "mix_hiP_21": "Walking out of the transplant center fully healed, I felt strong warm joy celebrating my recovery while a faint quiet sadness lingered remembering the donor's loss.",
        "mix_hiN_12": "Walking out of the transplant center facing months of strict isolation, I felt strong heavy dread over the fragile recovery while a faint quiet relief lingered that the surgery worked.",
    },
    {
        "id": "lk_s02_vintage_sailboat",
        "pure_pos_30": "Launching our freshly restored wooden sailboat onto the sparkling bay, I beamed with euphoric thrilling pride and pure radiant delight watching her sails fill.",
        "pure_neg_03": "Watching the autumn gale smash our wooden sailboat against the seawall, I felt devastating agonizing heartbreak and bitter despair seeing forty years splintered.",
        "mix_hiP_21": "Handing our restored sailboat to an eager young sailor, I felt strong warm pride seeing her sail again while a faint quiet wistfulness lingered letting her go.",
        "mix_hiN_12": "Selling our beloved family sailboat to settle overdue bills, I felt strong heavy sorrow parting with our memories while a faint quiet relief lingered closing the account.",
    },
    {
        "id": "lk_s03_firefighter_retire",
        "pure_pos_30": "Accepting the municipal lifetime valor medal at my retirement banquet, I glowed with exhilarating triumphant pride and overflowing joy surrounded by cheering friends.",
        "pure_neg_03": "Forced into early retirement by a severe back injury, I drowned in crushing hopeless despair and agonizing anger losing the only vocation I ever loved.",
        "mix_hiP_21": "Retiring honorably from the fire station after thirty years, I felt strong proud fulfillment celebrating our record while a faint quiet sadness lingered leaving the crew.",
        "mix_hiN_12": "Leaving the fire station permanently after the injury, I felt strong heavy grief over my ended career while a faint quiet gratitude lingered for my teammates' loyalty.",
    },
    {
        "id": "lk_s04_rural_schoolhouse",
        "pure_pos_30": "Opening the gleaming new regional science academy for our village children, I burst with ecstatic boundless excitement and joyful pride watching them rush inside.",
        "pure_neg_03": "Watching the demolition crane tear down our century-old village schoolhouse, I felt shattering unbearable grief and bitter sorrow seeing our community heritage erased.",
        "mix_hiP_21": "Moving our students from the old schoolhouse into the bright new campus, I felt strong bright excitement for their future while a faint quiet nostalgia lingered locking the old door.",
        "mix_hiN_12": "Locking our historic rural schoolhouse for the very last time, I felt strong heavy sorrow watching an era end while a faint quiet hope lingered that the kids will thrive.",
    },
    {
        "id": "lk_s05_phd_abroad",
        "pure_pos_30": "Passing my Zurich doctoral defense with unanimous highest honors, I soared with euphoric ecstatic triumph and radiant elation embracing my cheering advisors.",
        "pure_neg_03": "Learning my doctoral committee rejected my thesis after five grueling years, I collapsed into crushing devastating humiliation and hollow despair alone in Zurich.",
        "mix_hiP_21": "Passing my Zurich doctoral defense with distinction, I felt strong joyous pride completing the degree while a faint quiet loneliness lingered celebrating far from my family.",
        "mix_hiN_12": "Enduring another lonely winter far from home during my Zurich residency, I felt strong heavy homesickness missing my parents while a faint quiet pride lingered over my published paper.",
    },
    {
        "id": "lk_s06_family_piano",
        "pure_pos_30": "Hearing the young prodigy play a breathtaking recital on our restored family piano, I overflowed with radiant ecstatic joy and deep wondrous delight.",
        "pure_neg_03": "Finding our late aunt's cherished mahogany piano ruined beyond repair by basement floodwater, I felt piercing unbearable bereavement and crushing heartbreak.",
        "mix_hiP_21": "Hearing conservatory students bring my late aunt's donated piano to life, I felt strong warm delight honoring her gift while a faint quiet sadness lingered missing her.",
        "mix_hiN_12": "Emptying my late aunt's silent house as movers wheel out her piano, I felt strong heavy bereavement losing her presence while a faint quiet comfort lingered knowing it will be played.",
    },
    {
        "id": "lk_s07_long_distance_lease",
        "pure_pos_30": "Unlocking our brand-new shared apartment after three years apart, I burst with boundless ecstatic love and thrilling joy dancing across the sunlit floor.",
        "pure_neg_03": "Packing alone after our long-distance breakup ended every plan we built, I sank into agonizing crushing heartbreak and suffocating loneliness inside the empty room.",
        "mix_hiP_21": "Packing up my commuter studio to finally move in with my partner, I felt strong glowing happiness starting our life together while a faint quiet wistfulness lingered leaving my friendly block.",
        "mix_hiN_12": "Giving up my beloved city neighborhood after the fellowship ended, I felt strong heavy disappointment closing that chapter while a faint quiet warmth lingered moving back near my partner.",
    },
    {
        "id": "lk_s08_grandchild_after_loss",
        "pure_pos_30": "Cradling my healthy newborn granddaughter for the very first time, I beamed with overwhelming ecstatic love and boundless radiant joy warming my whole soul.",
        "pure_neg_03": "Standing alone beside my husband's grave on the cold first anniversary of his passing, I drowned in shattering unbearable grief and hollow devastation.",
        "mix_hiP_21": "Cradling my newborn granddaughter in the sunlit nursery, I felt strong overflowing joy welcoming her to the world while a faint quiet ache lingered wishing my late husband were here.",
        "mix_hiN_12": "Remembering my late husband on his anniversary morning, I felt strong heavy mourning missing his voice while a faint quiet joy lingered hearing our newborn granddaughter coo nearby.",
    },
    {
        "id": "lk_s09_heirloom_watch",
        "pure_pos_30": "Seeing my grandfather's wartime pocket watch unveiled as the museum centerpiece, I swelled with exhilarating triumphant pride and radiant joyous honor.",
        "pure_neg_03": "Discovering my grandfather's irreplaceable wartime pocket watch was stolen during the burglary, I felt crushing inconsolable anguish and furious devastation.",
        "mix_hiP_21": "Donating my grandfather's wartime pocket watch to the national archive, I felt strong warm pride seeing him honored while a faint quiet reluctance lingered parting with it.",
        "mix_hiN_12": "Parting with my grandfather's personal pocket watch to close the family estate, I felt strong heavy sadness letting it go while a faint quiet pride lingered knowing visitors will admire it.",
    },
    {
        "id": "lk_s10_orchestra_conductor",
        "pure_pos_30": "Taking five thunderous curtain calls after our triumphant symphony premiere, I soared with euphoric boundless elation and ecstatic artistic fulfillment.",
        "pure_neg_03": "Reading the specialist's diagnosis of permanent hearing loss ending my conducting career, I plummeted into crushing hopeless despair and agonizing grief.",
        "mix_hiP_21": "Stepping down after twenty-five celebrated seasons on the podium, I felt strong radiant fulfillment hearing the ovation while a faint quiet sorrow lingered taking my final bow.",
        "mix_hiN_12": "Leaving the symphony podium permanently due to failing hearing, I felt strong heavy heartbreak surrendering my craft while a faint quiet warmth lingered seeing the players applaud.",
    },
]

# ==================== LOCKED SET 3: 10 BRAND-NEW IMPLICIT ZERO-EMOTION-WORD QUARTETS (40 texts, 0 forbidden words!) ====================
LOCKED_IMPLICIT_HARD = [
    {
        "id": "lk_i01_organ_donor",
        "imp_same_simul": "He ran his first five-kilometer race with the donated heart beating steadily while carrying a framed photograph of the teenage boy whose parents signed the consent.",
        "imp_two_entity": "He crossed the finish line of his first five-kilometer race with the donated heart beating steadily while the donor's mother sat quietly beside an empty bedroom across town.",
        "imp_temporal_vac": "In the morning he crossed the finish line of his first five-kilometer race raising both arms; that evening he read the letter from the donor's parents beside an empty chair.",
        "imp_vivid_nonaff": "Inside the cardiology telemetry room, emerald electrocardiogram waveforms scrolled rapidly across dual glass monitors while peristaltic pumps circulated crimson saline through coiled silicone tubing.",
    },
    {
        "id": "lk_i02_sailboat_sale",
        "imp_same_simul": "She watched the restored wooden sloop cut cleanly across the sunlit channel under new ownership while holding the brass tiller plate engraved with her late father's initials.",
        "imp_two_entity": "The young buyer steered the restored wooden sloop cleanly across the sunlit channel while the previous owner stood on the wooden dock folding her late father's faded sailing log.",
        "imp_temporal_vac": "At noon she applauded as the restored wooden sloop cut cleanly across the sunlit channel; hours later at dusk she walked back into the bare boathouse and switched off the lamp.",
        "imp_vivid_nonaff": "Across the composite marine shipyard, pneumatic sanders polished carbon-fiber hulls beneath halogen floodlights while hydraulic hoists lowered forged bronze keels into calibrated steel cradles.",
    },
    {
        "id": "lk_i03_fire_helmet",
        "imp_same_simul": "He pinned the silver rescue citation onto his dress uniform coat right before handing over the brass locker key after thirty consecutive years at Station Four.",
        "imp_two_entity": "The rookie firefighter unlocked his newly assigned brass locker at Station Four while the retiring captain packed thirty years of scorched leather boots into a cardboard box.",
        "imp_temporal_vac": "At noon he accepted the silver rescue citation on the city hall steps; late that night he cleaned out his metal locker at Station Four and left the key on the bench.",
        "imp_vivid_nonaff": "Inside the municipal hydrant testing yard, high-pressure brass manifolds discharged twin white arcs of water sixty meters across grooved asphalt while bronze gauges oscillated at twelve bar.",
    },
    {
        "id": "lk_i04_school_bell",
        "imp_same_simul": "She unlocked the sunlit robotics laboratory of the brand-new regional school on the exact same afternoon demolition crews pulled down the brick bell tower of the village schoolhouse.",
        "imp_two_entity": "The incoming students unpacked gleaming microscopes inside the new regional campus while the retired janitor stood outside the chain-link fence watching the brick schoolhouse bell tower come down.",
        "imp_temporal_vac": "In September she cut the bright red ribbon for the new regional robotics laboratory; in November she returned alone to sweep shattered brick dust from the old village schoolyard.",
        "imp_vivid_nonaff": "Along the structural engineering courtyard, diamond-tipped masonry saws sliced crimson clay bricks under steady water jets while yellow survey theodolites measured millimeter beam deflections.",
    },
    {
        "id": "lk_i05_diploma_ocean",
        "imp_same_simul": "He set the stamped Zurich doctoral diploma beside his laptop screen showing the dimmed hospital room four thousand miles away where his grandfather lay unresponsive.",
        "imp_two_entity": "He accepted the stamped Zurich doctoral diploma under bright auditorium lights while his younger sister kept vigil beside their unresponsive grandfather's bed four thousand miles away.",
        "imp_temporal_vac": "At three o'clock he raised the stamped Zurich doctoral diploma before the applauding committee; at midnight the transatlantic phone call told him his grandfather had stopped breathing.",
        "imp_vivid_nonaff": "Inside the Swiss alpine meteorological station, heated tungsten anemometers spun rapidly in freezing crosswinds while barometric quartz sensors logged pascal fluctuations onto magnetic tape.",
    },
    {
        "id": "lk_i06_piano_keys",
        "imp_same_simul": "She listened to the twelve-year-old student play Chopin fluently on her late aunt's mahogany piano while running her fingers across the empty dust outline left on the parlor floor.",
        "imp_two_entity": "The twelve-year-old conservatory student played Chopin fluently on the newly donated mahogany piano while the estate executor locked the silent parlor of the empty house.",
        "imp_temporal_vac": "All afternoon she applauded as the twelve-year-old student played Chopin on her late aunt's mahogany piano; later that evening she returned home to the bare parlor wall.",
        "imp_vivid_nonaff": "Inside the acoustic piano factory, spruce soundboards cured inside climate-controlled cedar kilns while automated brass winding lathes wrapped copper wire around high-tensile steel bass strings.",
    },
    {
        "id": "lk_i07_grandchild_clock",
        "imp_same_simul": "She rocked her newborn granddaughter beneath the nursery window on the exact calendar date engraved on her late husband's granite headstone.",
        "imp_two_entity": "The new mother rocked her healthy newborn daughter beneath the sunlit nursery window while the widowed neighbor placed fresh white lilies beside a granite headstone down the road.",
        "imp_temporal_vac": "In the morning she rocked her healthy newborn granddaughter beneath the sunlit nursery window; in the late afternoon she drove out to clear fallen leaves from her late husband's headstone.",
        "imp_vivid_nonaff": "Inside the astronomical observatory dome, stepper motors rotated the three-meter aluminized mirror toward the meridian while liquid-nitrogen cryostats chilled silicon charge-coupled detectors.",
    },
    {
        "id": "lk_i08_watch_case",
        "imp_same_simul": "He read the brass museum plaque honoring his grandfather's wartime service right beside the glass vault sealing away the pocket watch he had worn every day since childhood.",
        "imp_two_entity": "The museum curator illuminated the brass plaque honoring wartime service while the grandson walked out of the gallery with an empty denim watch pocket.",
        "imp_temporal_vac": "At the afternoon unveiling he read the brass museum plaque honoring his grandfather's wartime service; later at home he opened the empty wooden drawer where the pocket watch always sat.",
        "imp_vivid_nonaff": "Under the metallurgical electron microscope, etched martensitic steel grains reflected polarized tungsten light while diamond micro-indenters stamped microscopic calibration grids onto polished alloys.",
    },
    {
        "id": "lk_i09_baton_silence",
        "imp_same_simul": "He bowed three times before two thousand standing concertgoers at Symphony Hall while tucking the audiology report confirming complete left-ear deafness back into his tuxedo pocket.",
        "imp_two_entity": "The newly appointed guest conductor bowed before two thousand standing concertgoers while the former maestro folded his audiology report confirming permanent deafness inside the quiet green room.",
        "imp_temporal_vac": "On Saturday night he bowed three times before two thousand standing concertgoers at Symphony Hall; on Monday morning the specialist handed him the audiology report confirming permanent deafness.",
        "imp_vivid_nonaff": "Inside the anechoic chamber, fiberglass acoustic wedges lined all six interior surfaces while omnidirectional condenser microphones recorded 100-decibel sine sweeps from calibrated titanium tweeters.",
    },
    {
        "id": "lk_i10_orchard_deed",
        "imp_same_simul": "She signed the land-trust deed guaranteeing the ancient redwood grove would stand uncut for centuries on the same morning movers cleared the last boxes from her foreclosed farmhouse.",
        "imp_two_entity": "The conservation director signed the land-trust deed protecting the ancient redwood grove for centuries while the evicted farmer watched movers empty his foreclosed farmhouse across the valley.",
        "imp_temporal_vac": "In spring she signed the land-trust deed protecting the ancient redwood grove for centuries; by autumn the bank auctioned the farmhouse where three generations had lived.",
        "imp_vivid_nonaff": "Across the forestry lidar transect, airborne green laser pulses penetrated ninety-meter redwood canopies while inertial measurement units recorded sub-centimeter elevation profiles over granite ridges.",
    },
]


def build_locked_benchmark():
    items = []
    for i, sc in enumerate(LOCKED_ISO_V1):
        for k, p, n in [("pure_pos_v1", 1, 0), ("mix_pos_v1", 3, 2), ("pure_neg_vm1", 0, 1), ("mix_neg_vm1", 2, 3)]:
            items.append({"suite": "S1_iso_valence_pm1", "scenario_id": sc["id"], "pair_id": i, "cond": k, "p": p, "n": n, "v": p - n, "s": p + n, "is_mix": int(p > 0 and n > 0), "text": sc[k]})
    for i, sc in enumerate(LOCKED_ISO_S3):
        for k, p, n in [("pure_pos_30", 3, 0), ("pure_neg_03", 0, 3), ("mix_hiP_21", 2, 1), ("mix_hiN_12", 1, 2)]:
            items.append({"suite": "S2_iso_activation_s3", "scenario_id": sc["id"], "pair_id": i, "cond": k, "p": p, "n": n, "v": p - n, "s": p + n, "is_mix": int(p > 0 and n > 0), "text": sc[k]})
    for i, sc in enumerate(LOCKED_IMPLICIT_HARD):
        for k in ["imp_same_simul", "imp_two_entity", "imp_temporal_vac", "imp_vivid_nonaff"]:
            items.append({"suite": "S3_implicit_hard", "scenario_id": sc["id"], "pair_id": i, "cond": k, "p": None, "n": None, "v": None, "s": None, "is_mix": int(k == "imp_same_simul"), "text": sc[k]})
    return items


def audit_s3_lexicon():
    viols = []
    for sc in LOCKED_IMPLICIT_HARD:
        for k in ["imp_same_simul", "imp_two_entity", "imp_temporal_vac", "imp_vivid_nonaff"]:
            ws = set(re.findall(r"[a-z]+", sc[k].lower()))
            bad = ws & FORBIDDEN_EMO_WORDS
            if bad:
                viols.append((sc["id"], k, sorted(list(bad))))
    return viols


def bootstrap_auc_ci(y, s, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    aucs = []
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y[idx])) == 2:
            aucs.append(float(roc_auc_score(y[idx], s[idx])))
    return [round(float(np.percentile(aucs, 2.5)), 3), round(float(np.percentile(aucs, 97.5)), 3)]


def run_model(mkey, model_id, focus_layer, device, setA_rows, locked_items):
    t0 = time.time()
    print(f"\n================ EXP 44 LOCKED CONFIRMATORY [{mkey}]: {model_id} (L{focus_layer}) ================", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16).to(device).eval()
    bs = 16 if ("7B" in model_id or "gemma" in model_id.lower()) else 28

    @torch.no_grad()
    def extract_prefixed(texts):
        hs = []
        ps = [f'Text: "{t}"' for t in texts]
        for i in range(0, len(ps), bs):
            b = tok(ps[i:i + bs], padding=True, truncation=True, max_length=180, return_tensors="pt").to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(**b, output_hidden_states=True)
            hs.append(out.hidden_states[focus_layer][:, -1, :].float().cpu().numpy())
        return np.concatenate(hs, 0)

    # Fit FROZEN decoders strictly on OLD Set A (ZERO exposure to locked_confirmatory_v1!)
    pA = np.array([r["p"] for r in setA_rows], float)
    nA = np.array([r["n"] for r in setA_rows], float)
    vA = pA - nA
    uvA = (pA == 0) | (nA == 0)
    HA = extract_prefixed([r["text"] for r in setA_rows])
    mu = HA[uvA].mean(0, keepdims=True)
    XA = HA - mu

    # 1. 1D Bipolar Poly2 baseline (univalent v probe + nonlinear |v|, v^2 fitted on Set A)
    pr_v = Ridge(alpha=50.0).fit(XA[uvA], vA[uvA])
    vhA = pr_v.predict(XA)
    clf_1d_nl = LogisticRegression(C=1.0).fit(
        np.column_stack([vhA, vhA ** 2, np.abs(vhA)])[pA + nA >= 1],
        ((pA > 0) & (nA > 0))[pA + nA >= 1].astype(int),
    )
    # 2. Naive Separate Univalent (ZERO mixed training!)
    pr_p_sep = Ridge(alpha=50.0).fit(XA[nA == 0], pA[nA == 0])
    pr_n_sep = Ridge(alpha=50.0).fit(XA[pA == 0], nA[pA == 0])
    # 3. Controlled Univalent-ALL (ZERO mixed training — penalizes cross-channel firing on pure opposite!)
    pr_p_uv = Ridge(alpha=50.0).fit(XA[uvA], pA[uvA])
    pr_n_uv = Ridge(alpha=50.0).fit(XA[uvA], nA[uvA])
    # 4. Contravariant Dual Univalent (ZERO mixed training!)
    m00 = XA[(pA == 0) & (nA == 0)].mean(0)
    g_p = (pA[nA == 0] @ (XA[nA == 0] - m00)) / (np.sum(pA[nA == 0] ** 2) + 1e-12)
    g_n = (nA[pA == 0] @ (XA[pA == 0] - m00)) / (np.sum(nA[pA == 0] ** 2) + 1e-12)
    G = np.array([[np.dot(g_p, g_p), np.dot(g_p, g_n)], [np.dot(g_n, g_p), np.dot(g_n, g_n)]], float)
    W_dual = np.vstack([g_p, g_n]).T @ np.linalg.inv(G + 1e-6 * np.eye(2))
    # 5. Joint Full-Grid Set-A 2D Ridge (upper bound)
    pr_p_full = Ridge(alpha=50.0).fit(XA, pA)
    pr_n_full = Ridge(alpha=50.0).fit(XA, nA)

    # Extract locked representations & unified 0..3 behavioral ratings!
    lk_txts = [it["text"] for it in locked_items]
    HL = extract_prefixed(lk_txts)
    XL = HL - mu

    vhL = pr_v.predict(XL)
    s_1d_nl = clf_1d_nl.predict_proba(np.column_stack([vhL, vhL ** 2, np.abs(vhL)]))[:, 1]
    min_sep = np.minimum(pr_p_sep.predict(XL), pr_n_sep.predict(XL))
    min_uv = np.minimum(pr_p_uv.predict(XL), pr_n_uv.predict(XL))
    c_dual = (XL - m00) @ W_dual
    min_dual = np.minimum(c_dual[:, 0], c_dual[:, 1])
    min_full = np.minimum(pr_p_full.predict(XL), pr_n_full.predict(XL))

    d_cands = [" 0", " 1", " 2", " 3"]
    d_vals = np.array([0.0, 1.0, 2.0, 3.0])
    bp = score_candidates_exact(model, tok, [UNIFIED_PROMPTS["T_pos"](t) for t in lk_txts], d_cands, device, bs=bs) @ d_vals
    bn = score_candidates_exact(model, tok, [UNIFIED_PROMPTS["T_neg"](t) for t in lk_txts], d_cands, device, bs=bs) @ d_vals
    bv = score_candidates_exact(model, tok, [UNIFIED_PROMPTS["T_bip"](t) for t in lk_txts], d_cands, device, bs=bs) @ d_vals
    bm = score_candidates_exact(model, tok, [UNIFIED_PROMPTS["T_mix"](t) for t in lk_txts], d_cands, device, bs=bs) @ d_vals
    bmin = np.minimum(bp, bn)

    scores_map = {
        "1D_Bipolar_Poly2": s_1d_nl,
        "Geom_Naive_Unival": min_sep,
        "Geom_Ctrl_Unival": min_uv,
        "Geom_Dual_Unival": min_dual,
        "Geom_Joint_Full2D": min_full,
        "Beh_minPN": bmin,
        "Beh_Tmix": bm,
    }

    suites = np.array([it["suite"] for it in locked_items])
    conds = np.array([it["cond"] for it in locked_items])

    def eval_pair_contrast(mask_hi, mask_lo, name):
        ih = np.where(mask_hi)[0]
        il = np.where(mask_lo)[0]
        y = np.array([1] * len(ih) + [0] * len(il))
        out_c = {}
        for sk, arr in scores_map.items():
            vh, vl = arr[ih], arr[il]
            auc = float(roc_auc_score(y, np.concatenate([vh, vl])))
            ci = bootstrap_auc_ci(y, np.concatenate([vh, vl]))
            try:
                wp = float(wilcoxon(vh, vl, alternative="greater").pvalue) if len(vh) == len(vl) else 1.0
            except Exception:
                wp = 1.0
            out_c[sk] = {"auc": round(auc, 3), "ci95": ci, "diff": round(float(np.mean(vh) - np.mean(vl)), 3), "wilcoxon_p": wp}
        print(
            f"  [Locked {name:24s}] 1D_NL={out_c['1D_Bipolar_Poly2']['auc']:.3f} | "
            f"CtrlUV={out_c['Geom_Ctrl_Unival']['auc']:.3f} {out_c['Geom_Ctrl_Unival']['ci95']} (p={out_c['Geom_Ctrl_Unival']['wilcoxon_p']:.1e}) | "
            f"DualUV={out_c['Geom_Dual_Unival']['auc']:.3f} | Full2D={out_c['Geom_Joint_Full2D']['auc']:.3f} | "
            f"Beh_min={out_c['Beh_minPN']['auc']:.3f} Beh_Tmix={out_c['Beh_Tmix']['auc']:.3f}",
            flush=True,
        )
        return out_c

    s1 = (suites == "S1_iso_valence_pm1")
    s2 = (suites == "S2_iso_activation_s3")
    s3 = (suites == "S3_implicit_hard")

    locked_res = {
        "S1_IsoVal_v_eq_plus1": eval_pair_contrast(s1 & (conds == "mix_pos_v1"), s1 & (conds == "pure_pos_v1"), "S1 IsoV(+1) Mix>Pure"),
        "S1_IsoVal_v_eq_minus1": eval_pair_contrast(s1 & (conds == "mix_neg_vm1"), s1 & (conds == "pure_neg_vm1"), "S1 IsoV(-1) Mix>Pure"),
        "S2_IsoAct_s_eq_3": eval_pair_contrast(s2 & np.isin(conds, ["mix_hiP_21", "mix_hiN_12"]), s2 & np.isin(conds, ["pure_pos_30", "pure_neg_03"]), "S2 IsoS(3) Mix>Pure"),
        "S3_ImpSimul_vs_Vivid": eval_pair_contrast(s3 & (conds == "imp_same_simul"), s3 & (conds == "imp_vivid_nonaff"), "S3 ImpSim > Vivid"),
        "S3_ImpSimul_vs_TwoEnt": eval_pair_contrast(s3 & (conds == "imp_same_simul"), s3 & (conds == "imp_two_entity"), "S3 ImpSim > TwoEnt"),
        "S3_ImpSimul_vs_Vacill": eval_pair_contrast(s3 & (conds == "imp_same_simul"), s3 & (conds == "imp_temporal_vac"), "S3 ImpSim > Vacill"),
    }

    del model
    torch.cuda.empty_cache()
    return {
        "model_id": model_id,
        "focus_layer": focus_layer,
        "elapsed_sec": round(time.time() - t0, 1),
        "locked_tests": locked_res,
        "beh_vectors": {"bp": [round(float(x), 4) for x in bp], "bn": [round(float(x), 4) for x in bn], "bv": [round(float(x), 4) for x in bv], "bm": [round(float(x), 4) for x in bm]},
    }


def main():
    t0 = time.time()
    viols = audit_s3_lexicon()
    print(f"Locked S3 Implicit Zero-Emotion-Word Audit: {len(viols)} violations -> {viols}", flush=True)
    assert len(viols) == 0, f"Forbidden words in S3: {viols}"

    locked_items = build_locked_benchmark()
    for su in ["S1_iso_valence_pm1", "S2_iso_activation_s3", "S3_implicit_hard"]:
        sub = [it for it in locked_items if it["suite"] == su]
        by_c = {}
        for it in sub:
            by_c.setdefault(it["cond"], []).append(len(it["text"].split()))
        print(f"Word Audit [{su}]: " + ", ".join(f"{k}:{np.mean(v):.1f}±{np.std(v):.1f}w" for k, v in by_c.items()), flush=True)

    with open("data/locked_confirmatory_v1.json", "w", encoding="utf-8") as f:
        json.dump({"version": "locked_confirmatory_v1", "n_items": len(locked_items), "items": locked_items}, f, indent=2)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = json.load(open("data/esm_factorial_dataset.json", encoding="utf-8"))
    setA_rows = [r for r in ds["grid_rows"] if r["split"] == "setA_dev"]

    os.makedirs("experiments/exp44_locked_confirmatory", exist_ok=True)
    out = {"elapsed_sec": 0.0, "n_locked_items": len(locked_items), "models": {}, "cross_family_calibration": {}}
    for mkey, mid, fl in MODELS:
        out["models"][mkey] = run_model(mkey, mid, fl, device, setA_rows, locked_items)

    # Cross-Family Inter-Model Semantic Calibration Audit (Spearman ρ across 120 locked items!)
    mkeys = [m[0] for m in MODELS]
    for rkey in ["bp", "bn", "bv", "bm"]:
        pair_rhos = {}
        for i in range(len(mkeys)):
            for j in range(i + 1, len(mkeys)):
                v1 = out["models"][mkeys[i]]["beh_vectors"][rkey]
                v2 = out["models"][mkeys[j]]["beh_vectors"][rkey]
                pair_rhos[f"{mkeys[i]}_vs_{mkeys[j]}"] = round(float(spearmanr(v1, v2).statistic), 4)
        out["cross_family_calibration"][rkey] = pair_rhos
    print(f"\n[Cross-Family Semantic Calibration ρ across 120 Locked Items]: {out['cross_family_calibration']}", flush=True)

    # Strip verbose per-item beh_vectors or keep compact? Keeping 120 floats per key is tiny (~4KB) — keep for full auditability!
    out["elapsed_sec"] = round(time.time() - t0, 1)
    with open("experiments/exp44_locked_confirmatory/exp44_locked_confirmatory_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nExp 44 COMPLETE in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
