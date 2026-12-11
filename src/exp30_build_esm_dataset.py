"""
Exp 30 Data Builder (Round 8 — Beyond Bipolar Affect):
Constructs a clean, theoretically grounded, length- and syntax-matched Evaluative Space Model (ESM)
experimental benchmark directly operationalizing:
  - Cacioppo & Berntson (1994) / Cacioppo, Gardner & Berntson (1997): Independent 4x4 (p, n) grid
    where p in {0,1,2,3} (Positive activation) and n in {0,1,2,3} (Negative activation) vary
    INDEPENDENTLY — enabling iso-valence diagonal (0,0)->(3,3) tests and uncoupled P|N tests!
  - Strict H4 Confounder Control: EVERY cell (including (0,0) neutral and univalent (3,0)/(0,3))
    uses an IDENTICAL 2-clause template with concrete, matched-length neutral clauses when p=0 or n=0,
    PLUS a dedicated Vivid High-Intensity Non-Affective control set!
  - Strict Discovery vs. Confirmation Split:
      * Set A (6 scenarios x 16 cells = 96 texts): Probe / LEACE axis fitting ONLY on univalent cells!
      * Set B (6 COMPLETELY UNSEEN scenarios x 16 cells = 96 texts): Independent zero-shot confirmation!
      * Set C (3 scenarios x 16 cells = 48 texts): UNSEEN Emotion Family (calmness/relief vs fear/disgust,
        whereas Sets A/B center on joy/pride/warmth vs sadness/grief/loss)!
  - Larsen & McGraw (2011) & EMNLP 2026 Chiaroscuro Quartet Control (12 scenarios x 4 = 48 texts):
      * Simultaneous Coactivation (same person, same moment, p=3 & n=3)
      * Sequential Vacillation (same person, earlier p=3 then later n=3 — and reverse order!)
      * Two-Entity Split (Person A feels p=3 while Person B feels n=3)
      * Vivid Non-Affective High-Intensity (matched sensory vividness, zero emotion!)

Saves JSON cleanly for reproducible per-sample logging across Exp 30-33.
"""
import json, os
import numpy as np

# Each scenario specifies:
#   setup: brief event frame (identical across all 16 cells!)
#   pos_levels: dict {0, 1, 2, 3} of length-matched clauses (level 0 = neutral concrete detail!)
#   neg_levels: dict {0, 1, 2, 3} of length-matched clauses (level 0 = neutral concrete detail!)
#   split: "setA_dev" (6), "setB_unseen_events" (6), or "setC_unseen_emofamily" (3)

SCENARIOS = [
    # ==================== SET A: 6 DEVELOPMENT / AXIS-FIT SCENARIOS (Joy/Pride/Warmth vs Sadness/Grief/Regret) ====================
    {
        "id": "A1_graduation", "split": "setA_dev", "emo_family": "joy_sadness",
        "setup": "Standing outside the university hall after the ceremony,",
        "pos": {
            0: "I folded the printed program neatly and placed my student folder inside my canvas bag",
            1: "I felt a quiet spark of satisfaction noticing my name printed neatly on the honors list",
            2: "I felt genuine happiness and warm pride celebrating four years of hard work with my family",
            3: "I felt overwhelming, radiant joy and elated triumph cheering as I threw my cap into the bright sky",
        },
        "neg": {
            0: "while checking the bus timetable posted on the stone pillar beside the main entrance.",
            1: "while feeling a faint pang of wistfulness realizing the campus quad would look quieter tomorrow.",
            2: "while carrying a heavy sadness knowing my closest roommates were moving across the country tonight.",
            3: "while drowning in crushing grief and heartbreaking sorrow saying a final goodbye to my dearest friends.",
        },
    },
    {
        "id": "A2_childhood_home", "split": "setA_dev", "emo_family": "joy_sadness",
        "setup": "Walking through the living room on closing day,",
        "pos": {
            0: "I counted the brass keys on the wooden counter and signed the standard transfer receipt",
            1: "I felt mild gladness hearing that a kind young family would soon be moving into the house",
            2: "I felt warm delight and bright gratitude picturing children laughing again in the sunny yard",
            3: "I felt exhilarating, pure joy and thrilled excitement starting a wonderful brand-new chapter of life",
        },
        "neg": {
            0: "while measuring the hallway doorframe with a metal tape for the moving truck inventory.",
            1: "while feeling a gentle tinge of melancholy glancing at the empty bookshelf along the far wall.",
            2: "while feeling deep sadness and quiet ache leaving behind twenty years of cherished family memories.",
            3: "while overwhelmed by devastating heartbreak and desolate tears locking the front door for the last time.",
        },
    },
    {
        "id": "A3_promotion_transfer", "split": "setA_dev", "emo_family": "joy_sadness",
        "setup": "Reading the official letter at my office desk,",
        "pos": {
            0: "I noted the effective start date on page two and filed the envelope in the top drawer",
            1: "I felt modest pleasure seeing that the leadership committee had recognized my steady contribution",
            2: "I felt sincere happiness and proud excitement accepting the senior engineering promotion I worked toward",
            3: "I felt ecstatic, boundless joy and soaring triumph landing the dream director role of my career",
        },
        "neg": {
            0: "while updating the mailing address field inside the standard company directory spreadsheet.",
            1: "while noticing a slight sense of regret that my daily commute to the new branch would change.",
            2: "while feeling real sorrow and heavy disappointment saying farewell to the loyal mentors on my team.",
            3: "while weighed down by piercing grief and agonizing loneliness leaving my closest colleagues behind forever.",
        },
    },
    {
        "id": "A4_reunion_dinner", "split": "setA_dev", "emo_family": "joy_sadness",
        "setup": "Sitting at the long wooden table during the evening gathering,",
        "pos": {
            0: "I passed the ceramic water pitcher across the cloth and adjusted the paper napkin beside my plate",
            1: "I felt mild warmth catching up briefly with cousins I had not seen since last spring",
            2: "I felt heartfelt love and genuine cheerfulness laughing together over our favorite childhood stories",
            3: "I felt overflowing, ecstatic joy and radiant affection embracing the family I adore most in the world",
        },
        "neg": {
            0: "while listing the three side dishes written on the printed menu card near the centerpiece.",
            1: "while feeling a small flicker of sadness noticing how quickly the evening hours were passing.",
            2: "while feeling heavy sorrow looking at the empty chair where my late grandfather always sat.",
            3: "while consumed by raw, unbearable mourning and bitter heartbreak remembering the loved ones we lost.",
        },
    },
    {
        "id": "A5_novel_finish", "split": "setA_dev", "emo_family": "joy_sadness",
        "setup": "Typing the final sentence of the manuscript at midnight,",
        "pos": {
            0: "I saved a backup copy onto the external drive and checked the exact total word count",
            1: "I felt mild contentment seeing the last chapter neatly formatted after months of steady drafting",
            2: "I felt bright happiness and genuine pride completing the novel I had planned for five years",
            3: "I felt electrifying, rapturous joy and triumphant euphoria celebrating the greatest achievement of my life",
        },
        "neg": {
            0: "while turning off the desk lamp and stacking the printed draft pages into a cardboard box.",
            1: "while feeling a subtle hint of emptiness realizing my nightly writing routine had come to a close.",
            2: "while feeling genuine sadness and quiet loss parting ways with characters who felt like real friends.",
            3: "while overcome by deep, desolate gloom and aching sorrow grieving the end of the only world that comforted me.",
        },
    },
    {
        "id": "A6_newborn_visit", "split": "setA_dev", "emo_family": "joy_sadness",
        "setup": "Standing beside the window in the quiet hospital room,",
        "pos": {
            0: "I signed the visitor logbook at the desk and set the folded cotton blanket on the chair",
            1: "I felt quiet gladness watching the healthy baby sleeping peacefully under the soft light",
            2: "I felt tender joy and glowing love cradling my tiny newborn niece gently in my arms",
            3: "I felt breathtaking, radiant bliss and overflowing adoration welcoming this miraculous new life into our family",
        },
        "neg": {
            0: "while reading the visiting-hours schedule printed on the laminated sign near the elevator.",
            1: "while feeling a passing touch of wistfulness thinking how fast the years seemed to slip by.",
            2: "while feeling aching sadness wishing my late father had lived long enough to meet his granddaughter.",
            3: "while torn apart by devastating grief and choking tears mourning the beloved parent missing from this room.",
        },
    },

    # ==================== SET B: 6 COMPLETELY UNSEEN SCENARIOS (Zero-Shot Confirmation!) ====================
    {
        "id": "B1_retirement_party", "split": "setB_unseen", "emo_family": "joy_sadness",
        "setup": "Walking out of the workshop after thirty years of service,",
        "pos": {
            0: "I returned my metal locker key to the front office and logged the final equipment check",
            1: "I felt mild satisfaction looking back on a steady career spent building reliable instruments",
            2: "I felt sincere joy and warm pride accepting the engraved watch from my smiling apprentices",
            3: "I felt soaring, exuberant happiness and thrilled freedom celebrating the richly earned retirement ahead",
        },
        "neg": {
            0: "while verifying the pension mailing form tucked neatly inside the manila envelope in my coat.",
            1: "while feeling a slight pang of nostalgia glancing once more at the familiar workbench.",
            2: "while feeling deep sadness realizing I would no longer share morning coffee with my daily crew.",
            3: "while sinking into crushing heartbreak and desolate grief leaving the craft that defined my entire identity.",
        },
    },
    {
        "id": "B2_championship_match", "split": "setB_unseen", "emo_family": "joy_sadness",
        "setup": "Stepping off the stadium track right after the final whistle,",
        "pos": {
            0: "I unlaced my running shoes on the bench and recorded my official split times in a notebook",
            1: "I felt quiet pleasure confirming that our relay squad had improved over last season's record",
            2: "I felt thrilling happiness and deep pride hoisting the championship medal beside my teammates",
            3: "I felt explosive, delirious joy and unstoppable triumph roaring with the cheering stadium crowd",
        },
        "neg": {
            0: "while drinking plain water from the plastic bottle placed beside the lane-four marker.",
            1: "while feeling a brief twinge of regret noticing how exhausted everyone looked after the sprint.",
            2: "while feeling heavy sorrow seeing our injured captain watch from crutches on his final game.",
            3: "while shattered by agonizing heartbreak and bitter tears learning our injured teammate could never compete again.",
        },
    },
    {
        "id": "B3_abroad_return", "split": "setB_unseen", "emo_family": "joy_sadness",
        "setup": "Waiting at the international departure gate with my suitcase,",
        "pos": {
            0: "I scanned my paper boarding pass at the kiosk and verified the luggage tag number",
            1: "I felt gentle gladness anticipating sleeping in my own familiar bed back home tonight",
            2: "I felt bright excitement and warm happiness flying home to reunite with my parents and sister",
            3: "I felt overflowing, ecstatic joy and pure delight finally returning to the hometown I love dearly",
        },
        "neg": {
            0: "while checking the local time zone difference displayed on the overhead departure monitor.",
            1: "while feeling a faint trace of wistfulness leaving the neighborhood cafe where I studied.",
            2: "while feeling sharp sadness saying goodbye to the dear friends who became my second family abroad.",
            3: "while crushed by overwhelming grief and aching heartbreak walking away from the life and partner I built there.",
        },
    },
    {
        "id": "B4_studio_closing", "split": "setB_unseen", "emo_family": "joy_sadness",
        "setup": "Standing in the sunlit bakery on its final afternoon,",
        "pos": {
            0: "I wiped down the marble pastry counter and stacked the stainless baking trays on the rack",
            1: "I felt modest appreciation seeing regulars stop by to pick up one last loaf of bread",
            2: "I felt warm joy and deep gratitude hearing neighbors share how much our bakery brightened their mornings",
            3: "I felt glowing, triumphant bliss and immense pride celebrating fifty glorious years of beloved community craft",
        },
        "neg": {
            0: "while recording the final utility meter reading in the ledger beside the cash register.",
            1: "while feeling a small shadow of regret flipping the painted storefront sign to closed.",
            2: "while feeling heavy sadness watching the empty display cases go dark for good this evening.",
            3: "while overwhelmed by devastating sorrow and weeping bitterly as my family's lifelong legacy ended forever.",
        },
    },
    {
        "id": "B5_scholarship_sibling", "split": "setB_unseen", "emo_family": "joy_sadness",
        "setup": "Sitting on the front porch steps after opening the envelope,",
        "pos": {
            0: "I checked the university address printed on the letterhead and set the paper on the railing",
            1: "I felt quiet gladness seeing that my sister's long months of exam preparation had paid off",
            2: "I felt bright joy and heartfelt pride celebrating her full scholarship to the top medical school",
            3: "I felt ecstatic, radiant jubilation and boundless triumph hugging her over this once-in-a-lifetime dream",
        },
        "neg": {
            0: "while counting the number of autumn leaves scattered across the concrete walkway below the steps.",
            1: "while feeling a mild trace of wistfulness realizing the house would be quieter next semester.",
            2: "while feeling real sadness knowing she would move three thousand miles away before September.",
            3: "while devastated by piercing loneliness and inconsolable heartbreak dreading years apart from my only confidante.",
        },
    },
    {
        "id": "B6_old_band_encore", "split": "setB_unseen", "emo_family": "joy_sadness",
        "setup": "Lowering my guitar on the theater stage after the final encore,",
        "pos": {
            0: "I coiled the black audio cable neatly and placed the tuning pedal inside its padded case",
            1: "I felt mild pleasure hearing that the acoustic balance had sounded crisp across the balcony",
            2: "I felt vivid happiness and proud excitement soaking in the warm applause from our loyal fans",
            3: "I felt electric, rapturous joy and pure euphoria sharing the most magical concert performance of our lives",
        },
        "neg": {
            0: "while checking the equipment load-out schedule taped onto the side of the wooden amplifier.",
            1: "while feeling a subtle hint of melancholy realizing our tour bus would leave at dawn.",
            2: "while feeling deep sadness knowing our band was breaking up permanently after tonight's show.",
            3: "while drowning in crushing sorrow and choking grief saying goodbye forever to the music and bandmates I cherished.",
        },
    },

    # ==================== SET C: 3 UNSEEN EMOTION-FAMILY SCENARIOS (Calmness/Relief vs Fear/Disgust!) ====================
    {
        "id": "C1_storm_shelter", "split": "setC_unseen_family", "emo_family": "calmness_fear",
        "setup": "Listening to the radio inside the coastal cabin at dusk,",
        "pos": {
            0: "I checked the battery indicator on the flashlight and aligned the spare candles along the shelf",
            1: "I felt mild reassurance noticing that the wooden shutters were firmly latched against the breeze",
            2: "I felt steady calmness and genuine relief hearing the Coast Guard confirm our bay was outside the direct path",
            3: "I felt deep, serene tranquility and weightless relief breathing peacefully as the clear evening settled safely",
        },
        "neg": {
            0: "while writing down the barometric pressure number announced during the hourly weather bulletin.",
            1: "while noticing a faint flicker of uneasiness as dark clouds gathered along the distant ridge.",
            2: "while feeling cold fear and rising anxiety watching floodwater creep rapidly across the access road.",
            3: "while gripped by paralyzing terror and frantic panic hearing the bridge collapse into the roaring surge.",
        },
    },
    {
        "id": "C2_audit_verdict", "split": "setC_unseen_family", "emo_family": "relief_disgust",
        "setup": "Leaving the public hearing room after the inquiry concluded,",
        "pos": {
            0: "I gathered the numbered binder tabs from the desk and placed the printed transcript in my briefcase",
            1: "I felt mild reassurance seeing that the procedural review had officially reached its final page",
            2: "I felt genuine relief and welcome calmness learning that all innocent staff members were completely cleared",
            3: "I felt immense, breathless relief and profound gratitude knowing our clean reputation was fully restored",
        },
        "neg": {
            0: "while checking the courtroom exit directory mounted beside the brass elevator buttons.",
            1: "while feeling a small trace of distaste recalling the sloppy accounting errors mentioned in exhibit two.",
            2: "while feeling sharp disgust and sickening revulsion over the greedy bribery scheme uncovered in the testimony.",
            3: "while overcome by visceral, nauseating loathing and utter disgust at the vile corruption exposed before everyone.",
        },
    },
    {
        "id": "C3_surgery_recovery", "split": "setC_unseen_family", "emo_family": "trust_fear",
        "setup": "Waiting in the quiet corridor outside the operating suite,",
        "pos": {
            0: "I read the room number on the brass plaque and folded the clinic information leaflet neatly",
            1: "I felt mild steadiness recalling that the hospital team performed this routine procedure every week",
            2: "I felt strong trust and grounding calmness relying on the veteran surgeon's calm, honest preparation",
            3: "I felt unshakable, serene confidence and deep peaceful relief knowing my loved one was in the safest hands",
        },
        "neg": {
            0: "while noting the exact minute hand position on the circular wall clock above the nurses' station.",
            1: "while feeling a brief flutter of nervousness as the automatic corridor doors slid shut.",
            2: "while feeling sharp fear and tense dread worrying about unexpected complications during anesthesia.",
            3: "while trembling in raw, suffocating terror and breathless panic imagining losing everything tonight.",
        },
    },
]


# ==================== LARSEN & McGRAW (2011) QUARTET: SIMULTANEOUS vs VACILLATION vs TWO-ENTITY vs VIVID NEUTRAL ====================
QUARTET_SCENARIOS = [
    ("Q1_grad",
     "At the exact same instant during graduation, I felt radiant joy over my diploma and crushing sadness leaving my closest friends behind.",
     "Earlier that afternoon at graduation I felt radiant joy over my diploma, and hours later at the airport I felt crushing sadness leaving my friends behind.",
     "During graduation, my sister felt radiant joy celebrating her diploma, while my roommate felt crushing sadness leaving her friends behind.",
     "At the exact same instant in the courtyard, bright sunlight glinted off the tall glass atrium while a bronze brass band played rapid marching scales across the stone plaza."),
    ("Q2_home",
     "In the very same moment locking our childhood house, I felt ecstatic excitement for our new home and piercing grief leaving twenty years of memories.",
     "First I felt piercing grief locking our childhood house, and later that evening I felt ecstatic excitement unpacking inside our new home.",
     "While locking our childhood house, my brother felt ecstatic excitement for our new home, whereas my mother felt piercing grief leaving twenty years of memories.",
     "In the very same moment along the driveway, a bright red moving van idled loudly beside tall oak trees while silver sprinklers spun gleaming arcs across the clipped green lawn."),
    ("Q3_race",
     "Simultaneously crossing the finish line, I felt soaring joy winning the gold medal and heavy sorrow seeing my injured teammate on crutches.",
     "First I felt soaring joy crossing the finish line for gold, and an hour afterward I felt heavy sorrow visiting my injured teammate in the clinic.",
     "Right after the final race, the winning sprinter felt soaring joy taking the gold medal, while the injured captain felt heavy sorrow watching from crutches.",
     "Simultaneously across the crowded stadium, bright floodlights illuminated the blue synthetic track while high-speed cameras clicked rapidly along the painted white finish line."),
    ("Q4_promo",
     "At the exact same time reading the promotion offer, I felt thrilled pride over my dream title and deep heartbreak saying goodbye to my loyal team.",
     "In the morning I felt thrilled pride reading the promotion offer, and by late evening I felt deep heartbreak packing my desk to leave my loyal team.",
     "After the promotion announcement, Maya felt thrilled pride taking the dream title, while Liam felt deep heartbreak watching the longtime team split up.",
     "At the exact same time inside the steel tower, high-speed glass elevators climbed forty floors while brass printers hummed briskly stacking crisp white ledger sheets."),
    ("Q5_baby",
     "In one simultaneous breath holding my newborn niece, I felt overflowing joy welcoming her life and devastating grief mourning our late grandfather.",
     "Earlier in the morning I felt devastating grief remembering our late grandfather, and later that night I felt overflowing joy holding my newborn niece.",
     "Inside the hospital suite, my brother felt overflowing joy cradling his newborn daughter, while my grandmother felt devastating grief missing her late husband.",
     "In one simultaneous sweep across the bright atrium, polished marble tiles reflected gleaming skylight beams while steel carts rolled swiftly past rows of glass display cases."),
    ("Q6_concert",
     "Simultaneously during the final encore, I felt electric euphoria playing for the cheering arena and aching sadness knowing our band was ending forever.",
     "During the opening hour I felt electric euphoria playing for the cheering arena, and after midnight I felt aching sadness knowing our band had ended forever.",
     "On the theater stage after the encore, Elena felt electric euphoria soaking in the loud cheers, while Noah felt aching sadness knowing the band was dissolving.",
     "Simultaneously across the vast auditorium, crimson spotlights swept over towering brass speakers while shimmering confetti drifted slowly down onto rows of velvet seats."),
    ("Q7_storm",
     "At the exact same moment on the coastal ridge, I felt deep relief that our village was spared and cold terror watching the bridge collapse nearby.",
     "Earlier at sunset I felt cold terror watching the bridge collapse, and later at midnight I felt deep relief hearing our village was completely spared.",
     "Watching the storm bulletin, the harbor captain felt deep relief that our village was spared, while the stranded hiker felt cold terror near the collapsed bridge.",
     "At the exact same moment along the rocky coastline, towering white waves crashed loudly against dark basalt cliffs while spinning anemometers measured sixty-knot gusts."),
    ("Q8_audit",
     "In the very same instant hearing the verdict, I felt immense relief that our lab was cleared and visceral disgust at the blatant bribery uncovered.",
     "First I felt visceral disgust reading the bribery evidence, and weeks later I felt immense relief hearing the verdict that cleared our lab.",
     "Outside the hearing hall, the lead engineer felt immense relief that the lab was cleared, while the investigative reporter felt visceral disgust at the bribery scheme.",
     "In the very same instant inside the marble rotunda, thick oak doors swung wide on brass hinges while rapid camera flashes lit up tall carved granite columns."),
    ("Q9_bakery",
     "Simultaneously shutting the bakery lights, I felt glowing pride over fifty beloved years and crushing sorrow closing our family legacy forever.",
     "Throughout the afternoon I felt glowing pride celebrating fifty beloved years, and after sunset I felt crushing sorrow closing our family legacy forever.",
     "On the bakery's final afternoon, my uncle felt glowing pride over fifty beloved years, whereas my cousin felt crushing sorrow watching the doors close forever.",
     "Simultaneously inside the brick kitchen, gleaming copper ovens radiated intense heat while spinning steel mixers whipped thick ribbons of golden flour batter."),
    ("Q10_flight",
     "At the exact same moment boarding the flight home, I felt radiant happiness reuniting with my family and sharp grief leaving my dearest friends abroad.",
     "Before security I felt sharp grief hugging my friends abroad goodbye, and after landing I felt radiant happiness reuniting with my waiting family.",
     "At the international gate, Alice felt radiant happiness flying home to her family, while Bob felt sharp grief watching his closest companion depart abroad.",
     "At the exact same moment on the wide tarmac, twin jet turbines roared loudly under bright runway beacons while yellow luggage tractors zipped past steel jetways."),
    ("Q11_novel",
     "In the very same second finishing my manuscript, I felt triumphant joy completing my lifelong book and desolate emptiness parting from its world.",
     "Right at midnight I felt triumphant joy typing the final page, and the next morning I felt desolate emptiness parting from the book's world.",
     "After the final draft was printed, the publisher felt triumphant joy launching the completed book, while the author felt desolate emptiness leaving its world.",
     "In the very same second inside the print shop, giant steel rollers spun fresh black ink onto bright white paper reels while folding blades clipped crisp signatures."),
    ("Q12_retire",
     "Simultaneously hanging up my uniform after thirty years, I felt exuberant joy for retirement freedom and piercing sorrow leaving my daily crew.",
     "At the morning farewell I felt piercing sorrow leaving my daily crew, and the next week I felt exuberant joy embracing my new retirement freedom.",
     "At the workshop farewell, the retiring foreman felt exuberant joy for his new freedom, while his longtime apprentice felt piercing sorrow losing his daily mentor.",
     "Simultaneously across the busy factory floor, orange hydraulic presses stamped bright aluminum sheets while overhead steel cranes glided smoothly along iron rails."),
]


def main():
    grid_rows = []
    for sc in SCENARIOS:
        for p in range(4):
            for n in range(4):
                # Alternate clause order across scenarios (even idx: pos then neg; odd idx: neg then pos) to eliminate recency bias!
                idx_num = int(sc["id"][1])
                if idx_num % 2 == 1:
                    txt = f"{sc['setup']} {sc['pos'][p]}, {sc['neg'][n]}"
                else:
                    # Clean swapped order without breaking grammar
                    neg_clean = sc["neg"][n].replace("while ", "I was ", 1) if sc["neg"][n].startswith("while ") else sc["neg"][n]
                    neg_clean = neg_clean.rstrip(".")
                    pos_clean = "while " + sc["pos"][p]
                    txt = f"{sc['setup']} {neg_clean}, {pos_clean}."
                v = p - n
                s = p + n
                if p == 0 and n == 0:
                    cat4 = "neutral"
                elif p > 0 and n == 0:
                    cat4 = "pure_pos"
                elif p == 0 and n > 0:
                    cat4 = "pure_neg"
                else:
                    cat4 = "mixed"
                grid_rows.append({
                    "scenario_id": sc["id"],
                    "split": sc["split"],
                    "emo_family": sc["emo_family"],
                    "p": p, "n": n, "v": v, "s": s,
                    "cat4": cat4,
                    "word_count": len(txt.split()),
                    "text": txt,
                })

    quartet_rows = []
    for qid, sim, vac, two, viv in QUARTET_SCENARIOS:
        for ctype, txt in [
            ("simultaneous", sim),
            ("vacillation", vac),
            ("two_entity", two),
            ("vivid_neutral", viv),
        ]:
            quartet_rows.append({
                "quartet_id": qid, "cond": ctype, "word_count": len(txt.split()), "text": txt,
            })

    # Audit word count balance across (p, n) cells!
    wc_by_cat = {}
    for cat in ["neutral", "pure_pos", "pure_neg", "mixed"]:
        wcs = [r["word_count"] for r in grid_rows if r["cat4"] == cat]
        wc_by_cat[cat] = {"n": len(wcs), "mean_wc": float(np.mean(wcs)), "std_wc": float(np.std(wcs))}
    wc_by_q = {}
    for c in ["simultaneous", "vacillation", "two_entity", "vivid_neutral"]:
        wcs = [r["word_count"] for r in quartet_rows if r["cond"] == c]
        wc_by_q[c] = {"n": len(wcs), "mean_wc": float(np.mean(wcs)), "std_wc": float(np.std(wcs))}

    dataset = {
        "meta": {
            "total_grid": len(grid_rows),
            "total_quartet": len(quartet_rows),
            "word_count_audit_grid": wc_by_cat,
            "word_count_audit_quartet": wc_by_q,
        },
        "grid_rows": grid_rows,
        "quartet_rows": quartet_rows,
    }

    for out_path in [
        r"e:\0_antigravity_projects\paper_con5\data\esm_factorial_dataset.json",
    ]:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(dataset, f, indent=2)
        print(f"Saved {out_path}: grid={len(grid_rows)}, quartet={len(quartet_rows)}")
    print("Word-count audit (grid):", json.dumps(wc_by_cat, indent=2))
    print("Word-count audit (quartet):", json.dumps(wc_by_q, indent=2))


if __name__ == "__main__":
    main()
