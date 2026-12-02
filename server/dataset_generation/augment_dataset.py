"""
Full Vocabulary PSL Augmentation
==================================
Uses ALL signs from the dataset, not just 22 seed words.
Every sign gets guaranteed minimum appearances in combos.
Hard signs (from eval) get extra appearances.

Strategy
---------
1. Categorize all 526 signs into semantic groups
2. Guarantee MIN_REPS combos per sign (hard signs get 2x)
3. PSL Topic-Comment sentence templates
4. Cosine blending between signs
5. Coverage report at the end

Usage
-----
  python augment_full.py
"""

import os
import random
import argparse
import numpy as np
from collections import defaultdict

# ── paths ──────────────────────────────────────────────────────────────────────
POSE_DIR  = "Processed_final_v4/norm"
MAP_FILE  = "gloss_pose_map_fv4.txt"
OUT_FILE  = "gloss_pose_map_augmented_v3.txt"
OUT_DIR   = "Processed_final_v4/norm"

N_COMBOS     = 8000
MIN_REPS     = 4       # every sign appears at least this many times
BLEND_FRAMES = 8
RANDOM_SEED  = 42

# ── worst performers from eval — get 2x MIN_REPS ──────────────────────────────
HARD_SIGNS = {
    "FLY", "SCHEDULE", "FREE", "NEAR", "DRESS", "DISCUSS",
    "PHARMACY", "AVERAGE", "EFFECT", "DEMOCRACY", "ABSOLUTE",
    "DOCUMENTARY", "FUNCTION", "STRATEGY", "CONSTITUTION",
    "DICTATORSHIP", "CIVILIAN", "PROVINCIAL GOVERNMENT",
}

# ══════════════════════════════════════════════════════════════════════════════
# Full vocabulary categorization
# Every sign from the gloss map assigned to a semantic category
# ══════════════════════════════════════════════════════════════════════════════

PRONOUNS = [
    "I", "YOU", "WE", "THEY", "HE", "SHE",
    "MY", "YOUR", "OUR", "US", "THEM", "MINE", "YOURS",
]

TIME_WORDS = [
    "TODAY", "YESTERDAY", "TOMORROW", "NOW", "MORNING", "EVENING",
    "NIGHT", "DAWN", "WEEK", "MONTH", "YEAR", "HOUR", "MINUTE",
    "ALWAYS", "NEVER", "SOMETIMES", "OFTEN", "USUALLY", "DAILY",
    "MONTHLY", "EARLY", "LATE", "BEFORE", "AFTER", "SOON",
    "TONIGHT", "ONCE", "TWICE", "ALREADY", "YET",
    "MONDAY", "TUESDAY", "WEDNESDAY", "THURSDAY", "FRIDAY",
    "SATURDAY", "SUNDAY",
    "JANUARY", "FEBRUARY", "MARCH", "APRIL", "MAY", "JUNE",
    "JULY", "AUGUST", "SEPTEMBER", "OCTOBER", "NOVEMBER", "DECEMBER",
    "CENTURY", "DAY",
]

PLACES = [
    "HOME", "OFFICE", "SCHOOL", "HOSPITAL", "MARKET", "BANK",
    "RESTAURANT", "UNIVERSITY", "LIBRARY", "PARK", "PHARMACY",
    "CLINIC", "COLLEGE", "MALL", "MUSEUM", "STADIUM", "CAFE",
    "BAKERY", "HOTEL", "SHOP", "CAMPUS", "CLASSROOM", "LABORATORY",
    "EMERGENCY ROOM", "DOCTORS OFFICE", "BEAUTY SALON",
    "BOOK STORE", "CLOTHING STORE", "GENERAL STORE", "GROCERY STORE",
    "BUS STATION", "TRAIN STATION", "AIRPORT", "DEPARTURE LOUNGE",
    "WAITING AREA", "GATE", "GARDEN", "BALCONY",
    "MOSQUE", "NATIONAL ASSEMBLY", "INSTITUTE",
]

VERBS = [
    "GO", "COME", "EAT", "DRINK", "SLEEP", "WORK", "STUDY",
    "KNOW", "NEED", "WANT", "HELP", "CALL", "BUY", "PAY",
    "WAIT", "ASK", "GIVE", "TAKE", "SEE", "MEET", "FINISH",
    "START", "DISCUSS", "FLY", "RUN", "WALK", "READ", "WRITE",
    "LEARN", "TEACH", "SPEAK", "TALK", "TELL", "SAY", "EXPLAIN",
    "DESCRIBE", "DEFINE", "SHOW", "MAKE", "BUILD", "DEVELOP",
    "IMPROVE", "PROVIDE", "INCLUDE", "JOIN", "PARTICIPATE",
    "PERFORM", "PRACTICE", "PRESENT", "SHARE", "SEND", "REPLY",
    "RETURN", "TRANSFER", "WITHDRAW", "DEPOSIT", "SELL", "BUY",
    "CARRY", "MOVE", "SIT", "STAND", "STAY", "LIVE", "DIE",
    "WIN", "LOSE", "PASS", "FAIL", "THINK", "OBEY", "ALLOW",
    "PROTECT", "ESCAPE", "SURVIVE", "CELEBRATE", "ENJOY", "SMILE",
    "PRAY", "VOTE", "CLAIM", "CHARGE", "ORDER", "DEAL", "SUPPLY",
    "WASH (FACE)", "WASH (CLOTHES)", "WASH (DISHES)",
    "READ", "WRITE", "TYPE", "FILE", "REPORT",
    "LOCK", "RIDE", "FEED", "FILL (LIQUID)", "FALL",
    "INTRODUCE", "FORGET", "FORGIVE", "HAPPEN",
    "LET", "LIKE", "LOVE", "HURT (EMOTION)",
    "BECOME", "EXIST", "SEEM", "DO", "BE",
    "CHECK-IN", "TAKEOFF", "LANDING",
    "GO OUT", "BREAK", "RENEW", "SHIFT",
]

NOUNS = [
    "WATER", "FOOD", "MONEY", "BOOK", "MEDICINE", "PHONE",
    "TICKET", "FORM", "LETTER", "DOCUMENT", "SCHEDULE",
    "APPOINTMENT", "EXAM", "ASSIGNMENT", "CLASS", "COURSE",
    "FAMILY", "FRIEND", "DOCTOR", "TEACHER", "STUDENT",
    "SALARY", "LOAN", "BILL", "TAX", "ACCOUNT", "BALANCE",
    "INVESTMENT", "PROFIT", "BUSINESS", "CONTRACT", "JOB",
    "CAREER", "EMPLOYEE", "CUSTOMER", "SERVICE", "PRICE",
    "COST", "DOLLAR", "PAKISTANI RUPEE",
    "PASSPORT", "VISA", "TICKET", "LUGGAGE", "BOARDING CARD",
    "DEBIT CARD", "CREDIT CARD", "CHEQUE",
    "BANK ACCOUNT", "ACCOUNT OPENING FORM", "BILL PAYMENT",
    "MONEY TRANSACTION", "TELEPHONE NUMBER", "CELL NUMBER",
    "NIC (NATIONAL IDENTITY CARD)", "PASSWORD",
    "NOTEBOOK", "TEXTBOOK", "PENCIL", "PAGE", "SYLLABUS",
    "TIMETABLE", "PRESENTATION", "PROJECT", "CERTIFICATE",
    "BREAKFAST", "LUNCH", "DINNER", "BIRYANI", "KORMA",
    "ROTI", "RICE", "BREAD", "BEEF", "MUTTON", "EGGS",
    "MILK", "TEA", "JUICE", "COKE", "WATER", "CHOCOLATE",
    "PIZZA", "BURGER", "SANDWICH", "CHICKEN TIKKA",
    "COOKING OIL", "CALORIES",
    "FEVER", "COUGH", "HEADACHE", "ALLERGY", "ASTHMA",
    "DIABETES", "CANCER", "BLOOD PRESSURE", "INFECTION",
    "DIAGNOSIS", "DOSE", "VACCINE", "ANTIBIOTIC", "INSULIN",
    "SURGERY", "BANDAGE", "BLOOD TYPE", "XRAY", "MRI",
    "FIRST AID BOX", "BED REST", "BALANCED DIET",
    "FOOD POISONING", "DENGUE FEVER", "CHICKENPOX", "FLU",
    "PARALYSIS", "DISEASE", "DEFICIENCY", "DIET",
    "VITAMIN", "DISCHARGE (HOSPITAL)",
    "EDUCATION", "HISTORY", "CHEMISTRY", "PHYSICS",
    "ENGINEERING", "ENGLISH",
    "ELECTION", "VOTE", "CONSTITUTION", "DEMOCRACY",
    "HUMAN RIGHTS", "POLITICAL PARTIES", "FLAG",
    "COMMITTEE", "COMMUNITY", "SOCIETY", "DEPARTMENT",
    "NATIONALITY", "REPRESENTATIVE", "SENATE",
    "UNION COUNCILS", "TEHSIL", "RESCUE",
    "TRAFFIC", "ELECTRICITY", "WAPDA",
    "DRAMA", "DOCUMENTARY", "KEY", "DOOR", "ROOF", "WALL",
    "CLOSET", "DESK", "GARDEN", "GATE",
    "IDEA", "OPINION", "THOUGHT", "REASON", "EXAMPLE",
    "INFORMATION", "RESOURCE", "RESPONSE", "SITUATION",
    "CONDITION", "PROCESS", "STRATEGY", "FUNCTION",
    "EFFECT", "DIFFERENCE", "DISTANCE", "HEIGHT",
    "DEMAND", "SUPPLY", "STATUS", "REPORT",
    "MESSAGE", "QUESTION", "ANSWER",
    "INSURANCE", "SPECIALIST",
]

DESCRIPTORS = [
    "GOOD", "BAD", "BIG", "SMALL", "NEAR", "FAR", "FREE",
    "BUSY", "TIRED", "HAPPY", "SICK", "READY", "IMPORTANT",
    "EXPENSIVE", "CHEAP", "DIFFICULT", "EASY", "NEW", "OLD",
    "AVERAGE", "HARD", "HIGH", "SMART", "SPECIAL", "PERFECT",
    "BEAUTIFUL", "DELICIOUS", "BORING", "CAREFUL", "HELPFUL",
    "DIRTY", "EARLY", "LAZY", "LATE", "SAFE", "POOR", "PUBLIC",
    "PUNCTUAL", "QUIET", "MEANINGFUL", "INTENSE", "FLUENT",
    "FAMILIAR", "FALSE", "IMPOSSIBLE", "POSSIBLE", "PROFESSIONAL",
    "ABSOLUTE", "AUTOMATIC", "FIRM", "FINAL", "SPECIAL",
    "NATIONAL", "CIVIL", "PRIVATE (COMPANY)", "DAILY",
    "FOLLOWING", "EACH", "FEW", "ANY", "TOGETHER",
    "EASILY", "LITERALLY", "REGULARLY", "USUALLY",
    "ALMOST", "ALWAYS", "AROUND", "ASIDE", "TWICE",
    "ONCE", "OFTEN", "EVER", "EVERYWHERE", "TOO",
    "HOWEVER", "HENCE", "INSTEAD", "MIGHT", "MAYBE",
    "ALSO", "ALREADY", "YET",
]

QUESTION_WORDS = [
    "WHAT", "WHERE", "WHEN", "WHO", "WHY", "HOW",
    "HOW MUCH", "HOW OLD ARE YOU", "HOW ARE YOU",
    "HOW DO YOU FEEL", "WHICH", "WHOSE",
]

GREETINGS = [
    "HELLO", "GOODBYE", "THANK YOU", "SORRY", "PLEASE",
    "WELCOME", "WELL DONE", "GOOD MORNING", "GOOD AFTERNOON",
    "SEE YOU LATER",
]

MEDICAL = [
    "FEVER", "COUGH", "HEADACHE", "SICK", "ALLERGY",
    "HOSPITAL", "CLINIC", "DOCTOR", "MEDICINE", "DOSE",
    "DIAGNOSIS", "SURGERY", "INFECTION", "VACCINE",
    "ANTIBIOTIC", "SPECIALIST", "EMERGENCY ROOM",
    "BLOOD PRESSURE", "DIABETES", "ASTHMA", "CANCER",
    "FLU", "FOOD POISONING", "DENGUE FEVER",
]

BANKING = [
    "BANK", "ACCOUNT", "MONEY", "LOAN", "CREDIT CARD",
    "DEBIT CARD", "CHEQUE", "WITHDRAW", "TRANSFER",
    "BALANCE", "SALARY", "PAY", "TAX", "INVESTMENT",
    "BILL PAYMENT", "MONEY TRANSACTION", "ATM (AUTOMATED TELLER MACHINE)",
    "PAKISTANI RUPEE", "DOLLAR", "ISLAMIC BANKING",
]

EDUCATION = [
    "SCHOOL", "COLLEGE", "UNIVERSITY", "CLASSROOM", "STUDY",
    "EXAM", "ASSIGNMENT", "HOMEWORK", "TEXTBOOK", "NOTEBOOK",
    "TEACHER", "STUDENT", "CLASS", "COURSE", "SYLLABUS",
    "TIMETABLE", "PASS", "FAIL", "LEARN", "READ", "WRITE",
    "CHEMISTRY", "PHYSICS", "ENGINEERING", "HISTORY", "ENGLISH",
    "CERTIFICATE", "CAMPUS", "LIBRARY",
]

FOOD = [
    "BREAKFAST", "LUNCH", "DINNER", "BIRYANI", "KORMA",
    "ROTI", "RICE", "BREAD", "BEEF", "MUTTON", "EGGS",
    "MILK", "TEA", "JUICE", "COKE", "CHOCOLATE", "PIZZA",
    "BURGER", "SANDWICH", "CHICKEN TIKKA", "COOKING OIL",
]

TRAVEL = [
    "AIRPORT", "PASSPORT", "TICKET", "LUGGAGE", "FLIGHT ATTENDANT",
    "CHECK-IN", "TAKEOFF", "LANDING", "BOARDING CARD",
    "CUSTOMS", "IMMIGRATION", "SECURITY CHECK", "SEAT BELT",
    "RUNWAY", "ECONOMY CLASS", "BUSINESS CLASS",
    "BUS STATION", "TRAIN STATION", "ARRIVAL", "DEPARTURE LOUNGE",
    "BODY SEARCH", "FLIGHT DELAYED", "FLIGHT ON TIME",
    "AIRPLANE", "PASSENGER",
]

POLITICS = [
    "DEMOCRACY", "ELECTION", "VOTE", "CONSTITUTION",
    "HUMAN RIGHTS", "POLITICAL PARTIES", "FLAG",
    "NATIONAL ASSEMBLY", "SENATE", "COMMITTEE",
    "DICTATORSHIP", "CIVILIAN", "PROVINCIAL GOVERNMENT",
    "MEMBER OF PARLIAMENT", "FEDERAL MINISTER", "MNA",
    "UNION COUNCILS", "TEHSIL", "IMRAN KHAN",
    "ALTAF HUSSAIN", "ASIF ALI ZARDARI",
    "ISLAMABAD CAPITAL TERRITORY",
    "PTI", "PPP", "PML", "FIA",
]

# ── helper ─────────────────────────────────────────────────────────────────────
def rc(lst, gloss_map):
    """Random choice from list, filtered to signs that exist in gloss_map."""
    available = [w for w in lst if w in gloss_map]
    if not available:
        return None
    return random.choice(available)


def cosine_blend(A, B, steps=BLEND_FRAMES):
    last, first = A[-1], B[0]
    blend = [
        last + (first - last) * 0.5 * (1 - np.cos(np.pi * i / (steps + 1)))
        for i in range(1, steps + 1)
    ]
    return np.concatenate([A, np.stack(blend), B], axis=0)


def load_seq(fname):
    return np.load(os.path.join(POSE_DIR, fname)).astype(np.float32)


# ══════════════════════════════════════════════════════════════════════════════
# PSL sentence templates — Topic-Comment structure
# Each template returns a list of glosses or None values (filtered later)
# ══════════════════════════════════════════════════════════════════════════════

def get_templates(gloss_map):
    m = gloss_map  # shorthand

    def r(lst): return rc(lst, m)

    return [
        # ── basic statements ──────────────────────────────────────────────────
        lambda: [r(PRONOUNS), r(VERBS)],
        lambda: [r(PRONOUNS), r(VERBS), r(NOUNS)],
        lambda: [r(PRONOUNS), r(PLACES), r(VERBS)],
        lambda: [r(PRONOUNS), r(DESCRIPTORS)],
        lambda: [r(PRONOUNS), r(NOUNS), r(DESCRIPTORS)],
        lambda: [r(NOUNS), r(DESCRIPTORS)],

        # ── time-fronted (PSL prefers time at start) ──────────────────────────
        lambda: [r(TIME_WORDS), r(PRONOUNS), r(VERBS)],
        lambda: [r(TIME_WORDS), r(PRONOUNS), r(VERBS), r(NOUNS)],
        lambda: [r(TIME_WORDS), r(PRONOUNS), r(PLACES), r(VERBS)],
        lambda: [r(TIME_WORDS), r(NOUNS), r(VERBS)],
        lambda: [r(TIME_WORDS), r(PRONOUNS), r(DESCRIPTORS)],
        lambda: [r(TIME_WORDS), r(VERBS), r(NOUNS)],

        # ── place-fronted ─────────────────────────────────────────────────────
        lambda: [r(PLACES), r(PRONOUNS), r(VERBS)],
        lambda: [r(PLACES), r(VERBS), r(NOUNS)],
        lambda: [r(PLACES), r(NOUNS), r(DESCRIPTORS)],

        # ── questions (question word at end in PSL) ───────────────────────────
        lambda: [r(PRONOUNS), r(VERBS), r(QUESTION_WORDS)],
        lambda: [r(PRONOUNS), r(PLACES), r(QUESTION_WORDS)],
        lambda: [r(NOUNS), r(QUESTION_WORDS)],
        lambda: [r(PRONOUNS), r(NOUNS), r(QUESTION_WORDS)],
        lambda: [r(TIME_WORDS), r(PRONOUNS), r(VERBS), r(QUESTION_WORDS)],

        # ── domain-specific: medical ──────────────────────────────────────────
        lambda: [r(PRONOUNS), r(MEDICAL), r(VERBS)],
        lambda: [r(TIME_WORDS), r(PRONOUNS), r(MEDICAL)],
        lambda: [r(PRONOUNS), r(MEDICAL), r(DESCRIPTORS)],
        lambda: [r(MEDICAL), r(PRONOUNS), r(VERBS)],
        lambda: [r(PLACES), r(PRONOUNS), r(MEDICAL), r(VERBS)],

        # ── domain-specific: education ────────────────────────────────────────
        lambda: [r(TIME_WORDS), r(PRONOUNS), r(EDUCATION), r(VERBS)],
        lambda: [r(PRONOUNS), r(EDUCATION), r(VERBS)],
        lambda: [r(PRONOUNS), r(EDUCATION), r(DESCRIPTORS)],
        lambda: [r(EDUCATION), r(DESCRIPTORS)],
        lambda: [r(PRONOUNS), r(EDUCATION), r(NOUNS), r(VERBS)],

        # ── domain-specific: banking ──────────────────────────────────────────
        lambda: [r(PRONOUNS), r(BANKING), r(VERBS)],
        lambda: [r(TIME_WORDS), r(PRONOUNS), r(BANKING), r(VERBS)],
        lambda: [r(BANKING), r(PRONOUNS), r(VERBS)],
        lambda: [r(PRONOUNS), r(BANKING), r(DESCRIPTORS)],

        # ── domain-specific: food ─────────────────────────────────────────────
        lambda: [r(PRONOUNS), r(FOOD), r(VERBS)],
        lambda: [r(TIME_WORDS), r(PRONOUNS), r(FOOD), r(VERBS)],
        lambda: [r(FOOD), r(DESCRIPTORS)],
        lambda: [r(PLACES), r(FOOD), r(VERBS)],

        # ── domain-specific: travel ───────────────────────────────────────────
        lambda: [r(TIME_WORDS), r(PRONOUNS), r(TRAVEL), r(VERBS)],
        lambda: [r(PRONOUNS), r(TRAVEL), r(VERBS)],
        lambda: [r(TRAVEL), r(DESCRIPTORS)],

        # ── domain-specific: politics ─────────────────────────────────────────
        lambda: [r(POLITICS), r(VERBS), r(NOUNS)],
        lambda: [r(PRONOUNS), r(POLITICS), r(DESCRIPTORS)],
        lambda: [r(TIME_WORDS), r(POLITICS), r(VERBS)],

        # ── greetings + context ───────────────────────────────────────────────
        lambda: [r(GREETINGS), r(PRONOUNS), r(VERBS)],
        lambda: [r(GREETINGS), r(NOUNS), r(DESCRIPTORS)],

        # ── four-word complex ─────────────────────────────────────────────────
        lambda: [r(TIME_WORDS), r(PRONOUNS), r(PLACES), r(NOUNS)],
        lambda: [r(PRONOUNS), r(TIME_WORDS), r(VERBS), r(DESCRIPTORS)],
        lambda: [r(PLACES), r(TIME_WORDS), r(PRONOUNS), r(VERBS)],
        lambda: [r(TIME_WORDS), r(PRONOUNS), r(MEDICAL), r(DESCRIPTORS)],
        lambda: [r(PRONOUNS), r(EDUCATION), r(TIME_WORDS), r(VERBS)],
    ]


# ══════════════════════════════════════════════════════════════════════════════
# Forced coverage — ensures every sign appears MIN_REPS times
# ══════════════════════════════════════════════════════════════════════════════

def get_sign_category(gloss):
    """Returns which category list a sign belongs to."""
    for name, lst in [
        ("pronoun",    PRONOUNS),
        ("time",       TIME_WORDS),
        ("place",      PLACES),
        ("verb",       VERBS),
        ("noun",       NOUNS),
        ("descriptor", DESCRIPTORS),
        ("question",   QUESTION_WORDS),
        ("greeting",   GREETINGS),
        ("medical",    MEDICAL),
        ("banking",    BANKING),
        ("education",  EDUCATION),
        ("food",       FOOD),
        ("travel",     TRAVEL),
        ("politics",   POLITICS),
    ]:
        if gloss in lst:
            return name
    return "unknown"


def build_forced_sentence(gloss, gloss_map):
    """Build a PSL sentence that includes this specific gloss."""
    def r(lst): return rc(lst, gloss_map)
    cat = get_sign_category(gloss)

    options = {
        "pronoun":    [
            [gloss, r(VERBS)],
            [r(TIME_WORDS), gloss, r(VERBS)],
            [gloss, r(PLACES), r(VERBS)],
        ],
        "time":       [
            [gloss, r(PRONOUNS), r(VERBS)],
            [gloss, r(NOUNS), r(DESCRIPTORS)],
            [gloss, r(PRONOUNS), r(PLACES), r(VERBS)],
        ],
        "place":      [
            [gloss, r(PRONOUNS), r(VERBS)],
            [r(TIME_WORDS), gloss, r(VERBS)],
            [r(PRONOUNS), gloss, r(VERBS)],
        ],
        "verb":       [
            [r(PRONOUNS), gloss],
            [r(TIME_WORDS), r(PRONOUNS), gloss],
            [r(PRONOUNS), gloss, r(NOUNS)],
            [r(PRONOUNS), gloss, r(PLACES)],
        ],
        "noun":       [
            [r(PRONOUNS), r(VERBS), gloss],
            [r(TIME_WORDS), r(PRONOUNS), r(VERBS), gloss],
            [gloss, r(DESCRIPTORS)],
            [r(PRONOUNS), gloss, r(VERBS)],
        ],
        "descriptor": [
            [r(PRONOUNS), gloss],
            [r(NOUNS), gloss],
            [r(TIME_WORDS), r(PRONOUNS), gloss],
        ],
        "medical":    [
            [r(PRONOUNS), gloss, r(VERBS)],
            [r(PLACES), r(PRONOUNS), gloss],
            [r(PRONOUNS), gloss, r(DESCRIPTORS)],
        ],
        "banking":    [
            [r(PRONOUNS), gloss, r(VERBS)],
            [r(TIME_WORDS), r(PRONOUNS), gloss],
            [r(PRONOUNS), gloss, r(DESCRIPTORS)],
        ],
        "education":  [
            [r(PRONOUNS), gloss, r(VERBS)],
            [r(TIME_WORDS), r(PRONOUNS), gloss],
            [gloss, r(DESCRIPTORS)],
        ],
        "food":       [
            [r(PRONOUNS), r(VERBS), gloss],
            [r(TIME_WORDS), r(PRONOUNS), r(VERBS), gloss],
            [gloss, r(DESCRIPTORS)],
        ],
        "travel":     [
            [r(PRONOUNS), gloss, r(VERBS)],
            [r(TIME_WORDS), r(PRONOUNS), gloss],
        ],
        "politics":   [
            [gloss, r(VERBS), r(NOUNS)],
            [r(PRONOUNS), gloss, r(DESCRIPTORS)],
        ],
        "greeting":   [
            [gloss, r(PRONOUNS), r(VERBS)],
            [gloss, r(NOUNS), r(DESCRIPTORS)],
        ],
        "question":   [
            [r(PRONOUNS), r(VERBS), gloss],
            [r(PRONOUNS), r(PLACES), gloss],
        ],
    }

    choices = options.get(cat, [
        [r(PRONOUNS), gloss],
        [r(TIME_WORDS), gloss],
        [gloss, r(VERBS)],
    ])

    # try each option until we get one with >= 2 valid glosses
    random.shuffle(choices)
    for sentence in choices:
        valid = [g for g in sentence if g is not None and g in gloss_map]
        if len(valid) >= 2 and gloss in valid:
            return valid

    # fallback: pair with the most common word
    return [gloss, "GO"] if "GO" in gloss_map else None


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def generate(n_combos=N_COMBOS, min_reps=MIN_REPS):
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    # load original map
    gloss_map = {}
    with open(MAP_FILE) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",", 1)
            if len(parts) == 2:
                gloss_map[parts[0].strip()] = parts[1].strip()

    print(f"Loaded {len(gloss_map)} original signs")

    # check category coverage
    categorized = set()
    for lst in [PRONOUNS, TIME_WORDS, PLACES, VERBS, NOUNS, DESCRIPTORS,
                QUESTION_WORDS, GREETINGS, MEDICAL, BANKING, EDUCATION,
                FOOD, TRAVEL, POLITICS]:
        for w in lst:
            if w in gloss_map:
                categorized.add(w)

    uncategorized = [g for g in gloss_map if g not in categorized
                     and not gloss_map[g].startswith("combo_")]
    print(f"Categorized   : {len(categorized)}/{len(gloss_map)} signs")
    if uncategorized:
        print(f"Uncategorized : {len(uncategorized)} signs (will still get forced combos)")

    templates = get_templates(gloss_map)

    # ── phase 1: forced combos ────────────────────────────────────────────────
    print(f"\nPhase 1: Forcing coverage for all {len(gloss_map)} signs...")
    forced_combos   = []
    appearance_count = defaultdict(int)

    real_signs = [g for g in gloss_map
                  if not gloss_map[g].startswith("combo_")]

    for gloss in real_signs:
        target = min_reps * 2 if gloss in HARD_SIGNS else min_reps
        while appearance_count[gloss] < target:
            sentence = build_forced_sentence(gloss, gloss_map)
            if sentence and len(sentence) >= 2:
                forced_combos.append(sentence)
                for w in sentence:
                    appearance_count[w] += 1
            else:
                break   # can't build sentence for this gloss, skip

    print(f"  Forced combos  : {len(forced_combos)}")
    zero_after_forced = [g for g in real_signs if appearance_count[g] == 0]
    print(f"  Still zero coverage after forced pass: {len(zero_after_forced)}")
    if zero_after_forced:
        print(f"  These signs couldn't be placed in any template:")
        for g in zero_after_forced[:20]:
            print(f"    {g}")

    # ── phase 2: random combos ────────────────────────────────────────────────
    print(f"\nPhase 2: Generating random combos...")
    random_combos = []
    attempts = 0

    while len(random_combos) < max(0, n_combos - len(forced_combos)):
        attempts += 1
        if attempts > n_combos * 15:
            break
        tmpl    = random.choice(templates)
        glosses = tmpl()
        valid   = [g for g in glosses if g is not None and g in gloss_map]
        if len(valid) >= 2:
            random_combos.append(valid)

    all_combos = forced_combos + random_combos
    random.shuffle(all_combos)
    print(f"  Random combos  : {len(random_combos)}")
    print(f"  Total combos   : {len(all_combos)}")

    # ── phase 3: write output ─────────────────────────────────────────────────
    print(f"\nPhase 3: Concatenating sequences and writing output...")
    written  = 0
    skipped  = 0

    with open(OUT_FILE, "w") as out:
        for g, f in gloss_map.items():
            out.write(f"{g},{f}\n")

        for i, glosses in enumerate(all_combos):
            valid = [g for g in glosses if g in gloss_map]
            if len(valid) < 2:
                skipped += 1
                continue
            try:
                seqs  = [load_seq(gloss_map[g]) for g in valid]
                final = seqs[0]
                for nxt in seqs[1:]:
                    final = cosine_blend(final, nxt, steps=BLEND_FRAMES)
            except Exception as e:
                skipped += 1
                continue

            fname = f"combo_{i:05d}.npy"
            np.save(os.path.join(OUT_DIR, fname), final.astype(np.float32))
            out.write(f"{' '.join(valid)},{fname}\n")

            for g in valid:
                appearance_count[g] += 1
            written += 1

            if (written) % 1000 == 0:
                print(f"  [{written}] combos written...")

    # ── coverage report ───────────────────────────────────────────────────────
    print(f"\n{'='*55}")
    print(f"  Original signs  : {len(real_signs)}")
    print(f"  Combos written  : {written}")
    print(f"  Combos skipped  : {skipped}")
    print(f"  Output          : {OUT_FILE}")
    print(f"{'='*55}")

    zero   = [g for g in real_signs if appearance_count[g] == 0]
    low    = [g for g in real_signs if 0 < appearance_count[g] < min_reps]
    good   = [g for g in real_signs if appearance_count[g] >= min_reps]

    print(f"\n  Coverage report:")
    print(f"    Zero appearances : {len(zero)}")
    print(f"    Low  (<{min_reps})       : {len(low)}")
    print(f"    Good (>={min_reps})      : {len(good)}")

    if zero:
        print(f"\n  Signs with zero coverage (add to word pools manually):")
        for g in sorted(zero):
            print(f"    {g}")

    top10 = sorted(appearance_count.items(), key=lambda x: x[1], reverse=True)[:10]
    print(f"\n  Top 10 most frequent signs in combos (check balance):")
    for g, c in top10:
        print(f"    {g:<35} {c}")

    hard_counts = [(g, appearance_count[g]) for g in HARD_SIGNS if g in gloss_map]
    hard_counts.sort(key=lambda x: x[1])
    print(f"\n  Hard sign coverage (worst performers from eval):")
    for g, c in hard_counts:
        status = "✓" if c >= min_reps else "✗"
        print(f"    {status} {g:<30} {c} appearances")

    print(f"\n✓ Done. Use '{OUT_FILE}' as GLOSS_MAP in training3.py")
    print(f"  Retrain: epochs=150, same hyperparameters as before")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_combos", type=int, default=N_COMBOS)
    parser.add_argument("--min_reps", type=int, default=MIN_REPS)
    parser.add_argument("--blend",    type=int, default=BLEND_FRAMES)
    args = parser.parse_args()
    BLEND_FRAMES = args.blend
    generate(n_combos=args.n_combos, min_reps=args.min_reps)