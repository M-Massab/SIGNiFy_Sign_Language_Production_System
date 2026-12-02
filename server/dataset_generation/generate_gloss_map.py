import os
import re

POSE_DIR = "Processed_final_v4/norm"
OUT_FILE = "gloss_pose_map_fv4.txt"

# Regex: a token is considered metadata ONLY if:
# - it is purely digits (e.g., "16632")
# - or starts with "aug" (e.g., "aug0", "aug1")
META_TOKEN = re.compile(r"^\d+$|^aug\d*$", re.IGNORECASE)

def extract_gloss(filename):
    """
    Robust gloss extractor.
    Example:
        account_opening_form_1619520061_aug0.npy
    →  ACCOUNT OPENING FORM
    """

    base = os.path.splitext(filename)[0]
    parts = base.split("_")

    gloss_parts = []

    for p in parts:
        if META_TOKEN.match(p):
            break  # stop when metadata token begins
        gloss_parts.append(p)

    gloss = " ".join(gloss_parts).upper()
    return gloss


def build_map():
    npy_files = sorted([f for f in os.listdir(POSE_DIR) if f.endswith(".npy")])

    if not npy_files:
        print(f"No .npy files found in {POSE_DIR}/")
        return

    with open(OUT_FILE, "w", encoding="utf-8") as f:
        for fname in npy_files:
            gloss = extract_gloss(fname)
            f.write(f"{gloss},{fname}\n")

    print(f"Generated {OUT_FILE} with {len(npy_files)} entries.")


if __name__ == "__main__":
    build_map()
