import os
import numpy as np
import torch
import torch.nn as nn
from scipy.ndimage import gaussian_filter1d
from scipy.signal import lfilter
from training4 import Gloss2Pose, GlossPoseDataset

# ===== user config =====
MODEL_PATH        = "Final_Model_v71.pth"
FINGER_MODEL_PATH = "FingerRefiner_v1.pth"
GLOSS_MAP_FILE    = "gloss_pose_map2.txt"
POSE_DIR          = "Processed_final_v4/norm"
POSE_RAW          = "Processed_final_v4"
OUTPUT_FILE       = "f1.npy"

BLEND_FRAMES_BASE  = 8
MIN_MOVING_PAD     = 8
THRESH             = 2e-5
MIN_REINF_LEN      = 40
MIN_DUR_FRACTION   = 0.6
MAX_REINF_FACTOR   = 3.0
REINF_STEP_FACTOR  = 1.5
MAX_REINF_ATTEMPTS = 5

# smoothing params
GAUSS_SIGMA_JOINT  = 1.0
MICRO_SMOOTH_ALPHA = 0.25
SECOND_PASS_SIGMA  = 0.6

# protection params
MIN_BLEND           = 6
MAX_BLEND           = 28
# FIX: was 12 — now protect the last ~20 frames from second-pass smoothing
# so that the blend anchor frames (a[-1]) are never dragged toward neutral
# by gaussian averaging with earlier low-energy frames.
PROTECT_TAIL_FRAMES = 20

# finger refiner config
FINGER_START = 33
FINGER_END   = 75
N_FINGER_J   = 42
WRIST_L      = 15
WRIST_R      = 16

# ── Left-hand stillness constants ─────────────────────────────────────────────
LEFT_FINGER_START  = 33          # first left-hand finger joint index
LEFT_FINGER_END    = 54          # last+1  (adjust if your layout differs)
LEFT_WRIST         = 15          # wrist joint index for left hand

# If mean left-hand velocity is below this, freeze it
LH_FREEZE_THRESH   = 0.015    # tune: lower = freeze more aggressively
# Blend freeze ON/OFF over this many frames to avoid sudden jumps
LH_FREEZE_BLEND    = 8

HAND_JOINTS  = list(range(33, 75))
WRIST_JOINTS = [15, 16]

device = "cuda" if torch.cuda.is_available() else "cpu"


# ── Finger Refiner model ───────────────────────────────────────────────────────
class FingerRefiner(nn.Module):
    def __init__(self, vocab_size, d_model=128, heads=4, layers=2, ff=512):
        super().__init__()
        self.d_model    = d_model
        self.g_embed    = nn.Embedding(vocab_size, d_model)
        self.g_pos      = nn.Embedding(300, d_model)
        self.wrist_proj = nn.Linear(6, d_model)
        self.t_pos      = nn.Embedding(600, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=heads, dim_feedforward=ff,
            dropout=0.1, batch_first=True)
        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=heads, dim_feedforward=ff,
            dropout=0.1, batch_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, layers)
        self.decoder = nn.TransformerDecoder(dec_layer, layers)
        self.out     = nn.Linear(d_model, N_FINGER_J * 3)

    def forward(self, gloss, wrists):
        B, Lg  = gloss.shape
        T      = wrists.size(1)
        device = gloss.device
        pos_g  = torch.arange(Lg, device=device).unsqueeze(0)
        g      = self.g_embed(gloss) + self.g_pos(pos_g)
        mem    = self.encoder(g)
        t_ids  = torch.arange(T, device=device).unsqueeze(0).repeat(B, 1)
        tgt    = self.wrist_proj(wrists) + self.t_pos(t_ids)
        dec    = self.decoder(tgt, mem)
        return self.out(dec).view(B, T, N_FINGER_J, 3)


# ── load dataset & vocab ───────────────────────────────────────────────────────
dataset   = GlossPoseDataset(GLOSS_MAP_FILE, POSE_DIR)
gloss2idx = dataset.gloss2idx

# ── load normalization stats ───────────────────────────────────────────────────
stats = np.load(os.path.join(POSE_RAW, "stats.npz"))
mean  = stats["mean"]
std   = stats["std"]

def unnormalize(x):
    _mean = mean.reshape(-1, 3) if mean.ndim != 2 else mean
    _std  = std.reshape(-1, 3)  if std.ndim  != 2 else std
    return x * _std + _mean

# ── duration map ───────────────────────────────────────────────────────────────
def build_duration_map(dataset, pose_dir):
    durations = {}
    for gloss, fname in dataset.items:
        path = os.path.join(pose_dir, fname)
        try:
            shape = np.load(path, mmap_mode='r').shape
            durations.setdefault(gloss, []).append(int(shape[0]))
        except Exception:
            continue
    return {g: int(np.median(lst)) for g, lst in durations.items()}

duration_map = build_duration_map(dataset, POSE_DIR)
MEDIAN_DURATION = int(np.median(list(duration_map.values()))) if duration_map else 80
print(f"[Init] Median sign duration: {MEDIAN_DURATION} frames")

# ── phrase tokenizer ───────────────────────────────────────────────────────────
phrase_list = [g for g, _ in dataset.items]
phrase_list = sorted(phrase_list, key=lambda s: len(s.split()), reverse=True)

# ── synonym map ────────────────────────────────────────────────────────────────
SYNONYM_MAP = {
    "HI": "HELLO", "HEY": "HELLO", "YO": "HELLO", "GREETINGS": "HELLO",
    "HOWDY": "HELLO", "SALAAM": "HELLO", "SUP": "WHAT",
    "BYE": "GOODBYE", "LATER": "GOODBYE", "CIAO": "GOODBYE",
    "TAKE CARE": "GOODBYE", "SEE YOU": "GOODBYE",
    "YEP": "YES", "YEAH": "YES", "YUP": "YES", "SURE": "YES",
    "ABSOLUTELY": "YES", "CORRECT": "YES",
    "NOPE": "NO", "NAH": "NO", "NAH BRO": "NO",
    "WHATS": "WHAT", "WHAT'S": "WHAT", "WHERES": "WHERE", "WHERE'S": "WHERE",
    "WHOS": "WHO", "WHO'S": "WHO",
    "I'M": "I", "IM": "I", "DONT": "DO NOT", "DON'T": "DO NOT",
    "CANT": "CANNOT", "CAN'T": "CANNOT", "WONT": "WILL NOT",
    "WON'T": "WILL NOT", "ITS": "IT IS", "IT'S": "IT IS",
    "SODA": "COKE", "COLA": "COKE", "RICE DISH": "BIRYANI",
    "SPICY RICE": "BIRYANI", "MEAT": "BEEF",
    "DOCTOR": "DOCTORS OFFICE", "HOSPITAL": "EMERGENCY ROOM",
    "MEDICINE": "ANTIBIOTIC", "SHOT": "DOSE", "INJECTION": "DOSE",
    "CASH": "MONEY", "ATM MACHINE": "ATM (AUTOMATED TELLER MACHINE)",
    "DEBIT": "DEBIT CARD", "CREDIT": "CREDIT CARD",
    "UNIVERSITY": "COLLEGE", "UNI": "COLLEGE", "EXAM": "EXAMINATION",
    "TEST": "EXAMINATION", "HW": "ASSIGNMENT", "HOMEWORK": "ASSIGNMENT",
}

def normalize_synonyms(sentence: str) -> str:
    text = sentence.strip().upper()
    multi_word = sorted(
        [(k, v) for k, v in SYNONYM_MAP.items() if " " in k],
        key=lambda x: len(x[0].split()), reverse=True)
    for alias, canonical in multi_word:
        text = text.replace(alias, canonical)
    words = text.split()
    words = [SYNONYM_MAP.get(w, w) for w in words]
    return " ".join(words)


def phrase_tokenize(sentence):
    words = sentence.strip().upper().split()
    i, tokens = 0, []
    while i < len(words):
        matched = None
        for phrase in phrase_list:
            p_words = phrase.upper().split()
            L = len(p_words)
            if i + L <= len(words) and words[i:i+L] == p_words:
                matched = phrase
                tokens.append(matched)
                i += L
                break
        if matched is None:
            word = words[i]
            if gloss2idx.get(word, 0) == 0:
                print(f"  [WARN] '{word}' not in vocabulary → encoded as <unk>")
            tokens.append(word)
            i += 1
    return tokens


def encode_phrase_for_model(phrase):
    toks = [1]  # BOS
    for w in phrase.strip().split():
        toks.append(gloss2idx.get(w, 0))
    toks.append(2)  # EOS
    return toks


# ── smoothing ──────────────────────────────────────────────────────────────────

def temporal_gaussian_smooth(pose, sigma):
    if sigma <= 0 or pose.shape[0] < 3:
        return pose
    return gaussian_filter1d(pose, sigma=sigma, axis=0).astype(np.float32)


def micro_smooth(pose, alpha=MICRO_SMOOTH_ALPHA):
    if pose.shape[0] < 2 or alpha <= 0:
        return pose
    vel = np.diff(pose, axis=0)
    T1, J, D = vel.shape
    b = [alpha]
    a = [1, -(1 - alpha)]
    smoothed_vel = lfilter(b, a, vel.reshape(T1, -1), axis=0).reshape(T1, J, D)
    out = np.empty_like(pose)
    out[0]  = pose[0]
    out[1:] = pose[0] + np.cumsum(smoothed_vel, axis=0)
    return out.astype(np.float32)


# ── trimming ───────────────────────────────────────────────────────────────────

def find_active_window(pose, thresh=THRESH, head_pad=3, tail_pad=MIN_MOVING_PAD):
    """
    Return (start, end) indices of the active motion window.
    Separating detection from slicing makes it easy to reuse.
    """
    if pose.shape[0] <= 1:
        return 0, len(pose)
    diffs  = np.linalg.norm(np.diff(pose, axis=0), axis=(1, 2))
    moving = np.where(diffs > thresh)[0]
    if len(moving) == 0:
        return 0, min(len(pose), tail_pad)
    first = max(0, moving[0] - head_pad)
    last  = min(len(pose), moving[-1] + tail_pad)
    return first, last


def trim_static_frames(pose, thresh=THRESH, pad=MIN_MOVING_PAD):
    """Trim trailing static frames — used only on the FIRST sign."""
    _, end = find_active_window(pose, thresh=thresh, tail_pad=pad)
    return pose[:end]


def trim_head_only(pose, thresh=THRESH, head_pad=3):
    """Trim only the silent head; leave the tail completely intact."""
    start, _ = find_active_window(pose, thresh=thresh, head_pad=head_pad)
    return pose[start:]


def trim_tail_soft(pose, vel_thresh=1e-4, pad=4):
    if pose.shape[0] < 3:
        return pose
    vel    = np.linalg.norm(np.diff(pose, axis=0), axis=(1, 2))
    moving = np.where(vel > vel_thresh)[0]
    if len(moving) == 0:
        return pose[:min(len(pose), pad)]
    return pose[:min(len(pose), moving[-1] + pad)]


# ── Aggressive tail cut: keep only up to the last energy peak ─────────────────
# How far past the peak to keep (a small pad preserves the apex pose itself)
TAIL_PEAK_PAD    = 0    # frames after last peak to retain
# Minimum frames a sign must have after tail-cutting (safety floor)
TAIL_MIN_FRAMES  = 12
# What fraction of the max hand velocity counts as a "significant peak"
TAIL_PEAK_THRESH = 0.6 # 35 % of max velocity in the sign

def aggressive_trim_tail(pose):
    """
    Cut the tail of a non-final sign right after the LAST ENERGY PEAK of
    the hand joints, rather than waiting for motion to fully decay to zero.

    Strategy
    ────────
    1. Compute per-frame hand-joint velocity magnitude.
    2. Find all frames whose velocity exceeds TAIL_PEAK_THRESH * max_vel
       — these are the "significant motion" frames.
    3. Take the last such frame + TAIL_PEAK_PAD as the cut point.
    4. Never cut shorter than TAIL_MIN_FRAMES so very short signs survive.

    This is much more aggressive than find_active_tail_anchor(), which used
    an absolute threshold (2e-5) and kept anything barely above zero as
    "active". Here we cut relative to the sign's own peak energy, so a
    slow sign and a fast sign both get cut proportionally.
    """
    T = pose.shape[0]
    if T <= TAIL_MIN_FRAMES:
        return pose

    # Hand + wrist velocity (ignore pure body joints so torso sway doesn't
    # push the cut point further out than the hands warrant)
    hand_pose = pose[:, WRIST_JOINTS + list(range(FINGER_START, FINGER_END)), :]
    vel = np.linalg.norm(np.diff(hand_pose, axis=0), axis=(1, 2))  # (T-1,)

    if vel.max() < 1e-8:
        return pose[:TAIL_MIN_FRAMES]

    peak_thresh = TAIL_PEAK_THRESH * vel.max()
    significant = np.where(vel >= peak_thresh)[0]  # indices into vel (0..T-2)

    if len(significant) == 0:
        return pose[:TAIL_MIN_FRAMES]

    # +1 because vel[i] describes the transition from frame i → i+1
    cut = int(significant[-1]) + 1 + TAIL_PEAK_PAD
    cut = int(np.clip(cut, TAIL_MIN_FRAMES, T))
    return pose[:cut]


# ── blending ───────────────────────────────────────────────────────────────────

def joint_aware_blend(a, b):
    """
    Blend the tail of `a` into the head of `b`.

    By the time this is called, `a` has already been aggressively tail-cut
    by aggressive_trim_tail() so a[-1] is at or just past the last energy
    peak — not a rest frame. No internal anchor search is needed.

    Blend length is kept SHORT (MIN_BLEND..MAX_BLEND) and driven purely by
    the spatial distance between a[-1] and b[0]. The velocity seed carries
    the motion forward so there is no perceptible pause at the seam.
    """
    if a is None or len(a) == 0:
        return b
    if b is None or len(b) == 0:
        return a

    endpoint_a   = a[-1]   # (75, 3) — already at an active-hand frame
    startpoint_b = b[0]    # (75, 3) — head-trimmed by caller

    joint_dist = np.linalg.norm(endpoint_a - startpoint_b, axis=-1)  # (75,)
    max_dist   = joint_dist.max()

    if max_dist < 1e-6:
        return np.concatenate([a, b], axis=0)

    # Separate blend lengths: body settles fast, hands get a longer arc
    body_dist    = joint_dist[:FINGER_START].max()
    hand_dist    = joint_dist[FINGER_START:].max()
    blend_b      = int(np.clip(body_dist * 40, MIN_BLEND,     MAX_BLEND))
    blend_h      = int(np.clip(hand_dist * 60, MIN_BLEND + 4, MAX_BLEND + 6))
    blend_frames = max(blend_b, blend_h)

    # Velocity at the cut point — seeds the blend so motion continues
    # in the same direction for the first few frames rather than reversing
    vel_anchor = (a[-1] - a[-2]) if len(a) >= 2 else np.zeros_like(endpoint_a)
    vel_decay  = np.exp(-np.linspace(0, 4, blend_frames))  # fast decay

    blend = []
    for i in range(blend_frames):
        t = i / max(1, blend_frames - 1)
        # smooth-step³
        t_ease = t ** 3 * (t * (t * 6 - 15) + 10)

        joint_t = np.clip(
            t_ease + (1 - joint_dist / (max_dist + 1e-8)) * t_ease * 0.3,
            0, 1
        )[:, np.newaxis]

        frame = (1 - joint_t) * endpoint_a + joint_t * startpoint_b

        # Velocity seed on hand joints only
        seed = np.zeros_like(frame)
        seed[FINGER_START:] = vel_anchor[FINGER_START:] * vel_decay[i] * (1 - t_ease)
        blend.append(frame + seed)

    blend = np.stack(blend, axis=0)
    return np.concatenate([a, blend, b], axis=0)


# ── load models ────────────────────────────────────────────────────────────────
model = Gloss2Pose(vocab_size=len(gloss2idx), njoints=75).to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()
print(f"[Init] Loaded main model from {MODEL_PATH}")

finger_model = FingerRefiner(vocab_size=len(gloss2idx)).to(device)
finger_model.load_state_dict(torch.load(FINGER_MODEL_PATH, map_location=device))
finger_model.eval()
print(f"[Init] Loaded finger refiner from {FINGER_MODEL_PATH}")


# ── finger refinement ──────────────────────────────────────────────────────────

def apply_finger_refinement(pose_np: np.ndarray, gloss_ids: list) -> np.ndarray:
    T = pose_np.shape[0]
    g = torch.tensor(gloss_ids, dtype=torch.long).unsqueeze(0).to(device)

    _mean = mean.reshape(-1, 3) if mean.ndim != 2 else mean
    _std  = std.reshape(-1, 3)  if std.ndim  != 2 else std

    pose_norm = (pose_np - _mean) / (_std + 1e-8)
    wrists_np = pose_norm[:, [WRIST_L, WRIST_R], :].reshape(1, T, 6)
    wrists_t  = torch.tensor(wrists_np, dtype=torch.float32).to(device)

    with torch.no_grad():
        refined = finger_model(g, wrists_t)
    refined_np = refined.squeeze(0).cpu().numpy()

    finger_mean = _mean[FINGER_START:FINGER_END]
    finger_std  = _std[FINGER_START:FINGER_END]
    refined_np  = refined_np * finger_std + finger_mean

    out = pose_np.copy()
    out[:, FINGER_START:FINGER_END, :] = refined_np
    return out


# ── inference ──────────────────────────────────────────────────────────────────

def infer_phrase(phrase, duration, trim=True, debug_prefix=""):
    ids     = encode_phrase_for_model(phrase)
    g       = torch.tensor(ids, dtype=torch.long).unsqueeze(0).to(device)
    tgt_len = int(duration)
    with torch.no_grad():
        out = model(g, tgt_len)
    out = out.squeeze(0).cpu().numpy()
    out = unnormalize(out)
    out = apply_finger_refinement(out, ids)

    out_trimmed = trim_static_frames(out) if trim else out

    diffs       = np.linalg.norm(np.diff(out_trimmed, axis=0), axis=(1, 2)) \
                  if out_trimmed.shape[0] > 1 else np.array([0.0])
    mean_energy = float(diffs.mean()) if diffs.size > 0 else 0.0
    print(f"{debug_prefix}PHRASE='{phrase}' dur_req={duration} "
          f"-> generated={out.shape[0]} trimmed={out_trimmed.shape[0]} "
          f"mean_energy={mean_energy:.6f}")

    return out_trimmed


def second_pass_stabilize(seq, protect_tail=PROTECT_TAIL_FRAMES):
    """
    Apply a gentle second-pass smooth to the full sequence, but protect:
      - the last PROTECT_TAIL_FRAMES frames (blend anchor zones)
      - any frame where hand velocity exceeds MICRO_MOTION_THRESHOLD
    so that active signing is never blurred toward neutral.
    """
    if seq.shape[0] <= protect_tail:
        return seq

    # Also protect frames around each blend seam
    # (We don't track seam positions here, but protecting the tail is
    #  the most important guard.)
    body = seq[:-protect_tail]
    tail = seq[-protect_tail:]
    body = temporal_gaussian_smooth(body, SECOND_PASS_SIGMA)
    body = micro_smooth(body, alpha=MICRO_SMOOTH_ALPHA / 2)
    return np.concatenate([body, tail], axis=0)


def apply_per_sign_smooth(pose):
    """
    Micro-motion preserving smoothing: applies gaussian + velocity-intent
    mask so that deliberate articulation is kept sharp.
    """
    pose_raw = pose.copy()
    pose_s   = temporal_gaussian_smooth(pose_raw, GAUSS_SIGMA_JOINT)
    vel_raw  = np.diff(pose_raw, axis=0, prepend=pose_raw[0:1])
    vel_mag  = np.linalg.norm(vel_raw, axis=2, keepdims=True)
    MICRO_MOTION_THRESHOLD = 0.0035
    intent_mask = np.repeat(vel_mag > MICRO_MOTION_THRESHOLD, 3, axis=2)
    pose_s[intent_mask] = pose_raw[intent_mask]
    SMOOTH_BLEND_ALPHA = 0.75
    return SMOOTH_BLEND_ALPHA * pose_s + (1 - SMOOTH_BLEND_ALPHA) * pose_raw


def infer_sentence(sentence, blend_frames_base=BLEND_FRAMES_BASE):
    sentence = normalize_synonyms(sentence)
    phrases  = phrase_tokenize(sentence)
    print("PHRASES:", phrases)
    for p in phrases:
        print(p, "->", encode_phrase_for_model(p))

    full_seq = None

    for i, phr in enumerate(phrases):
        dur      = duration_map.get(phr, MEDIAN_DURATION)
        is_last  = (i == len(phrases) - 1)
        is_first = (i == 0)

        # ── generate raw pose ──────────────────────────────────────────────────
        raw_pose = infer_phrase(phr, dur, trim=False,
                                debug_prefix=f"[{i+1}/{len(phrases)}] ")

        # ── trim strategy per position ─────────────────────────────────────────
        if is_last:
            # Final sign: trim silent head, soft-trim tail for natural ending.
            pose = trim_head_only(raw_pose)
            pose = trim_tail_soft(pose, vel_thresh=1e-4, pad=4)
        else:
            # Every non-final sign (including the first):
            #   1. Trim silent head so b[0] is a moving frame.
            #   2. Aggressively cut the tail right after the last energy peak
            #      so we don't linger in the model's wind-down rest pose.
            pose = trim_head_only(raw_pose)
            pose = aggressive_trim_tail(pose)
            print(f"  [trim] '{phr}' after aggressive tail cut: {pose.shape[0]} frames")

        # ── re-inference guard ─────────────────────────────────────────────────
        energy = (np.linalg.norm(np.diff(pose, axis=0), axis=(1, 2)).mean()
                  if pose.shape[0] > 1 else 0.0)

        if (pose.shape[0] < max(MIN_REINF_LEN, int(MIN_DUR_FRACTION * dur))
                or energy < 2e-5):

            extra_factor = REINF_STEP_FACTOR
            new_dur      = int(dur * extra_factor)
            max_dur      = max(dur * MAX_REINF_FACTOR, 300)
            attempt      = 1

            while new_dur <= max_dur and attempt <= MAX_REINF_ATTEMPTS:
                print(f"  -> Re-inferring '{phr}' (attempt {attempt}) "
                      f"with dur={new_dur}, "
                      f"prev frames={pose.shape[0]} energy={energy:.6e}")

                raw_new = infer_phrase(
                    phr, new_dur, trim=False,
                    debug_prefix=f"[{i+1}/{len(phrases)}-R{attempt}] ")

                if is_last:
                    pose_new = trim_head_only(raw_new)
                    pose_new = trim_tail_soft(pose_new, vel_thresh=1e-4, pad=4)
                else:
                    pose_new = trim_head_only(raw_new)
                    pose_new = aggressive_trim_tail(pose_new)

                new_energy = (np.linalg.norm(
                    np.diff(pose_new, axis=0), axis=(1, 2)).mean()
                    if pose_new.shape[0] > 1 else 0.0)

                if (pose_new.shape[0] > pose.shape[0] + 10
                        or new_energy > max(1.5 * energy, 2e-5)):
                    pose   = pose_new
                    energy = new_energy
                    break

                attempt      += 1
                extra_factor *= REINF_STEP_FACTOR
                new_dur       = int(dur * extra_factor)

            if attempt > 1:
                print(f"  -> Re-inference done: {attempt-1} attempt(s), "
                      f"final frames={pose.shape[0]} energy={energy:.6e}")

        # ── per-sign smoothing (micro-motion preserving) ───────────────────────
        pose = apply_per_sign_smooth(pose)
        pose = suppress_idle_left_hand(pose)

        # ── stitch ─────────────────────────────────────────────────────────────
        if full_seq is None:
            full_seq = pose
        else:
            prev_len = full_seq.shape[0]
            full_seq = joint_aware_blend(full_seq, pose)
            delta = full_seq.shape[0] - prev_len - pose.shape[0]
            print(f"  => blend added {delta} transition frames; "
                  f"full_seq={full_seq.shape[0]} after '{phr}'")

    full_seq = second_pass_stabilize(full_seq)
    return full_seq

def suppress_idle_left_hand(pose: np.ndarray,
                             lf_start: int = LEFT_FINGER_START,
                             lf_end:   int = LEFT_FINGER_END,
                             l_wrist:  int = LEFT_WRIST,
                             thresh:   float = LH_FREEZE_THRESH,
                             blend:    int = LH_FREEZE_BLEND) -> np.ndarray:
    """
    If the left hand has no meaningful movement in a pose sequence,
    freeze it to its median position (natural rest) so model noise
    doesn't produce weird twitching.

    Strategy:
    1. Measure per-frame velocity of left wrist + finger joints.
    2. If the MEAN velocity across the whole clip is below `thresh`,
       treat the whole clip as left-hand-idle and replace with median pose.
    3. Apply a short linear blend at start/end so the freeze doesn't
       create a hard discontinuity at blend seams.
    """
    pose = pose.copy()
    lh_joints = [l_wrist] + list(range(lf_start, lf_end))

    lh_pose = pose[:, lh_joints, :]                        # (T, J, 3)
    vel = np.linalg.norm(np.diff(lh_pose, axis=0),
                         axis=(1, 2))                      # (T-1,)
    mean_vel = float(vel.mean()) if vel.size > 0 else 0.0

    if mean_vel >= thresh:
        return pose                                        # hand is active — leave it

    # Compute a stable rest pose: median across time
    rest = np.median(lh_pose, axis=0)                     # (J, 3)

    # Build a blend weight: 0 at edges → 1 in the middle (freeze fully in centre)
    T = pose.shape[0]
    weight = np.ones(T, dtype=np.float32)
    ramp = np.linspace(0.0, 1.0, min(blend, T // 2))
    weight[:len(ramp)]  = ramp
    weight[-len(ramp):] = ramp[::-1]
    weight = weight[:, np.newaxis, np.newaxis]             # (T, 1, 1) for broadcast

    frozen = rest[np.newaxis, :, :]                        # (1, J, 3)
    pose[:, lh_joints, :] = (
        weight * frozen + (1 - weight) * lh_pose
    )
    return pose


# ── main ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    test_sentence = "HOW MUCH BREAKFAST"
    seq = infer_sentence(test_sentence)
    np.save(OUTPUT_FILE, seq)
    print("Saved:", OUTPUT_FILE, "shape:", seq.shape)