
import os
from pathlib import Path
import time
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
import mediapipe as mp

DATASET_DIR = "Dataset"
OUTPUT_DIR = "Processed_final_v4"
RAW_DIR = Path(OUTPUT_DIR) / "raw"
NORM_DIR = Path(OUTPUT_DIR) / "norm"

os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(NORM_DIR, exist_ok=True)


MIN_FRAMES = 5
FPS_FADE_SEC = 1
SMOOTH_SIGMA = 1.0
PRINT_EVERY_FRAMES = 100

SAVE_STATS_PATH = os.path.join(OUTPUT_DIR, "stats.npz")

POSE_J = 33
HAND_J = 21
TOTAL_J = POSE_J + HAND_J + HAND_J

mp_holistic = mp.solutions.holistic
mp_hands = mp.solutions.hands




def list_videos(folder):
    exts = (".mp4", ".mov", ".avi", ".MP4", ".MOV", ".AVI")
    return sorted([str(Path(folder) / f) for f in os.listdir(folder) if f.endswith(exts)])


def read_frames(path):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    frames = []

    while True:
        ret, fr = cap.read()
        if not ret:
            break
        frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))

    cap.release()
    return frames, int(round(fps))


def trim_fades(frames, fps, secs=FPS_FADE_SEC):

    trim = int(round(fps * secs))

    if len(frames) <= 2 * trim:
        return frames

    return frames[trim:-trim]


def keep_first_repetition(frames):

    mid = len(frames) // 2
    return frames[:mid]


# hand cropping


def crop_hand(image, wrist_x, wrist_y, size=200):

    h, w, _ = image.shape

    cx = int(wrist_x * w)
    cy = int(wrist_y * h)

    x1 = max(cx - size // 2, 0)
    y1 = max(cy - size // 2, 0)

    x2 = min(cx + size // 2, w)
    y2 = min(cy + size // 2, h)

    crop = image[y1:y2, x1:x2]

    crop_w = x2 - x1
    crop_h = y2 - y1

    return crop, x1, y1, crop_w, crop_h


#landmark Extraction


def extract_frame_landmarks(image, hol, hands):

    joints = np.full((TOTAL_J, 3), np.nan, dtype=np.float32)

    results = hol.process(image)

    # pose
    if results.pose_landmarks:

        for i, lm in enumerate(results.pose_landmarks.landmark):

            if i >= POSE_J:
                break

            joints[i] = [lm.x, lm.y, lm.z]

    # left hand via wrist crop
    if results.pose_landmarks:

        lw = results.pose_landmarks.landmark[15]
        wrist_z = lw.z

        crop, x1, y1, cw, ch = crop_hand(image, lw.x, lw.y)

        if crop.size > 0:

            hand_res = hands.process(crop)

            if hand_res.multi_hand_landmarks:

                for i, lm in enumerate(hand_res.multi_hand_landmarks[0].landmark):

                    gx = (lm.x * cw + x1) / image.shape[1]
                    gy = (lm.y * ch + y1) / image.shape[0]

                    # Z FIX (anchor to wrist + scale)
                    gz = wrist_z + lm.z * 0.4

                    joints[POSE_J + i] = [gx, gy, gz]

    # right hand via wrist crop 
    if results.pose_landmarks:

        rw = results.pose_landmarks.landmark[16]
        wrist_z = rw.z

        crop, x1, y1, cw, ch = crop_hand(image, rw.x, rw.y)

        if crop.size > 0:

            hand_res = hands.process(crop)

            if hand_res.multi_hand_landmarks:

                for i, lm in enumerate(hand_res.multi_hand_landmarks[0].landmark):

                    gx = (lm.x * cw + x1) / image.shape[1]
                    gy = (lm.y * ch + y1) / image.shape[0]

                    # z anchor to wrist + scale
                    gz = wrist_z + lm.z * 0.4

                    joints[POSE_J + HAND_J + i] = [gx, gy, gz]

    return joints



# post Processing


def interpolate_nans(seq):

    T, J, C = seq.shape

    seq_interp = seq.copy()

    for j in range(J):
        for c in range(C):

            arr = seq[:, j, c]

            nans = np.isnan(arr)

            if nans.all():

                seq_interp[:, j, c] = 0.0
                continue

            valid_idx = np.where(~nans)[0]
            valid_vals = arr[valid_idx]

            all_idx = np.arange(T)

            interp_vals = np.interp(all_idx, valid_idx, valid_vals)

            seq_interp[:, j, c] = interp_vals

    return seq_interp


#shoulder centering

def root_center(seq):

    left_shoulder = 11
    right_shoulder = 12

    root = (seq[:, left_shoulder] + seq[:, right_shoulder]) / 2

    root = root[:, None, :]

    return seq - root


def smooth_seq(seq, sigma=SMOOTH_SIGMA):

    return gaussian_filter1d(seq, sigma=sigma, axis=0)

# vid processing


def process_single_video(path, hol, hands):

    frames, fps = read_frames(path)

    frames = trim_fades(frames, fps)

    if len(frames) > 10:
        frames = keep_first_repetition(frames)

    if len(frames) == 0:
        return None

    seq_list = []

    start = time.time()

    for idx, f in enumerate(frames):

        lm = extract_frame_landmarks(f, hol, hands)

        seq_list.append(lm)

        if (idx + 1) % PRINT_EVERY_FRAMES == 0:

            print(f"   processed {idx+1}/{len(frames)} frames")

    seq = np.stack(seq_list)

    if seq.shape[0] < MIN_FRAMES:
        return None

    seq = interpolate_nans(seq)

    seq = root_center(seq)

    seq = smooth_seq(seq)

    return seq


# running statistics


class RunningStats:

    def __init__(self):

        self.n = 0
        self.mean = None
        self.M2 = None

    def update(self, x):

        if x.ndim == 1:
            x = x[None, :]

        if self.mean is None:

            self.n = x.shape[0]

            self.mean = x.mean(axis=0)

            diffs = x - self.mean

            self.M2 = (diffs ** 2).sum(axis=0)

        else:

            n2 = x.shape[0]
            mean2 = x.mean(axis=0)
            M22 = ((x - mean2) ** 2).sum(axis=0)

            n1 = self.n
            mean1 = self.mean
            M21 = self.M2

            new_n = n1 + n2

            delta = mean2 - mean1

            self.mean = (n1 * mean1 + n2 * mean2) / new_n

            self.M2 = M21 + M22 + (delta ** 2) * n1 * n2 / new_n

            self.n = new_n

    def finalize(self):

        var = self.M2 / self.n

        std = np.sqrt(var + 1e-8)

        return self.mean, std



def run_pipeline():

    vids = list_videos(DATASET_DIR)

    print("Found", len(vids), "videos")

    processed_meta = []

    with mp_holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        refine_face_landmarks=False
    ) as hol, mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        model_complexity=1
    ) as hands:

        for idx, v in enumerate(vids, 1):

            base = Path(v).stem

            print(f"\n[{idx}/{len(vids)}] {base}")

            seq = process_single_video(v, hol, hands)

            if seq is None:

                print("Skipping", base)

                continue

            raw_out = RAW_DIR / f"{base}.npy"

            np.save(raw_out, seq.astype(np.float32))

            processed_meta.append((v, raw_out, seq.shape[0]))

            print("Saved raw", raw_out)


    print("\nComputing stats")

    rs = RunningStats()

    for v, raw_path, tcount in processed_meta:

        arr = np.load(raw_path)

        T, J, C = arr.shape

        rs.update(arr.reshape(T, J * C))

    mean_vec, std_vec = rs.finalize()

    mean = mean_vec.reshape(1, J, C)

    std = std_vec.reshape(1, J, C)

    np.savez_compressed(SAVE_STATS_PATH, mean=mean, std=std)

    print("Saved stats")


    print("\nSaving normalized files")

    for v, raw_path, tcount in processed_meta:

        base = Path(v).stem

        raw = np.load(raw_path)

        seq_norm = (raw - mean) / std

        outp = NORM_DIR / f"{base}.npy"

        np.save(outp, seq_norm.astype(np.float32))

        print("Saved", outp)


    print("\nPipeline finished")


if __name__ == "__main__":

    run_pipeline()
