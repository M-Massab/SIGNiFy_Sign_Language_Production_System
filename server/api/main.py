from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import numpy as np
from smooth_inference4 import infer_phrase, duration_map, infer_sentence
import cv2
import tempfile
import os
from fastapi.responses import FileResponse
import subprocess
from fastapi import UploadFile, File, Form

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class Request(BaseModel):
    text: str



def trim_leading_static(seq, thresh=1e-6):
    if seq.shape[0] <= 1:
        return seq
    diffs = np.linalg.norm(np.diff(seq, axis=0), axis=(1, 2))
    idx = np.where(diffs > thresh)[0]
    if len(idx) == 0:
        return seq[:1]
    return seq[max(idx[0] - 1, 0):]


def seq_to_frames(seq):
    frames = []
    for frame in seq:
        joints = [{"x": float(j[0]), "y": float(j[1]), "z": float(j[2])} for j in frame]
        frames.append(joints)
    return frames

@app.post("/crop_video")
async def crop_video(
    file: UploadFile = File(...),
    x: int = Form(...),
    y: int = Form(...),
    w: int = Form(...),
    h: int = Form(...),
):
    raw_path = tempfile.mktemp(suffix=".mp4")
    cropped_path = tempfile.mktemp(suffix=".mp4")

    with open(raw_path, "wb") as f:
        f.write(await file.read())

    raw_size = os.path.getsize(raw_path)
    print(f"[crop_video] Received file: {raw_size} bytes")
    print(f"[crop_video] Crop params: x={x} y={y} w={w} h={h}")

    w = w if w % 2 == 0 else w - 1
    h = h if h % 2 == 0 else h - 1

    probe = subprocess.run([
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height,codec_name,pix_fmt",
        "-of", "default=noprint_wrappers=1",
        raw_path
    ], capture_output=True, text=True)
    print(f"[crop_video] Input probe: {probe.stdout} {probe.stderr}")

    result = subprocess.run([
        "ffmpeg", "-y",
        "-i", raw_path,
        "-vf", f"crop={w}:{h}:{x}:{y}",
        "-c:v", "libx264",
        "-profile:v", "baseline",
        "-level", "3.0",
        "-pix_fmt", "yuv420p",
        "-preset", "fast",
        "-crf", "23",
        "-movflags", "+faststart",
        cropped_path
    ], capture_output=True, text=True)

    print(f"[crop_video] ffmpeg return code: {result.returncode}")
    print(f"[crop_video] ffmpeg stderr: {result.stderr[-2000:]}")  # last 2000 chars

    os.remove(raw_path)

    if result.returncode != 0:
        return {"error": result.stderr}


    if not os.path.exists(cropped_path):
        return {"error": "Output file not created"}

    out_size = os.path.getsize(cropped_path)
    print(f"[crop_video] Output file: {out_size} bytes")

    if out_size == 0:
        return {"error": "Output file is empty"}

    return FileResponse(
        cropped_path,
        media_type="video/mp4",
        filename="avatar_sign.mp4"
    )


def speed_up_sequence(seq: np.ndarray, factor: float = 2.0) -> np.ndarray:
    T = seq.shape[0]
    new_T = max(2, int(T / factor))
    old_indices = np.linspace(0, T - 1, new_T)
    new_seq = np.zeros((new_T, seq.shape[1], seq.shape[2]), dtype=seq.dtype)
    for i, idx in enumerate(old_indices):
        lo = int(np.floor(idx))
        hi = min(lo + 1, T - 1)
        alpha = idx - lo
        new_seq[i] = (1 - alpha) * seq[lo] + alpha * seq[hi]
    return new_seq


@app.post("/infer")
def infer(req: Request):
    print(f"[Server] Received: '{req.text}'")
    seq = infer_sentence(req.text)
    seq = trim_leading_static(seq)
    seq = speed_up_sequence(seq, factor=2.0)
    frames = seq_to_frames(seq)
    print(f"[Server] Returning {len(frames)} frames.")
    print(f"[Server] At 30fps this would be {len(frames)/30:.1f} seconds")
    print(f"[Server] At 25fps this would be {len(frames)/25:.1f} seconds")
    return {"status": "ok", "frames": frames, "frame_count": len(frames)}


@app.post("/infer_raw")
def infer_raw(req: Request):
    phrase = req.text.strip().upper()
    dur = duration_map.get(phrase, 86)
    seq = infer_phrase(phrase, dur, trim=True)
    frames = seq_to_frames(seq)
    return {"status": "ok", "frames": frames}


@app.get("/ping")
def ping():
    return {"status": "server running"}

def render_frames_to_video(frames: list, fps: int = 25, output_path: str = None) -> str:
    if output_path is None:
        tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
        output_path = tmp.name
        tmp.close()

    W, H = 720, 1280  # portrait — better for a signing avatar
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(output_path, fourcc, fps, (W, H))

    BODY_EDGES   = [(11,12),(11,13),(12,14),(13,15),(14,16)]  # torso hips
    ARM_R_EDGES  = [(12,14),(14,16),(16,18),(18,20)]          # right arm
    ARM_L_EDGES  = [(11,13),(13,15),(15,17),(17,19)]          # left arm
    LEG_R_EDGES  = [(12,24),(24,26),(26,28),(28,30),(30,32)]  # right leg
    LEG_L_EDGES  = [(11,23),(23,25),(25,27),(27,29),(29,31)]  # left leg
    HAND_R_EDGES = [(16,20),(20,22)]                          # right hand
    HAND_L_EDGES = [(15,19),(19,21)]                          # left hand
    FACE_EDGES   = [(0,1),(1,2),(2,3),(3,7),(0,4),(4,5),(5,6),(6,8),(9,10)]  # face

    # Colors (BGR)
    COLOR_BODY   = (255, 200, 80)    
    COLOR_ARM_R  = (80,  200, 255)  
    COLOR_ARM_L  = (80,  255, 160)   
    COLOR_LEG    = (180, 120, 255)   
    COLOR_HAND   = (255, 120, 120)   
    COLOR_FACE   = (200, 200, 200)   
    COLOR_JOINT  = (255, 255, 255)   

    EDGE_GROUPS = [
        (BODY_EDGES,   COLOR_BODY,  4),
        (ARM_R_EDGES,  COLOR_ARM_R, 3),
        (ARM_L_EDGES,  COLOR_ARM_L, 3),
        (LEG_R_EDGES,  COLOR_LEG,   3),
        (LEG_L_EDGES,  COLOR_LEG,   3),
        (HAND_R_EDGES, COLOR_HAND,  2),
        (HAND_L_EDGES, COLOR_HAND,  2),
        (FACE_EDGES,   COLOR_FACE,  1),
    ]

    def make_background():
        bg = np.zeros((H, W, 3), dtype=np.uint8)

        for y in range(H):
            t = y / H
            r = int(8  + t * 12)
            g = int(12 + t * 18)
            b = int(32 + t * 28)
            bg[y, :] = (b, g, r)  # BGR
        return bg

    BG = make_background()


    def draw_glowing_line(img, p1, p2, color, thickness):
        overlay = img.copy()
        cv2.line(overlay, p1, p2, color, thickness + 6, cv2.LINE_AA)
        cv2.addWeighted(overlay, 0.25, img, 0.75, 0, img)
        cv2.line(img, p1, p2, color, thickness, cv2.LINE_AA)

    def draw_glowing_circle(img, center, radius, color):
        overlay = img.copy()
        cv2.circle(overlay, center, radius + 4, color, -1, cv2.LINE_AA)
        cv2.addWeighted(overlay, 0.25, img, 0.75, 0, img)
        cv2.circle(img, center, radius, color, -1, cv2.LINE_AA)

    def to_px(j):
        
        px = int((j["x"] + 1.0) * 0.5 * W * 0.8 + W * 0.1)
        py = int((j["y"] + 1.0) * 0.5 * H * 0.8 + H * 0.1)
        return (px, py)

    for joint_list in frames:
        img = BG.copy()
        pts = [to_px(j) for j in joint_list]
        n = len(pts)

        
        for edges, color, thickness in EDGE_GROUPS:
            for a, b in edges:
                if a < n and b < n:
                    draw_glowing_line(img, pts[a], pts[b], color, thickness)

        
        MAJOR_JOINTS = {11, 12, 13, 14, 15, 16, 23, 24, 25, 26}
        for idx, pt in enumerate(pts):
            r = 6 if idx in MAJOR_JOINTS else 3
            draw_glowing_circle(img, pt, r, COLOR_JOINT)

        
        writer.write(img)

    writer.release()
    return output_path


class RenderRequest(BaseModel):
    text: str
    fps: int = 25


@app.post("/render_video")
def render_video(req: RenderRequest):
    print(f"[Server] Rendering video for: '{req.text}'")
    seq = infer_sentence(req.text)
    seq = trim_leading_static(seq)
    seq = speed_up_sequence(seq, factor=2.0)
    frames = seq_to_frames(seq)

    output_path = render_frames_to_video(frames, fps=req.fps)

    filename = f"psl_{req.text.strip().replace(' ', '_')[:30]}.mp4"
    return FileResponse(
        output_path,
        media_type="video/mp4",
        filename=filename,
        background=None,  
    )

