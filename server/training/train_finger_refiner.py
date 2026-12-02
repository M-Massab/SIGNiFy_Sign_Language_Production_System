"""
Finger Refiner — trains a small transformer to generate
high-quality finger joints (33-74) given gloss + wrist context.
Uses the same npy files as the main model.
"""

import os
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils import clip_grad_norm_
import torch_directml
import warnings
warnings.filterwarnings("ignore")

# ============================================================
# Config
# ============================================================

GLOSS_MAP   = "gloss_pose_map_augmented_v3.txt"
POSE_DIR    = "Processed_final_v4/norm"
SAVE_PATH   = "FingerRefiner_v1.pth"
EPOCHS      = 100
BATCH_SIZE  = 32
LR          = 1e-3

# Joint slices
WRIST_L     = 15          # body wrist left
WRIST_R     = 16          # body wrist right
FINGER_START = 33
FINGER_END   = 75         # exclusive → 42 joints
N_FINGER_J   = FINGER_END - FINGER_START   # 42


# ============================================================
# Dataset
# ============================================================

class FingerDataset(Dataset):
    def __init__(self, gloss_file, pose_dir):
        self.pose_dir = pose_dir
        self.items = []

        with open(gloss_file) as f:
            for line in f:
                gloss, fname = line.strip().split(",")
                self.items.append((gloss.strip(), fname.strip()))

        self.gloss2idx = self._build_vocab()

    def _build_vocab(self):
        vocab = {"<pad>": 0, "<bos>": 1, "<eos>": 2}
        idx = 3
        for gloss, _ in self.items:
            for t in gloss.split():
                if t not in vocab:
                    vocab[t] = idx
                    idx += 1
        return vocab

    def encode_gloss(self, gloss):
        toks = [1]
        for t in gloss.split():
            toks.append(self.gloss2idx.get(t, 0))
        toks.append(2)
        return torch.tensor(toks, dtype=torch.long)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        gloss, fname = self.items[i]
        g = self.encode_gloss(gloss)

        pose = np.load(os.path.join(self.pose_dir, fname))
        pose = torch.tensor(pose, dtype=torch.float32)   # (T, 75, 3)

        # Wrist context: joints 15 and 16 → (T, 2, 3) → (T, 6)
        wrists = pose[:, [WRIST_L, WRIST_R], :].reshape(-1, 6)

        # Target: finger joints 33-74 → (T, 42, 3)
        fingers = pose[:, FINGER_START:FINGER_END, :]

        return g, wrists, fingers


# ============================================================
# Collate
# ============================================================

def collate_fn(batch):
    gloss_batch, wrist_batch, finger_batch = zip(*batch)

    # Pad gloss
    max_g = max(g.size(0) for g in gloss_batch)
    padded_g = []
    for g in gloss_batch:
        pad = max_g - g.size(0)
        padded_g.append(torch.cat([g, torch.zeros(pad, dtype=torch.long)]))
    padded_g = torch.stack(padded_g)   # (B, Lg)

    # Pad time
    max_t = max(w.size(0) for w in wrist_batch)
    padded_w = []
    padded_f = []
    mask = []

    for w, f in zip(wrist_batch, finger_batch):
        T = w.size(0)
        pad = max_t - T

        padded_w.append(torch.cat([w, torch.zeros(pad, 6)], dim=0))
        padded_f.append(torch.cat([f, torch.zeros(pad, N_FINGER_J, 3)], dim=0))

        m = torch.cat([torch.ones(T), torch.zeros(pad)])
        mask.append(m)

    padded_w = torch.stack(padded_w)   # (B, T, 6)
    padded_f = torch.stack(padded_f)   # (B, T, 42, 3)
    mask     = torch.stack(mask)       # (B, T)

    return padded_g, padded_w, padded_f, mask


# ============================================================
# Model
# ============================================================

class FingerRefiner(nn.Module):
    def __init__(self, vocab_size, d_model=128, heads=4, layers=2, ff=512):
        super().__init__()

        self.d_model = d_model

        # Gloss encoder
        self.g_embed = nn.Embedding(vocab_size, d_model)
        self.g_pos   = nn.Embedding(300, d_model)

        # Wrist context projection (6 → d_model)
        self.wrist_proj = nn.Linear(6, d_model)

        # Frame positional embedding
        self.t_pos = nn.Embedding(600, d_model)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=heads, dim_feedforward=ff,
            dropout=0.1, batch_first=True
        )
        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=heads, dim_feedforward=ff,
            dropout=0.1, batch_first=True
        )

        self.encoder = nn.TransformerEncoder(enc_layer, layers)
        self.decoder = nn.TransformerDecoder(dec_layer, layers)

        # Output: 42 joints × 3 coords
        self.out = nn.Linear(d_model, N_FINGER_J * 3)

    def forward(self, gloss, wrists):
        """
        gloss:  (B, Lg)
        wrists: (B, T, 6)
        returns: (B, T, 42, 3)
        """
        B, Lg = gloss.shape
        T = wrists.size(1)
        device = gloss.device

        # Encode gloss
        pos_g = torch.arange(Lg, device=device).unsqueeze(0)
        g = self.g_embed(gloss) + self.g_pos(pos_g)
        mem = self.encoder(g)   # (B, Lg, d)

        # Decoder input: wrist context + positional
        t_ids = torch.arange(T, device=device).unsqueeze(0).repeat(B, 1)
        tgt = self.wrist_proj(wrists) + self.t_pos(t_ids)   # (B, T, d)

        dec = self.decoder(tgt, mem)
        out = self.out(dec)   # (B, T, 42*3)

        return out.view(B, T, N_FINGER_J, 3)


# ============================================================
# Loss
# ============================================================

LH_SLICE = slice(0, 21)   # within finger block
RH_SLICE = slice(21, 42)

def finger_loss(pred, target, mask):
    mask = mask.unsqueeze(-1).unsqueeze(-1)   # (B, T, 1, 1)
    diff = (pred - target) ** 2 * mask

    lh_loss = diff[:, :, LH_SLICE].sum() / mask.sum()
    rh_loss = diff[:, :, RH_SLICE].sum() / mask.sum()

    return lh_loss + rh_loss

def velocity_loss(pred, target, mask):
    v_pred = pred[:, 1:] - pred[:, :-1]
    v_gt   = target[:, 1:] - target[:, :-1]
    v_mask = (mask[:, 1:] * mask[:, :-1]).unsqueeze(-1).unsqueeze(-1)
    diff   = ((v_pred - v_gt) ** 2) * v_mask
    return diff.sum() / v_mask.sum()


# ============================================================
# Training
# ============================================================

def train(model, loader, epochs=EPOCHS, save=SAVE_PATH):
    device = next(model.parameters()).device

    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4, foreach=False)

    from torch.optim.lr_scheduler import CosineAnnealingLR
    scheduler = CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    best = float("inf")

    for ep in range(1, epochs + 1):
        model.train()
        total = 0
        start = time.time()

        for gloss, wrists, fingers, mask in loader:
            gloss   = gloss.to(device)
            wrists  = wrists.to(device)
            fingers = fingers.to(device)
            mask    = mask.to(device)

            pred = model(gloss, wrists)

            fl = finger_loss(pred, fingers, mask)
            vl = velocity_loss(pred, fingers, mask)
            loss = fl + 0.3 * vl

            opt.zero_grad()
            loss.backward()
            clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            total += loss.item()

        scheduler.step()

        avg = total / len(loader)
        elapsed = time.time() - start
        print(f"[Epoch {ep}/{epochs}] loss={avg:.4f} time={elapsed:.1f}s")

        if avg < best:
            best = avg
            torch.save(model.state_dict(), save)
            print(" → Saved best model.")

    print("\nTraining finished.")


# ============================================================
# Run
# ============================================================

if __name__ == "__main__":
    device = torch_directml.device()
    print(f"Using: {torch_directml.device_name(0)}")

    dataset = FingerDataset(GLOSS_MAP, POSE_DIR)
    loader  = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True,
                         collate_fn=collate_fn, num_workers=0)

    model = FingerRefiner(vocab_size=len(dataset.gloss2idx)).to(device)
    print(f"Vocab size: {len(dataset.gloss2idx)}")
    print(f"Model device: {next(model.parameters()).device}")

    train(model, loader)