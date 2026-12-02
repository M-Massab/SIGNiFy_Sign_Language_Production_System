"""
Gloss → Pose Transformer Training Script
Aligned with:
- processed2/raw  (original)
- processed2/norm (normalized, used for training)
- 75-joint holistic (pose + lh + rh)
"""

import os
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils import clip_grad_norm_
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import torch_directml


# ============================================================
# Dataset
# ============================================================

class GlossPoseDataset(Dataset):
    """
    Loads gloss → npy pairs from gloss_pose_map_augmented.txt
    and reads normalized pose sequences from processed2/norm/
    """

    def __init__(self, gloss_file, pose_dir):
        self.pose_dir = pose_dir
        self.items = []

        with open(gloss_file) as f:
            for line in f:
                gloss, fname = line.strip().split(",")
                self.items.append((gloss.strip(), fname.strip()))

        self.gloss2idx = self.build_vocab()

    # --------------------------------------------------------

    def build_vocab(self):
        vocab = {"<pad>":0, "<bos>":1, "<eos>":2}
        idx = 3

        for gloss,_ in self.items:
            for t in gloss.split():
                if t not in vocab:
                    vocab[t] = idx
                    idx += 1

        return vocab

    # --------------------------------------------------------

    def encode_gloss(self, gloss):
        toks = [1]  # BOS
        for t in gloss.split():
            toks.append(self.gloss2idx.get(t, 0))
        toks.append(2)  # EOS
        return torch.tensor(toks, dtype=torch.long)

    # --------------------------------------------------------

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        gloss, fname = self.items[i]
        g = self.encode_gloss(gloss)

        pose = np.load(os.path.join(self.pose_dir, fname))
        pose = torch.tensor(pose, dtype=torch.float32)   # (T,75,3)

        return g, pose


# ============================================================
# Collate Function (pads gloss + pose)
# ============================================================

def collate_fn(batch):
    gloss_batch, pose_batch = zip(*batch)

    # --------- Gloss padding ---------
    max_g = max([g.size(0) for g in gloss_batch])
    padded_g = []

    for g in gloss_batch:
        pad = max_g - g.size(0)
        padded = torch.cat([g, torch.zeros(pad, dtype=torch.long)])
        padded_g.append(padded)

    padded_g = torch.stack(padded_g, dim=0)  # (B, Lg)

    # ---------- Pose padding ----------
    max_t = max([p.size(0) for p in pose_batch])

    padded_p = []
    mask = []

    for p in pose_batch:

        T = p.size(0)
        pad = max_t - T

        padded = torch.cat(
            [p, torch.zeros((pad, p.size(1), p.size(2)))],
            dim=0
        )

        padded_p.append(padded)

        # mask: 1 = real frame, 0 = padded frame
        m = torch.cat([
            torch.ones(T),
            torch.zeros(pad)
        ])

        mask.append(m)

    padded_p = torch.stack(padded_p, dim=0)   # (B,T,75,3)
    mask = torch.stack(mask, dim=0)           # (B,T)

    return padded_g, padded_p, mask


# ============================================================
# Model
# ============================================================

class Gloss2Pose(nn.Module):
    def __init__(self, vocab_size, d_model=256, heads=4, layers=4, ff=1024, njoints=75):
        super().__init__()

        self.njoints = njoints
        self.d_model = d_model

        # Token + positional embeddings for gloss
        self.g_embed = nn.Embedding(vocab_size, d_model)
        self.g_pos = nn.Embedding(300, d_model)

        # Positional embedding for frame indices
        self.t_pos = nn.Embedding(600, d_model)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=heads,
            dim_feedforward=ff,
            dropout=0.1,
            batch_first=True
        )
        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=heads,
            dim_feedforward=ff,
            dropout=0.1,
            batch_first=True
        )

        self.encoder = nn.TransformerEncoder(enc_layer, layers)
        self.decoder = nn.TransformerDecoder(dec_layer, layers)

        # Final output: 75 joints × 3 coords
        self.out = nn.Linear(d_model, njoints * 3)

    # -------------------------------------------------------------

    def forward(self, gloss, tgt_len):
        """
        gloss: (B, Lg)
        outputs: (B, T, 75, 3)
        """
        B, Lg = gloss.shape
        device = gloss.device

        # Encode gloss
        pos_g = torch.arange(Lg, device=device).unsqueeze(0)
        g = self.g_embed(gloss) + self.g_pos(pos_g)
        mem = self.encoder(g)  # (B,Lg,d)

        # Prepare decoder input (only positional)
        t_ids = torch.arange(tgt_len, device=device).unsqueeze(0).repeat(B,1)
        tgt = self.t_pos(t_ids)

        dec = self.decoder(tgt, mem)
        out = self.out(dec)  # (B,T,75*3)

        return out.view(B, tgt_len, self.njoints, 3)


# ============================================================
# Training Loop
# ============================================================

# ============================================================
# Training Loop
# ============================================================

def train(model, loader, epochs=100, save="best_model.pth"):
    device = next(model.parameters()).device

    opt = AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)

    scheduler = CosineAnnealingLR(opt, T_max=epochs)

    best = float("inf")

    for ep in range(1, epochs+1):

        model.train()

        total = 0
        total_pose = 0
        total_vel = 0

        start = time.time()

        for gloss, pose, mask in loader:

            gloss = gloss.to(device)
            pose = pose.to(device)
            mask = mask.to(device)

            tgt_len = pose.size(1)

            pred = model(gloss, tgt_len)
            pose_l = weighted_pose_loss(pred, pose, mask)
            vel_l = velocity_loss(pred, pose, mask)

            loss = pose_l + 0.5 * vel_l

            opt.zero_grad()
            loss.backward()

            clip_grad_norm_(model.parameters(), 1.0)

            opt.step()

            total += loss.item()
            total_pose += pose_l.item()
            total_vel += vel_l.item()

        scheduler.step()

        avg = total / len(loader)
        avg_pose = total_pose / len(loader)
        avg_vel = total_vel / len(loader)

        elapsed = time.time() - start

        print(
            f"[Epoch {ep}/{epochs}] "
            f"loss={avg:.4f} "
            f"pose={avg_pose:.4f} "
            f"vel={avg_vel:.4f} "
            f"time={elapsed:.1f}s"
        )

        if avg < best:
            best = avg
            torch.save(model.state_dict(), save)
            print(" → Saved best model.")

    print("\nTraining finished.")

# ============================================================
# Loss Functions
# ============================================================

BODY_SLICE = slice(0,33)
LH_SLICE = slice(33,54)
RH_SLICE = slice(54,75)

def weighted_pose_loss(pred, target, mask):

    mask = mask.unsqueeze(-1).unsqueeze(-1)  # (B,T,1,1)

    diff = (pred - target)**2
    diff = diff * mask

    body = diff[:,:,BODY_SLICE]
    lh = diff[:,:,LH_SLICE]
    rh = diff[:,:,RH_SLICE]

    body_loss = body.sum() / mask.sum()
    lh_loss = lh.sum() / mask.sum()
    rh_loss = rh.sum() / mask.sum()

    return body_loss + 4*(lh_loss + rh_loss)


def velocity_loss(pred, target, mask):

    v_pred = pred[:,1:] - pred[:,:-1]
    v_gt = target[:,1:] - target[:,:-1]

    v_mask = mask[:,1:] * mask[:,:-1]
    v_mask = v_mask.unsqueeze(-1).unsqueeze(-1)

    diff = ((v_pred - v_gt)**2) * v_mask

    return diff.sum() / v_mask.sum()

def total_loss(pred, target):
    pose = weighted_pose_loss(pred, target)
    vel = velocity_loss(pred, target)

    return pose + 0.5 * vel
# ============================================================
# Inference
# ============================================================


def generate(model, gloss, gloss2idx, out_len=80):
    tokens = [1] + [gloss2idx.get(t,0) for t in gloss.split()] + [2]
    g = torch.tensor(tokens).unsqueeze(0).long()

    model.eval()
    with torch.no_grad():
        out = model(g, out_len)

    return out.squeeze(0).cpu().numpy()


# ============================================================
# Run
# ============================================================

if __name__ == "__main__":
    device = torch_directml.device()

    GLOSS_MAP = "gloss_pose_map_augmented_v3.txt"  # augmented file
    POSE_DIR = "Processed_final_v4/norm"                # *** NORMALIZED DATA ***

    dataset = GlossPoseDataset(GLOSS_MAP, POSE_DIR)
    loader = DataLoader(dataset, batch_size=8, shuffle=True, collate_fn=collate_fn)

    model = Gloss2Pose(len(dataset.gloss2idx), njoints=75).to(device)

    train(model, loader, epochs=100, save="Final_Model_v71.pth")
