"""test2_image/train.py - train Model 2 on IMAGE data.

This model is given only the 96x96 RGB image of the table. A small CNN
encoder turns the image into a 64-D feature vector; the diffusion head
samples a (vx, vy) action from those features. The model is never told the
ball/pillar/hole coordinates - it has to extract them from pixels.

What goes in:  ../data_images.csv  +  ../data/img_*.png
What comes out: model.pt
"""

import csv
import math
import os

import cv2                          # opencv - used to LOAD the PNG files
import numpy as np
import torch
import torch.nn as nn

HERE       = os.path.dirname(os.path.abspath(__file__))
DATA_DIR   = os.path.join(HERE, "..", "data")
CSV_PATH   = os.path.join(HERE, "..", "data_images.csv")
MODEL_PATH = os.path.join(HERE, "model.pt")

IMG_SIZE   = 96
FEATURES   = 64        # output dim of the CNN encoder
HIDDEN     = 128
TIME_EMB   = 16
T          = 50
N_STEPS    = 3000
BATCH      = 32
LR         = 3e-4
SUNK_WEIGHT = 1.0
MISS_WEIGHT = 0.05


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# ============================================================================
# 1) Load demonstrations (read PNGs with cv2)
# ============================================================================
def load_data():
    rows = []
    with open(CSV_PATH) as f:
        for r in csv.DictReader(f):
            rows.append(r)
    if not rows:
        raise SystemExit(f"no rows in {CSV_PATH} - run ../game.py first")
    images  = np.zeros((len(rows), 3, IMG_SIZE, IMG_SIZE), dtype=np.float32)
    actions = np.zeros((len(rows), 2), dtype=np.float32)
    weights = np.zeros((len(rows),), dtype=np.float32)
    n_sunk = n_miss = 0
    for i, r in enumerate(rows):
        bgr = cv2.imread(os.path.join(DATA_DIR, r["image"]))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if rgb.shape[0] != IMG_SIZE:
            rgb = cv2.resize(rgb, (IMG_SIZE, IMG_SIZE))
        images[i] = rgb.transpose(2, 0, 1).astype(np.float32) / 255.0
        actions[i, 0] = float(r["vx"])
        actions[i, 1] = float(r["vy"])
        if int(r["sunk"]):
            weights[i] = SUNK_WEIGHT
            n_sunk += 1
        else:
            weights[i] = MISS_WEIGHT
            n_miss += 1
    return torch.from_numpy(images), torch.from_numpy(actions), torch.from_numpy(weights), n_sunk, n_miss


# ============================================================================
# 2) The CNN image encoder.
#
# Three stride-2 conv blocks halve the resolution each time, then global
# average pool + a linear projection. (3, 96, 96) -> (64,). ~23k parameters.
# ============================================================================
class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3,  16, kernel_size=3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(64, FEATURES),
        )

    def forward(self, x):
        return self.net(x)


# ============================================================================
# 3) Sinusoidal embedding of the diffusion timestep
# ============================================================================
def time_embedding(t, dim=TIME_EMB):
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0) *
        torch.arange(half, device=t.device).float() / max(half - 1, 1)
    )
    args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
    return torch.cat([torch.sin(args), torch.cos(args)], dim=1)


# ============================================================================
# 4) The diffusion head.
#
# Input:  noisy_action(2) + time_embed(16) + image_features(64) = 82.
# Output: predicted noise (2).
# ============================================================================
class DiffusionHead(nn.Module):
    def __init__(self):
        super().__init__()
        in_dim = 2 + TIME_EMB + FEATURES
        self.net = nn.Sequential(
            nn.Linear(in_dim, HIDDEN), nn.SiLU(),
            nn.Linear(HIDDEN, HIDDEN), nn.SiLU(),
            nn.Linear(HIDDEN, 2),
        )

    def forward(self, a_t, t, features):
        return self.net(torch.cat([a_t, time_embedding(t), features], dim=1))


# ============================================================================
# 5) Cosine noise schedule
# ============================================================================
def make_schedule():
    s = 0.008
    steps = torch.arange(T + 1, dtype=torch.float64)
    abar  = torch.cos(((steps / T + s) / (1 + s)) * math.pi / 2) ** 2
    abar  = abar / abar[0]
    betas  = (1.0 - abar[1:] / abar[:-1]).clamp(max=0.999).float()
    alphas = 1.0 - betas
    abar   = torch.cumprod(alphas, dim=0)
    return betas, alphas, abar


# ============================================================================
# 6) Training loop (standard DDPM, jointly training encoder + head)
# ============================================================================
def train():
    device = pick_device()
    print(f"device = {device}")
    images, actions, weights, n_sunk, n_miss = load_data()
    images, actions, weights = images.to(device), actions.to(device), weights.to(device)
    print(f"loaded {len(images)} demos")
    print(f"  sunk-weighted training: {n_sunk} sunk @ {SUNK_WEIGHT}, {n_miss} miss @ {MISS_WEIGHT}")

    encoder = Encoder().to(device)
    head    = DiffusionHead().to(device)
    betas, alphas, abar = (x.to(device) for x in make_schedule())
    opt = torch.optim.AdamW(
        list(encoder.parameters()) + list(head.parameters()),
        lr=LR,
    )

    encoder.train(); head.train()
    for step in range(1, N_STEPS + 1):
        idx = torch.randint(0, len(images), (BATCH,), device=device)
        x   = images[idx]
        a0  = actions[idx]
        w   = weights[idx]
        t   = torch.randint(0, T, (BATCH,), device=device)
        eps   = torch.randn_like(a0)
        sab   = abar[t].sqrt().unsqueeze(1)
        somab = (1.0 - abar[t]).sqrt().unsqueeze(1)
        a_t   = sab * a0 + somab * eps
        feat    = encoder(x)
        eps_hat = head(a_t, t, feat)
        per_example_loss = ((eps - eps_hat) ** 2).mean(dim=1)
        loss = (per_example_loss * w).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if step == 1 or step % 300 == 0 or step == N_STEPS:
            print(f"  step {step:5d}/{N_STEPS}    loss = {loss.item():.4f}")

    torch.save({
        "encoder":   encoder.state_dict(),
        "head":      head.state_dict(),
        "betas":     betas.cpu(),
        "alphas":    alphas.cpu(),
        "alpha_bar": abar.cpu(),
        "T":         T,
    }, MODEL_PATH)
    print(f"saved {MODEL_PATH}")


# ============================================================================
# 7) Loading + sampling
# ============================================================================
def load_model(path=MODEL_PATH, device="cpu"):
    ckpt = torch.load(path, weights_only=False, map_location=device)
    encoder = Encoder().to(device);       encoder.load_state_dict(ckpt["encoder"]); encoder.eval()
    head    = DiffusionHead().to(device); head.load_state_dict(ckpt["head"]);       head.eval()
    return encoder, head, ckpt


@torch.no_grad()
def sample(encoder, head, ckpt, image, n=1):
    """Draw n actions for ONE image. image: (3, 96, 96) or (1, 3, 96, 96)."""
    device = next(head.parameters()).device
    if image.dim() == 3:
        image = image.unsqueeze(0)
    image = image.to(device)
    betas, alphas, abar = (ckpt[k].to(device)
                           for k in ("betas", "alphas", "alpha_bar"))
    T_ = ckpt["T"]

    feat = encoder(image).expand(n, -1).contiguous()
    a = torch.randn(n, 2, device=device)
    for t in reversed(range(T_)):
        t_b     = torch.full((n,), t, dtype=torch.long, device=device)
        eps_hat = head(a, t_b, feat)
        alpha, abar_t, beta = alphas[t], abar[t], betas[t]
        mean = (1 / alpha.sqrt()) * (a - ((1 - alpha) / (1 - abar_t).sqrt()) * eps_hat)
        if t > 0:
            a = mean + beta.sqrt() * torch.randn_like(a)
        else:
            a = mean
    return a.clamp(-1, 1).cpu()


if __name__ == "__main__":
    train()
