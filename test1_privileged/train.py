"""test1_privileged/train.py - train Model 1 on PRIVILEGED scene data.

This model is given the exact coordinates of the ball, pillar, and hole as
six numbers (already normalized to [-1, 1]^2 by game.py). It never sees the
image. The diffusion process then samples a (vx, vy) action from that state.

What goes in:  ../data_privileged.csv
What comes out: model.pt
"""

import csv
import math
import os

import torch
import torch.nn as nn

HERE       = os.path.dirname(os.path.abspath(__file__))
DATA_PATH  = os.path.join(HERE, "..", "data_privileged.csv")
MODEL_PATH = os.path.join(HERE, "model.pt")

# Hyperparameters
STATE_DIM  = 6      # ball(2) + pillar_center(2) + hole(2)
HIDDEN     = 128
TIME_EMB   = 16
T          = 50     # diffusion timesteps
N_STEPS    = 3000
BATCH      = 64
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
# 1) Load demonstrations
# ============================================================================
def load_data():
    states, actions, weights = [], [], []
    n_sunk = n_miss = 0
    with open(DATA_PATH) as f:
        for r in csv.DictReader(f):
            states.append([float(r["ball_x"]),    float(r["ball_y"]),
                           float(r["pillar_cx"]), float(r["pillar_cy"]),
                           float(r["hole_x"]),    float(r["hole_y"])])
            actions.append([float(r["vx"]), float(r["vy"])])
            if int(r["sunk"]):
                weights.append(SUNK_WEIGHT)
                n_sunk += 1
            else:
                weights.append(MISS_WEIGHT)
                n_miss += 1
    if not states:
        raise SystemExit(f"no rows in {DATA_PATH} - run ../game.py first")
    return (torch.tensor(states,  dtype=torch.float32),
            torch.tensor(actions, dtype=torch.float32),
            torch.tensor(weights, dtype=torch.float32),
            n_sunk,
            n_miss)


# ============================================================================
# 2) Sinusoidal embedding of the diffusion timestep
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
# 3) The diffusion head.
#
# A 4-layer MLP. Input:  noisy_action(2) + time_embed(16) + state(6) = 24.
# Output: predicted noise (2). ~50k parameters.
# ============================================================================
class DiffusionHead(nn.Module):
    def __init__(self):
        super().__init__()
        in_dim = 2 + TIME_EMB + STATE_DIM
        self.net = nn.Sequential(
            nn.Linear(in_dim, HIDDEN), nn.SiLU(),
            nn.Linear(HIDDEN, HIDDEN), nn.SiLU(),
            nn.Linear(HIDDEN, HIDDEN), nn.SiLU(),
            nn.Linear(HIDDEN, 2),
        )

    def forward(self, a_t, t, state):
        return self.net(torch.cat([a_t, time_embedding(t), state], dim=1))


# ============================================================================
# 4) Cosine noise schedule (Nichol & Dhariwal 2021)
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
# 5) Training loop (standard DDPM)
# ============================================================================
def train():
    device = pick_device()
    print(f"device = {device}")
    states, actions, weights, n_sunk, n_miss = load_data()
    states, actions, weights = states.to(device), actions.to(device), weights.to(device)
    print(f"loaded {len(states)} demos from {DATA_PATH}")
    print(f"  sunk-weighted training: {n_sunk} sunk @ {SUNK_WEIGHT}, {n_miss} miss @ {MISS_WEIGHT}")

    model = DiffusionHead().to(device)
    betas, alphas, abar = (x.to(device) for x in make_schedule())
    opt = torch.optim.AdamW(model.parameters(), lr=LR)

    model.train()
    for step in range(1, N_STEPS + 1):
        idx = torch.randint(0, len(states), (BATCH,), device=device)
        s   = states[idx]
        a0  = actions[idx]
        w   = weights[idx]
        t   = torch.randint(0, T, (BATCH,), device=device)
        eps   = torch.randn_like(a0)
        sab   = abar[t].sqrt().unsqueeze(1)
        somab = (1.0 - abar[t]).sqrt().unsqueeze(1)
        a_t   = sab * a0 + somab * eps
        eps_hat = model(a_t, t, s)
        per_example_loss = ((eps - eps_hat) ** 2).mean(dim=1)
        loss = (per_example_loss * w).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if step == 1 or step % 300 == 0 or step == N_STEPS:
            print(f"  step {step:5d}/{N_STEPS}    loss = {loss.item():.4f}")

    torch.save({
        "head":      model.state_dict(),
        "betas":     betas.cpu(),
        "alphas":    alphas.cpu(),
        "alpha_bar": abar.cpu(),
        "T":         T,
    }, MODEL_PATH)
    print(f"saved {MODEL_PATH}")


# ============================================================================
# 6) Loading + sampling (used by play.py and the comparison runner)
# ============================================================================
def load_model(path=MODEL_PATH, device="cpu"):
    ckpt = torch.load(path, weights_only=False, map_location=device)
    head = DiffusionHead().to(device)
    head.load_state_dict(ckpt["head"])
    head.eval()
    return head, ckpt


@torch.no_grad()
def sample(head, ckpt, state, n=1):
    """Draw n actions for one state.

    state: 1-D tensor of length 6 (the privileged scene vector).
    Returns: (n, 2) tensor in [-1, 1] on CPU.
    """
    device = next(head.parameters()).device
    if state.dim() == 1:
        state = state.unsqueeze(0)
    state = state.to(device)
    betas, alphas, abar = (ckpt[k].to(device)
                           for k in ("betas", "alphas", "alpha_bar"))
    T_ = ckpt["T"]

    s = state.expand(n, -1).contiguous()
    a = torch.randn(n, 2, device=device)
    for t in reversed(range(T_)):
        t_b     = torch.full((n,), t, dtype=torch.long, device=device)
        eps_hat = head(a, t_b, s)
        alpha, abar_t, beta = alphas[t], abar[t], betas[t]
        mean = (1 / alpha.sqrt()) * (a - ((1 - alpha) / (1 - abar_t).sqrt()) * eps_hat)
        if t > 0:
            a = mean + beta.sqrt() * torch.randn_like(a)
        else:
            a = mean
    return a.clamp(-1, 1).cpu()


if __name__ == "__main__":
    train()
