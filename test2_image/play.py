"""test2_image/play.py - watch the image-conditioned diffusion model play.

The model only sees a 96x96 RGB snapshot of the table. The CNN encoder
extracts features from those pixels and the diffusion head samples actions.

Keys:
    SPACE / M     model takes one shot
    G             overlay 8 sampled aim lines (multimodal preview)
    C             clear the overlay
    R             new random scene
    Q / ESC       quit
"""

import math
import os
import sys

import numpy as np
import pygame
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from game  import MiniGolf, render, snapshot, WIDTH, HEIGHT, COL_HUD_BG
sys.path.insert(0, HERE)
from train import load_model, sample


MODEL_PATH = os.path.join(HERE, "model.pt")
GHOST_LEN  = 130
GHOST_COL  = (255, 180, 80)


def img_to_tensor(rgb_array):
    """(H, W, 3) uint8 RGB numpy -> (3, H, W) float tensor in [0, 1]."""
    arr = rgb_array.transpose(2, 0, 1).astype(np.float32) / 255.0
    return torch.from_numpy(arr)


def main():
    if not os.path.exists(MODEL_PATH):
        raise SystemExit(f"no model at {MODEL_PATH} - run train.py first")
    encoder, head, ckpt = load_model(MODEL_PATH, device="cpu")
    print(f"loaded model from {MODEL_PATH}")

    pygame.init()
    pygame.display.set_caption("Model 2 (image) - playback")
    screen = pygame.display.set_mode((WIDTH, HEIGHT + 40))
    font   = pygame.font.SysFont("menlo,monospace", 14)
    clock  = pygame.time.Clock()

    env = MiniGolf();  env.reset_scene()
    ghost = []
    n_shots = n_sunk = 0
    msg, msg_until = "", 0

    def take_shot():
        nonlocal n_shots, n_sunk, msg, msg_until, ghost
        obs = img_to_tensor(snapshot(env))
        act = sample(encoder, head, ckpt, obs, n=1)[0]
        vx, vy = float(act[0]), float(act[1])
        ghost = []

        def draw_frame():
            render(screen, env)
            _hud(screen, font, n_shots, n_sunk, msg, msg_until)
            pygame.display.flip()
            clock.tick(120)

        sunk = env.run_shot(vx, vy, on_frame=draw_frame)
        n_shots += 1
        if sunk: n_sunk += 1
        msg = "SUNK!" if sunk else "miss"
        msg_until = pygame.time.get_ticks() + 700
        pygame.time.wait(500)
        env.reset_scene()

    def ghost_preview(n=8):
        nonlocal ghost
        obs = img_to_tensor(snapshot(env))
        acts = sample(encoder, head, ckpt, obs, n=n)
        ghost = [(env.x + float(vx) * GHOST_LEN,
                  env.y + float(vy) * GHOST_LEN)
                 for vx, vy in acts]

    while True:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                return
            if ev.type != pygame.KEYDOWN:
                continue
            if ev.key in (pygame.K_q, pygame.K_ESCAPE):
                return
            elif ev.key in (pygame.K_SPACE, pygame.K_m):
                take_shot()
            elif ev.key == pygame.K_g:
                ghost_preview()
            elif ev.key == pygame.K_c:
                ghost = []
            elif ev.key == pygame.K_r:
                env.reset_scene()
                ghost = []

        render(screen, env)
        for (gx, gy) in ghost:
            pygame.draw.line(screen, GHOST_COL, (env.x, env.y), (gx, gy), 2)
        _hud(screen, font, n_shots, n_sunk, msg, msg_until)
        pygame.display.flip()
        clock.tick(60)


def _hud(screen, font, shots, sunk, msg, msg_until):
    pygame.draw.rect(screen, COL_HUD_BG, pygame.Rect(0, HEIGHT, WIDTH, 40))
    info = font.render(f"Model 2 (image).   Shots: {shots}   Sunk: {sunk}",
                       True, (220, 220, 220))
    screen.blit(info, (10, HEIGHT + 6))
    help_ = font.render("SPACE shoot - G ghost - C clear - R new scene - Q quit",
                        True, (160, 160, 160))
    screen.blit(help_, (10, HEIGHT + 22))
    if msg and pygame.time.get_ticks() < msg_until:
        m = font.render(msg, True, (255, 220, 80))
        screen.blit(m, (WIDTH - m.get_width() - 10, HEIGHT + 6))


if __name__ == "__main__":
    main()
