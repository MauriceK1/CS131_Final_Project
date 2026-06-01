"""compare/side_by_side.py - visual side-by-side comparison of both models.

Opens a single window split into two 480x480 panes:
  LEFT  pane: Model 1 (privileged state - 6 numbers)
  RIGHT pane: Model 2 (image - 96x96 RGB)

Both models see the SAME random scene. Pressing SPACE samples one action
from each model and animates BOTH balls simultaneously, one in each pane.

Keys:
    SPACE / M     both models take one shot (animated in parallel)
    G             overlay 8 sampled aim lines in BOTH panes
    C             clear the overlays
    R             generate a new random scene
    Q / ESC       quit
"""

import importlib.util
import math
import os
import sys

import numpy as np
import pygame
import torch

# ------------------------------------------------------------------
# Path setup - import the env from ../game.py
# ------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from game import (
    MiniGolf, render, snapshot, privileged_state,
    WIDTH, HEIGHT, COL_HUD_BG, random_scene,
)


# ------------------------------------------------------------------
# importlib trick: both models live in files literally called train.py.
# Python's normal import would only pick up the first one. We load each
# file as a uniquely-named module so we can use both APIs at once.
# ------------------------------------------------------------------
def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

state_train = _load_module("state_train",
                           os.path.join(ROOT, "test1_privileged", "train.py"))
image_train = _load_module("image_train",
                           os.path.join(ROOT, "test2_image", "train.py"))

STATE_MODEL_PATH = os.path.join(ROOT, "test1_privileged", "model.pt")
IMAGE_MODEL_PATH = os.path.join(ROOT, "test2_image",      "model.pt")


# ------------------------------------------------------------------
# Window layout
# ------------------------------------------------------------------
PANE_W      = WIDTH
PANE_H      = HEIGHT
HUD_H       = 60
SEP         = 8                                              # vertical gap between panes
WIN_W       = PANE_W * 2 + SEP
WIN_H       = PANE_H + HUD_H

GHOST_LEN   = 130
GHOST_COL   = (255, 180, 80)


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------
def img_to_tensor(rgb):
    return torch.from_numpy(rgb.transpose(2, 0, 1).astype(np.float32) / 255.0)


def draw_pane(screen, env, x_offset, ghost_endpoints):
    """Render `env` at `x_offset` on the main screen plus optional ghost lines."""
    surf = pygame.Surface((PANE_W, PANE_H))
    render(surf, env)
    screen.blit(surf, (x_offset, 0))
    for (gx, gy) in ghost_endpoints:
        pygame.draw.line(screen, GHOST_COL,
                         (x_offset + int(env.x), int(env.y)),
                         (x_offset + int(gx),     int(gy)), 2)


def draw_hud(screen, font, s1_shots, s1_sunk, s2_shots, s2_sunk, msg, msg_until):
    pygame.draw.rect(screen, COL_HUD_BG, pygame.Rect(0, PANE_H, WIN_W, HUD_H))
    l = font.render(
        f"Model 1 (state):  {s1_sunk} / {s1_shots}    "
        f"Model 2 (image):  {s2_sunk} / {s2_shots}",
        True, (220, 220, 220))
    screen.blit(l, (10, PANE_H + 6))
    h = font.render(
        "SPACE = both shoot   G = ghosts in both   C = clear   R = new scene   Q = quit",
        True, (160, 160, 160))
    screen.blit(h, (10, PANE_H + 26))
    if msg and pygame.time.get_ticks() < msg_until:
        m = font.render(msg, True, (255, 220, 80))
        screen.blit(m, (WIN_W - m.get_width() - 10, PANE_H + 6))


# ------------------------------------------------------------------
def main():
    for path in (STATE_MODEL_PATH, IMAGE_MODEL_PATH):
        if not os.path.exists(path):
            raise SystemExit(f"missing model: {path}\n  train it first.")

    s_head, s_ckpt          = state_train.load_model(STATE_MODEL_PATH, device="cpu")
    i_enc,  i_head, i_ckpt  = image_train.load_model(IMAGE_MODEL_PATH, device="cpu")
    print("loaded both models")

    pygame.init()
    pygame.display.set_caption("Side-by-side: Model 1 (state) vs Model 2 (image)")
    screen = pygame.display.set_mode((WIN_W, WIN_H))
    font   = pygame.font.SysFont("menlo,monospace", 14)
    clock  = pygame.time.Clock()

    # Both envs always hold the SAME scene; only the model decides the shot.
    env_left  = MiniGolf()
    env_right = MiniGolf()

    def new_scene():
        ball, pillar, hole = random_scene()
        env_left.set_scene(ball, pillar, hole)
        env_right.set_scene(ball, pillar, hole)

    new_scene()

    ghost_left, ghost_right = [], []
    s1_shots = s1_sunk = s2_shots = s2_sunk = 0
    msg, msg_until = "", 0

    def take_shots():
        nonlocal s1_shots, s1_sunk, s2_shots, s2_sunk, msg, msg_until
        nonlocal ghost_left, ghost_right
        ghost_left = []
        ghost_right = []

        # Sample one action from each model.
        s_state = torch.tensor(privileged_state(env_left), dtype=torch.float32)
        a_state = state_train.sample(s_head, s_ckpt, s_state, n=1)[0]
        i_image = img_to_tensor(snapshot(env_right))
        a_image = image_train.sample(i_enc, i_head, i_ckpt, i_image, n=1)[0]

        env_left.kick(float(a_state[0]),  float(a_state[1]))
        env_right.kick(float(a_image[0]), float(a_image[1]))

        # Animate both physics in lockstep until they BOTH stop or sink.
        left_done = right_done = False
        t = 0.0
        from game import DT, MAX_T
        while not (left_done and right_done) and t < MAX_T:
            if not left_done:
                st = env_left.step()
                if st: left_done = True
            if not right_done:
                st = env_right.step()
                if st: right_done = True
            t += DT
            screen.fill((0, 0, 0))
            draw_pane(screen, env_left,  0,           [])
            draw_pane(screen, env_right, PANE_W+SEP,  [])
            draw_hud(screen, font, s1_shots, s1_sunk, s2_shots, s2_sunk,
                     msg, msg_until)
            pygame.display.flip()
            clock.tick(120)

        # Result: did each model's ball end up in its hole?
        hx, hy = env_left.hole
        sunk1 = (env_left.x - hx) ** 2 + (env_left.y - hy) ** 2 < (20 - 2) ** 2
        hx, hy = env_right.hole
        sunk2 = (env_right.x - hx) ** 2 + (env_right.y - hy) ** 2 < (20 - 2) ** 2
        s1_shots += 1; s2_shots += 1
        if sunk1: s1_sunk += 1
        if sunk2: s2_sunk += 1
        msg = (f"Model 1: {'SUNK' if sunk1 else 'miss'}    "
               f"Model 2: {'SUNK' if sunk2 else 'miss'}")
        msg_until = pygame.time.get_ticks() + 1300
        pygame.time.wait(450)
        new_scene()

    def ghosts():
        nonlocal ghost_left, ghost_right
        s_state = torch.tensor(privileged_state(env_left), dtype=torch.float32)
        i_image = img_to_tensor(snapshot(env_right))
        a_l = state_train.sample(s_head, s_ckpt, s_state, n=8)
        a_r = image_train.sample(i_enc, i_head, i_ckpt, i_image, n=8)
        ghost_left  = [(env_left.x  + float(vx)*GHOST_LEN,
                        env_left.y  + float(vy)*GHOST_LEN) for vx, vy in a_l]
        ghost_right = [(env_right.x + float(vx)*GHOST_LEN,
                        env_right.y + float(vy)*GHOST_LEN) for vx, vy in a_r]

    while True:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                return
            if ev.type != pygame.KEYDOWN:
                continue
            if ev.key in (pygame.K_q, pygame.K_ESCAPE):
                return
            elif ev.key in (pygame.K_SPACE, pygame.K_m):
                take_shots()
            elif ev.key == pygame.K_g:
                ghosts()
            elif ev.key == pygame.K_c:
                ghost_left = ghost_right = []
            elif ev.key == pygame.K_r:
                new_scene()
                ghost_left = ghost_right = []

        screen.fill((0, 0, 0))
        draw_pane(screen, env_left,  0,          ghost_left)
        draw_pane(screen, env_right, PANE_W+SEP, ghost_right)
        draw_hud(screen, font, s1_shots, s1_sunk, s2_shots, s2_sunk, msg, msg_until)
        pygame.display.flip()
        clock.tick(60)


if __name__ == "__main__":
    main()
