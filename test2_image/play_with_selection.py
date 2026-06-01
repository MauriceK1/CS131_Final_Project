"""test2_image/play_with_selection.py - image model with rollout selection.

This keeps the trained diffusion model unchanged. At inference time it samples
multiple candidate actions, simulates each candidate invisibly, and executes
the candidate that sinks or finishes closest to the hole.

Keys:
    SPACE / M     model samples candidates, selects one, and shoots
    G             overlay sampled candidate aim lines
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
from game import MiniGolf, render, snapshot, WIDTH, HEIGHT, COL_HUD_BG
sys.path.insert(0, HERE)
from train import load_model, sample


MODEL_PATH = os.path.join(HERE, "model.pt")
N_CANDIDATES = 8
GHOST_LEN = 130
GHOST_COL = (255, 180, 80)
CHOSEN_COL = (80, 220, 255)


def img_to_tensor(rgb_array):
    """(H, W, 3) uint8 RGB numpy -> (3, H, W) float tensor in [0, 1]."""
    arr = rgb_array.transpose(2, 0, 1).astype(np.float32) / 255.0
    return torch.from_numpy(arr)


def scene_tuple(env):
    return env.ball, env.pillar.copy(), env.hole


def final_distance_to_hole(env):
    hx, hy = env.hole
    return math.hypot(env.x - hx, env.y - hy)


def select_action(env, actions):
    """Choose the candidate that sinks, otherwise closest final position."""
    ball, pillar, hole = scene_tuple(env)
    sim = MiniGolf()
    best_i = 0
    best_dist = float("inf")

    for i, act in enumerate(actions):
        sim.set_scene(ball, pillar.copy(), hole)
        sunk = sim.run_shot(float(act[0]), float(act[1]))
        dist = 0.0 if sunk else final_distance_to_hole(sim)
        if sunk:
            return i, act
        if dist < best_dist:
            best_i = i
            best_dist = dist
    return best_i, actions[best_i]


def main():
    if not os.path.exists(MODEL_PATH):
        raise SystemExit(f"no model at {MODEL_PATH} - run train.py first")
    encoder, head, ckpt = load_model(MODEL_PATH, device="cpu")
    print(f"loaded model from {MODEL_PATH}")

    pygame.init()
    pygame.display.set_caption("Model 2 (image) - playback with selection")
    screen = pygame.display.set_mode((WIDTH, HEIGHT + 40))
    font = pygame.font.SysFont("menlo,monospace", 14)
    clock = pygame.time.Clock()

    env = MiniGolf()
    env.reset_scene()
    ghost = []
    chosen_ghost = None
    selected_action = None
    n_shots = n_sunk = 0
    msg, msg_until = "", 0

    def candidate_actions():
        obs = img_to_tensor(snapshot(env))
        return sample(encoder, head, ckpt, obs, n=N_CANDIDATES)

    def take_shot():
        nonlocal n_shots, n_sunk, msg, msg_until, ghost, chosen_ghost, selected_action
        if selected_action is None:
            update_selection_preview()
        act = selected_action
        vx, vy = float(act[0]), float(act[1])

        def draw_frame():
            render(screen, env)
            _hud(screen, font, n_shots, n_sunk, msg, msg_until)
            pygame.display.flip()
            clock.tick(120)

        sunk = env.run_shot(vx, vy, on_frame=draw_frame)
        n_shots += 1
        if sunk:
            n_sunk += 1
        msg = f"{'SUNK!' if sunk else 'miss'}   selected 1/{N_CANDIDATES}"
        msg_until = pygame.time.get_ticks() + 900
        pygame.time.wait(500)
        env.reset_scene()
        ghost = []
        chosen_ghost = None
        selected_action = None

    def update_selection_preview():
        nonlocal ghost, chosen_ghost, selected_action
        acts = candidate_actions()
        chosen_i, selected_action = select_action(env, acts)
        ghost = [(env.x + float(vx) * GHOST_LEN,
                  env.y + float(vy) * GHOST_LEN)
                 for vx, vy in acts]
        chosen_ghost = ghost[chosen_i]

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
                update_selection_preview()
            elif ev.key == pygame.K_c:
                ghost = []
                chosen_ghost = None
                selected_action = None
            elif ev.key == pygame.K_r:
                env.reset_scene()
                ghost = []
                chosen_ghost = None
                selected_action = None

        render(screen, env)
        _draw_ghosts(screen, env, ghost, chosen_ghost)
        _hud(screen, font, n_shots, n_sunk, msg, msg_until)
        pygame.display.flip()
        clock.tick(60)


def _draw_ghosts(screen, env, ghost, chosen_ghost):
    for gx, gy in ghost:
        pygame.draw.line(screen, GHOST_COL, (env.x, env.y), (gx, gy), 2)
    if chosen_ghost is not None:
        pygame.draw.line(screen, CHOSEN_COL, (env.x, env.y), chosen_ghost, 4)


def _hud(screen, font, shots, sunk, msg, msg_until):
    pygame.draw.rect(screen, COL_HUD_BG, pygame.Rect(0, HEIGHT, WIDTH, 40))
    info = font.render(
        f"Model 2 (image + selection).   Shots: {shots}   Sunk: {sunk}   N={N_CANDIDATES}",
        True, (220, 220, 220))
    screen.blit(info, (10, HEIGHT + 6))
    help_ = font.render("SPACE shoot - G candidates - C clear - R new scene - Q quit",
                        True, (160, 160, 160))
    screen.blit(help_, (10, HEIGHT + 22))
    if msg and pygame.time.get_ticks() < msg_until:
        m = font.render(msg, True, (255, 220, 80))
        screen.blit(m, (WIDTH - m.get_width() - 10, HEIGHT + 6))


if __name__ == "__main__":
    main()
