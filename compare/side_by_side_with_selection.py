"""compare/side_by_side_with_selection.py - compare both models with rollout selection.

Both models sample N candidate actions from the same scene. Each candidate is
simulated invisibly, then the candidate that sinks or finishes closest to the
hole is selected and executed visibly.

Keys:
    SPACE / M     both models shoot their selected candidate
    G             sample/select candidates for both panes
    C             clear candidate overlays
    R             new random scene
    Q / ESC       quit
"""

import importlib.util
import math
import os
import sys

import numpy as np
import pygame
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from game import (
    MiniGolf, render, snapshot, privileged_state,
    WIDTH, HEIGHT, COL_HUD_BG, random_scene,
)


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


state_train = _load_module("state_train",
                           os.path.join(ROOT, "test1_privileged", "train.py"))
image_train = _load_module("image_train",
                           os.path.join(ROOT, "test2_image", "train.py"))

STATE_MODEL_PATH = os.path.join(ROOT, "test1_privileged", "model.pt")
IMAGE_MODEL_PATH = os.path.join(ROOT, "test2_image", "model.pt")

PANE_W = WIDTH
PANE_H = HEIGHT
HUD_H = 60
SEP = 8
WIN_W = PANE_W * 2 + SEP
WIN_H = PANE_H + HUD_H

N_CANDIDATES = 8
GHOST_LEN = 130
GHOST_COL = (255, 180, 80)
CHOSEN_COL = (80, 220, 255)


def img_to_tensor(rgb):
    return torch.from_numpy(rgb.transpose(2, 0, 1).astype(np.float32) / 255.0)


def scene_tuple(env):
    return env.ball, env.pillar.copy(), env.hole


def final_distance_to_hole(env):
    hx, hy = env.hole
    return math.hypot(env.x - hx, env.y - hy)


def select_action(env, actions):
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


def endpoints(env, actions):
    return [(env.x + float(vx) * GHOST_LEN,
             env.y + float(vy) * GHOST_LEN) for vx, vy in actions]


def draw_pane(screen, env, x_offset, ghost_endpoints, chosen_endpoint):
    surf = pygame.Surface((PANE_W, PANE_H))
    render(surf, env)
    screen.blit(surf, (x_offset, 0))
    for gx, gy in ghost_endpoints:
        pygame.draw.line(screen, GHOST_COL,
                         (x_offset + int(env.x), int(env.y)),
                         (x_offset + int(gx), int(gy)), 2)
    if chosen_endpoint is not None:
        gx, gy = chosen_endpoint
        pygame.draw.line(screen, CHOSEN_COL,
                         (x_offset + int(env.x), int(env.y)),
                         (x_offset + int(gx), int(gy)), 4)


def draw_hud(screen, font, s1_shots, s1_sunk, s2_shots, s2_sunk, msg, msg_until):
    pygame.draw.rect(screen, COL_HUD_BG, pygame.Rect(0, PANE_H, WIN_W, HUD_H))
    l = font.render(
        f"Selection N={N_CANDIDATES}   Model 1: {s1_sunk}/{s1_shots}    "
        f"Model 2: {s2_sunk}/{s2_shots}",
        True, (220, 220, 220))
    screen.blit(l, (10, PANE_H + 6))
    h = font.render(
        "SPACE shoot selected   G sample/select   C clear   R new scene   Q quit",
        True, (160, 160, 160))
    screen.blit(h, (10, PANE_H + 26))
    if msg and pygame.time.get_ticks() < msg_until:
        m = font.render(msg, True, (255, 220, 80))
        screen.blit(m, (WIN_W - m.get_width() - 10, PANE_H + 6))


def main():
    for path in (STATE_MODEL_PATH, IMAGE_MODEL_PATH):
        if not os.path.exists(path):
            raise SystemExit(f"missing model: {path}\n  train it first.")

    s_head, s_ckpt = state_train.load_model(STATE_MODEL_PATH, device="cpu")
    i_enc, i_head, i_ckpt = image_train.load_model(IMAGE_MODEL_PATH, device="cpu")
    print("loaded both models")

    pygame.init()
    pygame.display.set_caption("Side-by-side with selection: state vs image")
    screen = pygame.display.set_mode((WIN_W, WIN_H))
    font = pygame.font.SysFont("menlo,monospace", 14)
    clock = pygame.time.Clock()

    env_left = MiniGolf()
    env_right = MiniGolf()

    ghost_left, ghost_right = [], []
    chosen_left = chosen_right = None
    action_left = action_right = None
    s1_shots = s1_sunk = s2_shots = s2_sunk = 0
    msg, msg_until = "", 0

    def clear_selection():
        nonlocal ghost_left, ghost_right, chosen_left, chosen_right, action_left, action_right
        ghost_left = []
        ghost_right = []
        chosen_left = None
        chosen_right = None
        action_left = None
        action_right = None

    def new_scene():
        ball, pillar, hole = random_scene()
        env_left.set_scene(ball, pillar, hole)
        env_right.set_scene(ball, pillar, hole)
        clear_selection()

    def update_selection():
        nonlocal ghost_left, ghost_right, chosen_left, chosen_right, action_left, action_right
        s_state = torch.tensor(privileged_state(env_left), dtype=torch.float32)
        i_image = img_to_tensor(snapshot(env_right))
        acts_l = state_train.sample(s_head, s_ckpt, s_state, n=N_CANDIDATES)
        acts_r = image_train.sample(i_enc, i_head, i_ckpt, i_image, n=N_CANDIDATES)
        chosen_i_l, action_left = select_action(env_left, acts_l)
        chosen_i_r, action_right = select_action(env_right, acts_r)
        ghost_left = endpoints(env_left, acts_l)
        ghost_right = endpoints(env_right, acts_r)
        chosen_left = ghost_left[chosen_i_l]
        chosen_right = ghost_right[chosen_i_r]

    def take_shots():
        nonlocal s1_shots, s1_sunk, s2_shots, s2_sunk, msg, msg_until
        if action_left is None or action_right is None:
            update_selection()

        env_left.kick(float(action_left[0]), float(action_left[1]))
        env_right.kick(float(action_right[0]), float(action_right[1]))

        left_done = right_done = False
        t = 0.0
        from game import DT, MAX_T
        while not (left_done and right_done) and t < MAX_T:
            if not left_done:
                st = env_left.step()
                if st:
                    left_done = True
            if not right_done:
                st = env_right.step()
                if st:
                    right_done = True
            t += DT
            screen.fill((0, 0, 0))
            draw_pane(screen, env_left, 0, [], None)
            draw_pane(screen, env_right, PANE_W + SEP, [], None)
            draw_hud(screen, font, s1_shots, s1_sunk, s2_shots, s2_sunk,
                     msg, msg_until)
            pygame.display.flip()
            clock.tick(120)

        hx, hy = env_left.hole
        sunk1 = (env_left.x - hx) ** 2 + (env_left.y - hy) ** 2 < (20 - 2) ** 2
        hx, hy = env_right.hole
        sunk2 = (env_right.x - hx) ** 2 + (env_right.y - hy) ** 2 < (20 - 2) ** 2
        s1_shots += 1
        s2_shots += 1
        if sunk1:
            s1_sunk += 1
        if sunk2:
            s2_sunk += 1
        msg = (f"Model 1: {'SUNK' if sunk1 else 'miss'}    "
               f"Model 2: {'SUNK' if sunk2 else 'miss'}")
        msg_until = pygame.time.get_ticks() + 1300
        pygame.time.wait(450)
        new_scene()

    new_scene()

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
                update_selection()
            elif ev.key == pygame.K_c:
                clear_selection()
            elif ev.key == pygame.K_r:
                new_scene()

        screen.fill((0, 0, 0))
        draw_pane(screen, env_left, 0, ghost_left, chosen_left)
        draw_pane(screen, env_right, PANE_W + SEP, ghost_right, chosen_right)
        draw_hud(screen, font, s1_shots, s1_sunk, s2_shots, s2_sunk, msg, msg_until)
        pygame.display.flip()
        clock.tick(60)


if __name__ == "__main__":
    main()
