"""compare/benchmark_with_selection.py - benchmark both models with rollout selection.

For each test shot, each model samples N candidate actions. The benchmark
simulates those candidates invisibly, picks a sinking candidate if present
or otherwise the candidate that finishes closest to the hole, and counts
whether the selected action sinks.
"""

import argparse
import importlib.util
import math
import os
import random
import sys

import numpy as np
import pygame
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from game import MiniGolf, snapshot, privileged_state, random_scene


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


def img_to_tensor(rgb):
    return torch.from_numpy(rgb.transpose(2, 0, 1).astype(np.float32) / 255.0)


def final_distance_to_hole(env):
    hx, hy = env.hole
    return math.hypot(env.x - hx, env.y - hy)


def select_action(ball, pillar, hole, actions):
    sim = MiniGolf()
    best_i = 0
    best_dist = float("inf")

    for i, act in enumerate(actions):
        sim.set_scene(ball, pillar.copy(), hole)
        sunk = sim.run_shot(float(act[0]), float(act[1]))
        dist = 0.0 if sunk else final_distance_to_hole(sim)
        if sunk:
            return act
        if dist < best_dist:
            best_i = i
            best_dist = dist
    return actions[best_i]


def simulate_action(env, ball, pillar, hole, vx, vy):
    env.set_scene(ball, pillar.copy(), hole)
    return env.run_shot(float(vx), float(vy))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", type=int, default=50,
                    help="number of distinct random scenes (default 50)")
    ap.add_argument("--samples-per-scene", type=int, default=100,
                    help="selected shots per scene per model (default 100)")
    ap.add_argument("--candidates", type=int, default=8,
                    help="candidate actions sampled for each selected shot (default 8)")
    ap.add_argument("--seed", type=int, default=42,
                    help="RNG seed for the scene set (default 42)")
    args = ap.parse_args()

    total_per_model = args.scenes * args.samples_per_scene
    total_proposals = total_per_model * args.candidates
    print(f"Selection benchmark: {args.scenes} scenes x {args.samples_per_scene} selected shots "
          f"= {total_per_model} shots per model.")
    print(f"Each selected shot uses {args.candidates} diffusion proposals "
          f"({total_proposals} proposals per model).")

    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    pygame.init()
    pygame.display.set_mode((1, 1))

    s_head, s_ckpt = state_train.load_model(STATE_MODEL_PATH, device="cpu")
    i_enc, i_head, i_ckpt = image_train.load_model(IMAGE_MODEL_PATH, device="cpu")

    rng = random.Random(args.seed)
    scenes = [random_scene(rng) for _ in range(args.scenes)]

    env = MiniGolf()
    s1_sunk = s2_sunk = 0
    s1_total = s2_total = 0

    for i, (ball, pillar, hole) in enumerate(scenes):
        env.set_scene(ball, pillar, hole)
        state_vec = torch.tensor(privileged_state(env), dtype=torch.float32)
        image = img_to_tensor(snapshot(env))

        for _ in range(args.samples_per_scene):
            acts_state = state_train.sample(s_head, s_ckpt, state_vec,
                                            n=args.candidates).numpy()
            selected_state = select_action(ball, pillar, hole, acts_state)
            if simulate_action(env, ball, pillar, hole,
                               selected_state[0], selected_state[1]):
                s1_sunk += 1
            s1_total += 1

            acts_image = image_train.sample(i_enc, i_head, i_ckpt, image,
                                            n=args.candidates).numpy()
            selected_image = select_action(ball, pillar, hole, acts_image)
            if simulate_action(env, ball, pillar, hole,
                               selected_image[0], selected_image[1]):
                s2_sunk += 1
            s2_total += 1

        if (i + 1) % 10 == 0 or i == len(scenes) - 1:
            print(f"  scene {i+1:3d}/{len(scenes)}  "
                  f"Model 1 running: {s1_sunk}/{s1_total} ({100*s1_sunk/s1_total:.1f}%)   "
                  f"Model 2 running: {s2_sunk}/{s2_total} ({100*s2_sunk/s2_total:.1f}%)")

    print()
    print("=" * 64)
    print("FINAL SELECTION RESULTS")
    print("=" * 64)
    print(f"  Model 1 (privileged state):  {s1_sunk:>5d} / {s1_total}   "
          f"({100 * s1_sunk / s1_total:.2f}%)")
    print(f"  Model 2 (96x96 image):       {s2_sunk:>5d} / {s2_total}   "
          f"({100 * s2_sunk / s2_total:.2f}%)")
    print("=" * 64)


if __name__ == "__main__":
    main()
