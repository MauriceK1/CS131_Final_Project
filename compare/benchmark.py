"""compare/benchmark.py - quantitative comparison of Model 1 vs Model 2.

Generates 50 random scenes with a fixed seed (so the comparison is exactly
matched: both models get the SAME 50 scenes). For each scene we sample 100
independent actions from each model and simulate them. That's 5,000 shots
per model. We report the make-rate (sunk / 5000) for each.

Run:
    python3 benchmark.py
    python3 benchmark.py --scenes 50 --samples-per-scene 100
"""

import argparse
import importlib.util
import os
import random
import sys

import numpy as np
import pygame
import torch

# ------------------------------------------------------------------
# Path setup
# ------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from game import MiniGolf, snapshot, privileged_state, random_scene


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
def img_to_tensor(rgb):
    return torch.from_numpy(rgb.transpose(2, 0, 1).astype(np.float32) / 255.0)


def simulate_action(env, ball, pillar, hole, vx, vy):
    """Reset env to the given scene, run the shot, return sunk."""
    env.set_scene(ball, pillar, hole)
    return env.run_shot(float(vx), float(vy))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", type=int, default=50,
                    help="number of distinct random scenes (default 50)")
    ap.add_argument("--samples-per-scene", type=int, default=100,
                    help="actions sampled per scene per model (default 100)")
    ap.add_argument("--seed", type=int, default=42,
                    help="RNG seed for the scene set (default 42)")
    args = ap.parse_args()

    total_per_model = args.scenes * args.samples_per_scene
    print(f"Benchmark: {args.scenes} scenes x {args.samples_per_scene} samples "
          f"= {total_per_model} shots per model.")

    # Need a pygame surface for snapshot() to work headlessly.
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    pygame.init();  pygame.display.set_mode((1, 1))

    # Load both models
    s_head, s_ckpt          = state_train.load_model(STATE_MODEL_PATH, device="cpu")
    i_enc,  i_head, i_ckpt  = image_train.load_model(IMAGE_MODEL_PATH, device="cpu")

    # Pre-generate the test scenes with a seeded RNG.
    rng = random.Random(args.seed)
    scenes = [random_scene(rng) for _ in range(args.scenes)]

    env = MiniGolf()
    s1_sunk = s2_sunk = 0
    s1_total = s2_total = 0

    for i, (ball, pillar, hole) in enumerate(scenes):
        # Per scene we get the state vector once and the image once.
        env.set_scene(ball, pillar, hole)
        state_vec = torch.tensor(privileged_state(env), dtype=torch.float32)
        image     = img_to_tensor(snapshot(env))

        # Sample N actions from each model (batched in a single call).
        N = args.samples_per_scene
        acts_state = state_train.sample(s_head, s_ckpt, state_vec, n=N).numpy()
        acts_image = image_train.sample(i_enc, i_head, i_ckpt, image, n=N).numpy()

        # Run each action through the physics and count sinks.
        for vx, vy in acts_state:
            if simulate_action(env, ball, pillar, hole, vx, vy):
                s1_sunk += 1
            s1_total += 1
        for vx, vy in acts_image:
            if simulate_action(env, ball, pillar, hole, vx, vy):
                s2_sunk += 1
            s2_total += 1

        if (i + 1) % 10 == 0 or i == len(scenes) - 1:
            print(f"  scene {i+1:3d}/{len(scenes)}  "
                  f"Model 1 running: {s1_sunk}/{s1_total} ({100*s1_sunk/s1_total:.1f}%)   "
                  f"Model 2 running: {s2_sunk}/{s2_total} ({100*s2_sunk/s2_total:.1f}%)")

    print()
    print("=" * 64)
    print("FINAL RESULTS")
    print("=" * 64)
    print(f"  Model 1 (privileged state):  {s1_sunk:>5d} / {s1_total}   "
          f"({100 * s1_sunk / s1_total:.2f}%)")
    print(f"  Model 2 (96x96 image):       {s2_sunk:>5d} / {s2_total}   "
          f"({100 * s2_sunk / s2_total:.2f}%)")
    print("=" * 64)


if __name__ == "__main__":
    main()
