"""game.py - the mini-golf game + data collector.

Each round, the ball, pillar (block), and cup (hole) are placed at NEW RANDOM
positions on the table. Sometimes the pillar lies between the ball and the
cup (a bank or curve-around shot is required); sometimes the pillar is off
to one side (a straight shot works). The dataset that results contains both
kinds of scene.

Every shot writes a row to BOTH data files (same row index across both):

  data_privileged.csv   privileged scene data + the action + the result
      ball_x, ball_y, pillar_cx, pillar_cy, hole_x, hole_y, vx, vy, sunk
      (all coordinates normalized to [-1, 1])

  data_images.csv       the image filename + the action + the result
      image, vx, vy, sunk

  data/img_NNNNN.png    the 96x96 RGB pre-shot snapshot of the table

Run:
  python3 game.py        interactive play (opens a window)
"""

import csv
import math
import os
import random

import cv2                          # opencv - used to write the PNG files
import numpy as np
import pygame


# ============================================================================
# Constants
# ============================================================================
WIDTH       = 480
HEIGHT      = 480
BALL_R      = 8
HOLE_R      = 20
PILLAR_W    = 80
PILLAR_H    = 90

# Physics
MAX_SPEED   = 950.0
DAMPING     = 0.45
WALL_BOUNCE = 0.96
STOP_SPEED  = 35.0
DT          = 1 / 240
MAX_T       = 2.8

# Data
IMG_SIZE      = 96
HERE          = os.path.dirname(os.path.abspath(__file__))
DATA_DIR      = os.path.join(HERE, "data")
PRIV_CSV_PATH = os.path.join(HERE, "data_privileged.csv")
IMG_CSV_PATH  = os.path.join(HERE, "data_images.csv")

# Colors
COL_BG     = (34, 139, 34)
COL_WALL   = (60, 40, 20)
COL_HOLE   = (10, 10, 10)
COL_BALL   = (245, 245, 245)
COL_AIM    = (255, 220, 50)
COL_HUD_BG = (20, 20, 20)


# ============================================================================
# Random scene generator
#
# The ball, pillar, and hole are placed independently in their respective
# horizontal bands. Some scenes will have the pillar between ball and hole
# (a bank shot or curve-around is needed); others will have the pillar off
# to one side (a straight shot works).
#
# `rng` lets the benchmark use a seeded generator so its 50 test scenes are
# reproducible.
# ============================================================================
def random_scene(rng=None):
    if rng is None:
        rng = random
    while True:
        ball_xy  = (rng.uniform(60, WIDTH - 60),
                    rng.uniform(HEIGHT - 90, HEIGHT - 45))
        pillar   = pygame.Rect(int(rng.uniform(60, WIDTH - 60 - PILLAR_W)),
                               int(rng.uniform(160, 280)),
                               PILLAR_W, PILLAR_H)
        hole_xy  = (rng.uniform(60, WIDTH - 60),
                    rng.uniform(50, 120))
        if pillar.inflate(BALL_R * 2, BALL_R * 2).collidepoint(ball_xy):
            continue
        if pillar.inflate(HOLE_R, HOLE_R).collidepoint(hole_xy):
            continue
        if math.hypot(ball_xy[0] - hole_xy[0], ball_xy[1] - hole_xy[1]) < 180:
            continue
        return ball_xy, pillar, hole_xy


# ============================================================================
# Mini-golf physics. Custom loop, no third-party physics engine.
# ============================================================================
class MiniGolf:

    def __init__(self):
        self.ball   = (0.0, 0.0)
        self.pillar = pygame.Rect(0, 0, 0, 0)
        self.hole   = (0.0, 0.0)
        self.x = self.y = 0.0
        self.vx = self.vy = 0.0

    def reset_scene(self, rng=None):
        """Roll a brand-new random scene and put the ball at its start."""
        self.ball, self.pillar, self.hole = random_scene(rng)
        self.x, self.y = self.ball
        self.vx = self.vy = 0.0

    def set_scene(self, ball_xy, pillar, hole_xy):
        """Place the ball/pillar/hole at the given locations (used by the
        comparison runner so both models see the SAME scene)."""
        self.ball   = ball_xy
        self.pillar = pillar
        self.hole   = hole_xy
        self.x, self.y = ball_xy
        self.vx = self.vy = 0.0

    def kick(self, vx, vy):
        self.vx = vx * MAX_SPEED
        self.vy = vy * MAX_SPEED

    def step(self):
        # 1) move
        self.x += self.vx * DT
        self.y += self.vy * DT
        # 2) friction
        damp = DAMPING ** DT
        self.vx *= damp
        self.vy *= damp
        # 3) perimeter walls
        if self.x < BALL_R:           self.x = BALL_R;          self.vx = -self.vx * WALL_BOUNCE
        if self.x > WIDTH - BALL_R:   self.x = WIDTH - BALL_R;  self.vx = -self.vx * WALL_BOUNCE
        if self.y < BALL_R:           self.y = BALL_R;          self.vy = -self.vy * WALL_BOUNCE
        if self.y > HEIGHT - BALL_R:  self.y = HEIGHT - BALL_R; self.vy = -self.vy * WALL_BOUNCE
        # 4) pillar collision (closest-point-on-rectangle + reflect along normal)
        p = self.pillar
        cx = max(p.left, min(self.x, p.right))
        cy = max(p.top,  min(self.y, p.bottom))
        dx, dy = self.x - cx, self.y - cy
        d = math.hypot(dx, dy)
        if 1e-6 < d < BALL_R:
            nx, ny = dx / d, dy / d
            self.x = cx + nx * BALL_R
            self.y = cy + ny * BALL_R
            v_into = self.vx * nx + self.vy * ny
            if v_into < 0:
                self.vx -= 2 * v_into * nx
                self.vy -= 2 * v_into * ny
                self.vx *= WALL_BOUNCE
                self.vy *= WALL_BOUNCE
        # 5) sink?
        hx, hy = self.hole
        if (self.x - hx) ** 2 + (self.y - hy) ** 2 < (HOLE_R - 2) ** 2:
            return "sunk"
        # 6) stopped?
        if math.hypot(self.vx, self.vy) < STOP_SPEED:
            return "stopped"
        return None

    def run_shot(self, vx, vy, on_frame=None):
        self.kick(vx, vy)
        t = 0.0
        sunk = False
        while t < MAX_T:
            status = self.step()
            t += DT
            if on_frame is not None:
                on_frame()
            if status == "sunk":
                sunk = True; break
            if status == "stopped":
                break
        return sunk


# ============================================================================
# Rendering
# ============================================================================
def render(surf, env, aim_end=None):
    surf.fill(COL_BG)
    pygame.draw.rect(surf, COL_WALL, env.pillar)
    pygame.draw.circle(surf, COL_HOLE,
                       (int(env.hole[0]), int(env.hole[1])), HOLE_R)
    if aim_end is not None:
        pygame.draw.line(surf, COL_AIM, (env.x, env.y), aim_end, 2)
    pygame.draw.circle(surf, COL_BALL, (int(env.x), int(env.y)), BALL_R)


def snapshot(env):
    """Render the scene to a (H=96, W=96, 3) uint8 RGB numpy array."""
    big   = pygame.Surface((WIDTH, HEIGHT))
    render(big, env)
    small = pygame.transform.smoothscale(big, (IMG_SIZE, IMG_SIZE))
    arr   = pygame.surfarray.array3d(small)                 # pygame: (W, H, 3)
    return arr.transpose(1, 0, 2)                            # -> (H, W, 3)


# ============================================================================
# Privileged-state extraction
# ============================================================================
def privileged_state(env):
    """Return [-1, 1]^6 vector of object positions.

    [ball_x, ball_y, pillar_cx, pillar_cy, hole_x, hole_y]
    Pillar size is fixed in this environment and therefore not included.
    """
    pcx = (env.pillar.left + env.pillar.right) / 2.0
    pcy = (env.pillar.top  + env.pillar.bottom) / 2.0
    return [
        2 * env.x        / WIDTH  - 1,
        2 * env.y        / HEIGHT - 1,
        2 * pcx          / WIDTH  - 1,
        2 * pcy          / HEIGHT - 1,
        2 * env.hole[0]  / WIDTH  - 1,
        2 * env.hole[1]  / HEIGHT - 1,
    ]


# ============================================================================
# Data I/O - writes the SAME shot to both files with the SAME index
# ============================================================================
def save_demo(state, rgb_image, action, sunk, index):
    """Save the same shot to both data files."""
    os.makedirs(DATA_DIR, exist_ok=True)
    name = f"img_{index:05d}.png"

    # File 1: privileged scene data
    is_new = not os.path.exists(PRIV_CSV_PATH)
    with open(PRIV_CSV_PATH, "a", newline="") as f:
        w = csv.writer(f)
        if is_new:
            w.writerow(["ball_x", "ball_y", "pillar_cx", "pillar_cy",
                        "hole_x", "hole_y", "vx", "vy", "sunk"])
        w.writerow([f"{state[0]:.5f}", f"{state[1]:.5f}",
                    f"{state[2]:.5f}", f"{state[3]:.5f}",
                    f"{state[4]:.5f}", f"{state[5]:.5f}",
                    f"{action[0]:.5f}", f"{action[1]:.5f}",
                    int(sunk)])

    # File 2: image data
    bgr = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
    cv2.imwrite(os.path.join(DATA_DIR, name), bgr)
    is_new = not os.path.exists(IMG_CSV_PATH)
    with open(IMG_CSV_PATH, "a", newline="") as f:
        w = csv.writer(f)
        if is_new:
            w.writerow(["image", "vx", "vy", "sunk"])
        w.writerow([name,
                    f"{action[0]:.5f}", f"{action[1]:.5f}",
                    int(sunk)])


def next_index():
    """How many shots are already saved? Both files should match."""
    if not os.path.exists(PRIV_CSV_PATH):
        return 0
    with open(PRIV_CSV_PATH) as f:
        return sum(1 for _ in f) - 1                          # minus the header


# ============================================================================
# Interactive play
# ============================================================================
def interactive():
    pygame.init()
    pygame.display.set_caption("Mini-Golf - collect demos")
    screen = pygame.display.set_mode((WIDTH, HEIGHT + 40))
    font   = pygame.font.SysFont("menlo,monospace", 14)
    clock  = pygame.time.Clock()

    env   = MiniGolf();  env.reset_scene()
    idx   = next_index()
    saved = idx
    sunk_count = 0
    dragging = False
    drag_end = (0, 0)
    msg, msg_until = "", 0

    while True:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                return
            if ev.type == pygame.KEYDOWN and ev.key in (pygame.K_q, pygame.K_ESCAPE):
                return
            if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
                mx, my = ev.pos
                if my < HEIGHT and (mx - env.x) ** 2 + (my - env.y) ** 2 < 40 ** 2:
                    dragging = True
                    drag_end = ev.pos
            if ev.type == pygame.MOUSEMOTION and dragging:
                drag_end = ev.pos
            if ev.type == pygame.MOUSEBUTTONUP and ev.button == 1 and dragging:
                dragging = False
                dx = drag_end[0] - env.x
                dy = drag_end[1] - env.y
                length = math.hypot(dx, dy)
                if length < 4:
                    continue
                power = min(1.0, length / 180.0)
                ang   = math.atan2(-dy, -dx)
                vx    = math.cos(ang) * power
                vy    = math.sin(ang) * power

                # Capture BOTH the privileged state and the image BEFORE the shot.
                state_pre = privileged_state(env)
                img_pre   = snapshot(env)

                def draw_frame():
                    render(screen, env)
                    _hud(screen, font, saved, sunk_count, msg, msg_until)
                    pygame.display.flip()
                    clock.tick(120)

                sunk = env.run_shot(vx, vy, on_frame=draw_frame)
                save_demo(state_pre, img_pre, (vx, vy), sunk, idx)
                idx        += 1
                saved      += 1
                if sunk: sunk_count += 1
                msg        = "SUNK!" if sunk else "miss"
                msg_until  = pygame.time.get_ticks() + 700
                pygame.time.wait(400)
                env.reset_scene()

        aim = None
        if dragging:
            aim = (env.x - (drag_end[0] - env.x), env.y - (drag_end[1] - env.y))
        render(screen, env, aim)
        _hud(screen, font, saved, sunk_count, msg, msg_until)
        pygame.display.flip()
        clock.tick(60)


def _hud(screen, font, saved, sunk_count, msg, msg_until):
    pygame.draw.rect(screen, COL_HUD_BG, pygame.Rect(0, HEIGHT, WIDTH, 40))
    info = font.render(f"Saved: {saved}   Sunk: {sunk_count}   -> data_privileged.csv + data_images.csv",
                       True, (220, 220, 220))
    screen.blit(info, (10, HEIGHT + 6))
    help_ = font.render("Drag from ball to aim - Q to quit",
                        True, (160, 160, 160))
    screen.blit(help_, (10, HEIGHT + 22))
    if msg and pygame.time.get_ticks() < msg_until:
        m = font.render(msg, True, (255, 220, 80))
        screen.blit(m, (WIDTH - m.get_width() - 10, HEIGHT + 6))


if __name__ == "__main__":
    interactive()
