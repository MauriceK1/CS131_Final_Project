# Mini-Golf Diffusion Policy - Final Deliverable

The whole project lives in this folder.

```
final/
├── game.py                    play the game, collect demos into TWO files
├── data_privileged.csv        (generated) coordinate data per shot
├── data_images.csv            (generated) image filenames per shot
├── data/img_*.png             (generated) one 96x96 RGB PNG per shot
│
├── test1_privileged/          MODEL 1 - trained on coordinate data only
│   ├── train.py
│   ├── play.py
│   └── model.pt               (generated)
│
├── test2_image/               MODEL 2 - trained on image data only
│   ├── train.py
│   ├── play.py
│   └── model.pt               (generated)
│
├── compare/                   the test environment
│   ├── side_by_side.py        watch both models play the same scene at once
│   └── benchmark.py           5,000 runs each over 50 scenes; counts makes
│
└── README.md                  this file
```

## How everything fits together

```
                   ┌─── data_privileged.csv ──► test1_privileged/train.py ──► model.pt ─┐
   game.py ────────┤                                                                    │
   (play + save)   └─── data/img_*.png + data_images.csv ─► test2_image/train.py ──►   ─┤
                                                                              model.pt  │
                                                                                        ▼
                                                                                  compare/
                                                                       side_by_side.py + benchmark.py
```

The game runs once and saves both data files at the same time, one row per shot in each. Each test folder trains its model on only its own file. The comparison environment loads both finished models and runs them on the same scenes.

## One-line description of the experiment

> Train two diffusion policies on the SAME shots, give one the exact coordinates and the other only the image, then measure how close the image-only one gets to the privileged baseline.

---

# Quick start

```bash
cd final
pip install pygame opencv-python torch numpy

# 1. Collect demos (one game session populates BOTH data files at once)
python3 game.py

# 2. Train each model in its own folder
cd test1_privileged   &&  python3 train.py
cd ../test2_image     &&  python3 train.py
cd ..

# 3. Watch a model play alone (in its own folder)
cd test1_privileged   &&  python3 play.py
cd ../test2_image     &&  python3 play.py
cd ..

# 4. The test environment: side-by-side visual comparison
python3 compare/side_by_side.py
#   SPACE = both shoot on the same scene
#   G     = ghost preview (8 sampled aim lines) for both
#   R     = new scene
#   Q     = quit

# 5. The test environment: the 5,000-run benchmark
python3 compare/benchmark.py
#   prints make-rates for both models
```

---

# Specifications and ML input/output of every step

This section is the reference for the TA presentation. Each ML step is described as: what goes in, what comes out, with shapes.

## Stage 0 - Data collection (`game.py`)

Not ML; just produces the training data.

- **Input per round**: nothing - the scene is freshly randomized.
- **Output per shot**:
  - One row in `data_privileged.csv` with 9 numbers: `ball_x, ball_y, pillar_cx, pillar_cy, hole_x, hole_y, vx, vy, sunk`. All coordinates are normalized to `[-1, 1]`. The action `(vx, vy)` is also in `[-1, 1]`. `sunk` is `0` or `1`.
  - One row in `data_images.csv` with `image, vx, vy, sunk`.
  - One PNG `data/img_NNNNN.png` of shape `96 x 96 x 3`, dtype `uint8`.

The same row index appears in both files. They are kept in lockstep so any downstream comparison sees identical demonstrations.

---

## Model 1 - Privileged-state diffusion (`test1_privileged/`)

### What it sees during training

- **Input**: `data_privileged.csv`. For each shot the model reads 6 numbers (the scene) and 2 numbers (the action) and ignores the rest.

### Architecture

A single MLP, no CNN. (No image is ever seen.)

```
state (6)  ┐
time_emb (16) ├───►  Linear(24->128) - SiLU - Linear(128->128) - SiLU - Linear(128->128) - SiLU - Linear(128->2)
noisy_action(2) ┘
                                                                                                       │
                                                                                                       ▼
                                                                                          predicted noise (2)
```

About 50 thousand parameters in total.

### Stage 1 - State extraction (not ML)

- **Input**: live env (ball, pillar, hole positions in pixels).
- **Output**: tensor of shape `(6,)`, float32, values in `[-1, 1]`.

### Stage 2 - Diffusion sampling loop (50 iterations)

- **Input**: the `(6,)` state tensor and the number of samples we want, `n`.
- **Output**: tensor of shape `(n, 2)`, float32, values in `[-1, 1]` - one `(vx, vy)` action per row.

Inside the loop, at every iteration:

#### Stage 2a - One MLP forward pass

- **Input**:
  - `a_t`: current noisy action, shape `(n, 2)`.
  - `t`: current timestep index, shape `(n,)`, integer in `[0, 50)`.
  - `state`: shape `(n, 6)` (the same state vector broadcast `n` times).
- **Output**: predicted noise, shape `(n, 2)`.

#### Stage 2b - One denoising step (just math)

- **Input**: `a_t` and predicted noise `eps_hat`.
- **Output**: a slightly less noisy `a_{t-1}` that becomes the next input.

### Stage 3 - Apply action to physics (not ML)

- **Input**: `(vx, vy)` from Stage 2.
- **Output**: the ball is kicked at `vx * 950` px/s horizontally and `vy * 950` px/s vertically, then the simulator runs until the ball stops or sinks.

### Training loop (what happens during `train.py`)

For 3,000 mini-batches:

1. Sample 64 random demos from `data_privileged.csv` -> `(64, 6)` states + `(64, 2)` actions.
2. Pick a random timestep `t in [0, 50)` per sample -> `(64,)`.
3. Generate random Gaussian noise -> `(64, 2)`.
4. Forward-noise the actions: `a_t = sqrt(abar_t) * a0 + sqrt(1 - abar_t) * eps`. Shape `(64, 2)`.
5. Run the MLP on `[a_t | time_embed(t) | state]` -> predicted noise `(64, 2)`.
6. Loss = MSE between predicted noise and real noise. Shape `()`.
7. Backprop, AdamW step.

Result: `model.pt` containing the MLP weights and the noise schedule.

---

## Model 2 - Image-conditioned diffusion (`test2_image/`)

### What it sees during training

- **Input**: `data_images.csv` + the PNGs in `data/`. Reads each PNG with `cv2.imread`, converts BGR -> RGB, normalizes to `[0, 1]`.

### Architecture

The same diffusion head as Model 1, but the conditioning vector now comes from a CNN encoder that processes the image.

```
                                                  CNN encoder
image (3, 96, 96) ──►  Conv2d-ReLU ──►  Conv2d-ReLU ──►  Conv2d-ReLU ──►  AvgPool ──►  Linear ──►  features (64)
                       (3 -> 16)         (16 -> 32)       (32 -> 64)                                  │
                                                                                                      ▼
                                                                                                 diffusion head
                            time_emb (16) ┐         (Linear-SiLU x 2 then Linear-2)
                            noisy_action(2) ├──►  predicted noise (2)
                            features (64)  ┘
```

About 23 thousand parameters in the encoder, 30 thousand in the head.

### Stage 1 - Render the scene as an image (not ML)

- **Input**: env state.
- **Output**: NumPy array shape `(96, 96, 3)`, dtype `uint8`, values `[0, 255]`.

### Stage 2 - Format for PyTorch (not ML)

- **Input**: `(96, 96, 3)` uint8.
- **Output**: tensor shape `(1, 3, 96, 96)`, float32, values `[0, 1]`.

### Stage 3 - CNN encoder (the computer-vision step)

- **Input**: `(1, 3, 96, 96)` tensor.
- **Output**: features tensor of shape `(1, 64)`.
- **Job**: turn the 27,648 pixel values into a 64-number summary that captures where the ball, pillar, and cup are. Nobody told it to look for those objects; it learned during training that those positions are what matter for predicting the noise correctly.

### Stage 4 - Diffusion sampling loop (50 iterations)

Identical to Model 1 Stage 2, except the conditioning input is the `(64,)` feature vector instead of the `(6,)` privileged state.

- **Input**: features `(1, 64)` + `n` samples to draw.
- **Output**: actions `(n, 2)` in `[-1, 1]`.

Inside the loop:

#### Stage 4a - One MLP forward pass

- **Inputs**: noisy action `(n, 2)`, timestep `(n,)`, features `(n, 64)`.
- **Output**: predicted noise `(n, 2)`.

#### Stage 4b - One denoising step (just math)

- **Input**: `a_t`, predicted noise.
- **Output**: a slightly less noisy `a_{t-1}`.

### Stage 5 - Apply action to physics (not ML)

Same as Model 1 Stage 3.

### Training loop (what happens during `test2_image/train.py`)

For 3,000 mini-batches:

1. Sample 32 random demos -> `(32, 3, 96, 96)` images + `(32, 2)` actions.
2. Random timesteps `(32,)`.
3. Random noise `(32, 2)`.
4. Forward-noise the actions -> `(32, 2)`.
5. Encoder turns images into features `(32, 64)`.
6. MLP head predicts noise `(32, 2)`.
7. Loss = MSE between predicted noise and real noise.
8. Backprop updates BOTH the encoder and the head jointly.

Result: `model.pt` containing the encoder weights, the head weights, and the noise schedule.

---

## The test environment (`compare/`)

### `side_by_side.py`

- Window is a single 968 x 540 pygame surface split into two 480 x 480 panes.
- Both panes show the SAME random scene. Pressing SPACE samples one action from each model, kicks each model's own ball with that action, and steps both physics in lockstep so the comparison is visual and simultaneous.
- `G` overlays 8 sampled aim lines in BOTH panes - the multimodal preview.
- `R` rolls a new scene shared by both panes.

### `benchmark.py`

The headline number for the project.

- Generates 50 random scenes with a fixed RNG seed so they are reproducible and identical for both models.
- For each scene, samples 100 actions from each model in one batched call, simulates each, counts sinks.
- Total: 5,000 shots per model.
- Prints a make-rate per model at the end:

  ```
  Model 1 (privileged state):  ___ / 5000   (__.__%)
  Model 2 (96x96 image):       ___ / 5000   (__.__%)
  ```

CLI flags `--scenes N --samples-per-scene M --seed S` let you change the size of the benchmark.

---

## Libraries used

| Library | What it does in this project |
|---|---|
| `pygame` | Opens the window, draws the table, runs the 60 FPS event loop, handles mouse and keyboard. |
| `opencv-python` (`cv2`) | Writes the per-shot PNGs (`cv2.imwrite`) in `game.py` and reads them back in `test2_image/train.py` (`cv2.imread`). |
| `numpy` | The array type that flows between OpenCV, PyGame, and PyTorch. |
| `torch` (PyTorch) | The neural-network framework. Defines the MLP head, the CNN encoder, the training loop, the model save/load. The only library doing diffusion math. |
| `csv`, `math`, `random`, `os`, `argparse`, `sys`, `importlib.util` | Standard library helpers. |

No diffusion-specific library is used (no `diffusers`, no pretrained models). The DDPM math is hand-coded in plain PyTorch following Ho et al. 2020 and the cosine schedule from Nichol & Dhariwal 2021.
