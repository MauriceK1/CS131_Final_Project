# Project Handoff Document

## CS131 Final Project: Mini-Golf Diffusion Policy

What is left is collecting more demonstrations (~100/150 total target) and the demo-day deliverables (slides). This document walks you through what the project is, why every piece of it exists, and how to defend it on demo day.

---

## Part 1 - High-level overview

### The problem

A traditional machine-learning system for a game like mini-golf will average all valid solutions into one prediction. If two valid shots exist from the same starting state - one going LEFT around an obstacle and one going RIGHT - a regression model trained on both will literally predict the AVERAGE of LEFT and RIGHT, which sends the ball straight into the obstacle. That averaging failure is the motivation for the entire project.

### What we built

A two-dimensional mini-golf simulator and two trained diffusion policies that play it. In every round the simulator places the ball, the obstacle (pillar), and the cup at fresh random positions. Sometimes the pillar lies between the ball and the cup (the player must go around); sometimes the pillar is off to one side (a straight shot works). The job of the model is to look at the scene and produce a shot vector `(vx, vy)`.

### Why diffusion (and how this parallels image diffusion models)

Image-generation diffusion models such as Stable Diffusion are trained by taking real images, deliberately corrupting them with random noise, and asking the network to predict the noise that was added. At generation time the model starts from pure random noise and iteratively removes a little noise at each step over 50-1,000 steps until a clean image emerges. The same image-from-noise process can produce many different images from the same text prompt - that is exactly what users of Stable Diffusion expect.

Our policy works the same way. We take real demonstrated actions `(vx, vy)`, deliberately corrupt them with random noise, and train a small neural network to predict the noise that was added. At sampling time we start from random noise and iteratively denoise it for 50 steps until a clean action emerges. Different starting noise produces different actions - which is exactly what we want, because there are multiple valid shots per scene. We are literally running the Stable Diffusion algorithm with two-dimensional images (the action vector) instead of 96 x 96 x 3 images (a picture). Same algorithm, much smaller output.

### The computer-vision part

A diffusion model is only as good as its conditioning signal. We test two of them:

- **Model 1 (privileged):** the network is handed six numbers describing the scene - the (x, y) positions of the ball, the pillar center, and the cup. This is a control-systems demo, not a computer-vision result.
- **Model 2 (image):** the network is handed only the 96 x 96 RGB picture of the table. A small convolutional encoder must extract from raw pixels an embedding of the hole that holds information about the pillar, ball, and hole; the diffusion section then samples actions from the CNN's representation of the hole. **This is the computer-vision result.** The encoder is never told what to look for; it learns object localization end-to-end from the training signal alone.

We then compare the two models on the same 50 random test scenes to see how much the image-conditioned model loses against the privileged baseline.

### The two test folders

- `test1_privileged/train.py` trains Model 1 on `data_privileged.csv` (the coordinate file).
- `test2_image/train.py` trains Model 2 on `data_images.csv` plus the saved PNG files.
- `compare/side_by_side.py` shows both models playing the same scene at the same time.
- `compare/benchmark.py` runs 5,000 shots per model across 50 fixed scenes and reports the make-rates.

---

## Part 2 - Critical questions a skeptical expert might ask, and how to answer them

### Q1. Why is diffusion the right tool here? You only have a 2-D action.

**Answer.** The point of diffusion is not the dimensionality of the output - it is that the output is a sample from a learned distribution. A regression model is forced to commit to one number per input, so on multimodal demonstrations it minimizes mean-squared error by predicting the *average* of the valid options, which for our pillar scenario is the one shot that actually hits the pillar. Diffusion never trains by comparing predicted actions to true actions; it trains on noise, which is fine with a multimodal action distribution. The size of the output is incidental. We could rerun this whole thing with 7-D robot arm actions and the code would barely change.

### Q2. Aren't your "scenes" too simple to count as computer vision? They are just geometric shapes you rendered yourselves.

**Answer.** The scenes are deliberately simple so we can measure the result cleanly. The convolutional network is still doing the canonical CV task of extracting object positions from raw pixel data, and we never tell it where the objects are. We confirm that it is actually doing the perception (and not memorizing positions) by randomizing the ball, the pillar, and the cup all independently every round. If the encoder had memorized a fixed layout, the model would fail on the test scenes that it has never seen. We can also point at the `compare/benchmark.py` numbers - they would not match the privileged baseline if the encoder were not actually extracting the same scene information from pixels.

### Q4. Your dataset is small. Doesn't that invalidate everything?

**Answer.** Two things. First, the entire point of using a diffusion policy rather than a regression model is that diffusion is robust on small datasets with multimodal structure - regression's averaging failure becomes catastrophic exactly when you do not have enough data to wash out individual demonstration choices. Second, training variance is real on small data: two consecutive training runs on the same 50 demos can produce visibly different models. We mitigate that with the `benchmark.py` script, which evaluates each model on 5,000 sampled shots, averaging away the inference-time randomness. For the final submission we are collecting more demonstrations - the architecture does not change.

### Q5. How did you collect the demonstrations? Did you write a heuristic to generate them automatically?

**Answer.** No - every demonstration in the current dataset was played by hand through the `game.py` interface. We deliberately removed any synthetic-data generation from the code so that the dataset cannot be contaminated. The multimodal structure in the data emerges naturally because we alternate which side of the pillar we go around as we play. The diffusion model only sees the resulting human-action distribution.

### Q6. How do you know the CNN actually learned to see the objects?

**Answer.** Two empirical checks. First, the comparison: if the image-conditioned model performs anywhere near the privileged model on `benchmark.py`, the only way that is possible is if the encoder is extracting roughly equivalent information from pixels as the privileged model gets handed for free. Second, the side-by-side demo with the G key: pressing G makes the image-conditioned model sample eight actions from the same scene and draws them as aim lines. If the encoder did not understand the scene, those aim lines would be random; they are not - they cluster around the actually valid shot families.

### Q7. Why 96 x 96? Isn't that too small?

**Answer.** The image only needs to convey the positions of three high-contrast objects on a flat background. 96 x 96 is the smallest size at which the ball remains comfortably visible. Going larger costs training time without buying perceptual headroom. The original diffusion-policy paper (Chi et al. 2023) uses 96 x 96 as the standard image input for control tasks for the same reason - it is the established choice in this subfield, not an arbitrary one. The convolutional encoder is also deliberately small (~23k parameters), which prevents overfitting on the small dataset.

### Q8. Did you actually implement diffusion code?

**Answer.** Yes. We implemented the standard DDPM training objective from Ho et al. 2020 - corrupt clean actions with random noise, train a network to predict the noise, minimize MSE - and the cosine noise schedule from Nichol & Dhariwal 2021. The only library doing any of that math is plain PyTorch, using its basic building blocks (linear layers, convolutional layers, the AdamW optimizer). We did **not** use the `diffusers` library, Stable Diffusion code, or any pretrained model. The whole diffusion pipeline is roughly 60 lines and we can walk through every line.

### Q9. The pillar is sometimes off to the side, allowing a straight shot. Doesn't that undermine the multimodality story?

**Answer.** It actually strengthens it. Half of the time, the pillar is in the way and the optimal action distribution is multimodal (LEFT and RIGHT around the pillar). The other half of the time, a single straight shot is best and the distribution is unimodal. A regression baseline would do fine on the unimodal scenes and would catastrophically average the multimodal ones. A diffusion policy handles both - it produces the unimodal distribution when that is what the data shows and the multimodal one when that is what the data shows. Reporting the model's behavior on a mix is a more honest test than only showing it on the easy case.

### Q10. Is this not just a fancy CNN classifier?

**Answer.** No. A CNN classifier produces one output per input. Our system runs the CNN once, then runs a denoising MLP fifty more times on top of its output to produce *a sample from a distribution*. Two different calls on the same image produce two different actions, because each call starts from fresh random noise. A classifier cannot do that by construction. The G key in `play.py` demonstrates it: eight calls on the same image produce eight visibly different aim lines that cluster into two families.

---

## Part 4 - Slide-by-slide outline for the 5-minute demo

Course guidance is 4 minutes; budget for 4:30 to be safe. Five slides, roughly one minute each.

### Slide 1 - Title + the problem (about 50 seconds)

- Title: **Diffusion Policy for Multimodal Mini-Golf**
- Members: Maurice Korish, Peter Eaton
- One sentence: "Traditional machine learning collapses multiple valid solutions into a single average. We use diffusion to keep the alternatives."
- **Image bookmark:** a clean screenshot of the game at start - the ball at bottom, the pillar in the middle, the cup at top. Pull this from `compare/side_by_side.py` (one pane) or render fresh.

### Slide 2 - Why diffusion (about 60 seconds)

- Explain the regression-fails-on-multimodal-data story in pictures: "Demo A goes LEFT, Demo B goes RIGHT, a regression model predicts the average, which is straight into the pillar."
- Two-line summary of diffusion: "We train a network to predict noise added to actions. At sampling time we start from random noise and iteratively denoise. Same image, different starting noise → different shots."
- One-line parallel: "Same algorithm as Stable Diffusion. The output is just a 2-D action instead of an image."
- **Image bookmark:** the schematic of the regression failure mode (LEFT demo + RIGHT demo + averaged shot hitting pillar). Hand-draw a quick figure or use any vector tool.

### Slide 3 - Our architecture (about 60 seconds)

- Show the two-model setup side by side.
- Model 1 (privileged) - the control baseline. Input: 6 coordinates. Output: 2-D action. Walk through the pipeline: state → diffusion head → action.
- Model 2 (image) - the CS131 contribution. Input: 96 x 96 RGB image. Output: 2-D action. Walk through: image → CNN encoder → 64-D features → diffusion head → action.
- Emphasis: the diffusion head is identical between the two; only the conditioning input changes.
- **Image bookmark:** the architecture diagram from the README. You can screenshot the ASCII diagram or redraw cleanly in PowerPoint/Keynote.

### Slide 4 - The demo (about 60 seconds, mostly live or via gif)

- Live or recorded: the side-by-side viewer in action.
- Press G in both panes to show the ghost-aim-line fan. Specifically point at the fact that the lines cluster on either side of the pillar - this is the multimodal sampling working.
- Press SPACE to take an actual shot; show ball motion in both panes.
- **GIF bookmarks:**
  - `gif_ghost_fan.gif` - record about 6 seconds of pressing G repeatedly in `side_by_side.py` so the audience sees both models fanning out aim lines. Use a screen recorder (QuickTime on Mac, then convert to GIF).
  - `gif_shot.gif` - record about 4 seconds of a SPACE press + the resulting ball motion in both panes.

### Slide 5 - Results + future work (about 60 seconds)

- The headline number from `compare/benchmark.py`: "Model 1 made X / 5000 shots; Model 2 made Y / 5000 shots." Quote whatever the actual numbers turn out to be.
- One-line interpretation: "The image-conditioned model recovers about (Y / X) of the privileged baseline's performance, meaning the CNN encoder is doing most of the work of perceiving the scene without being told what to look for."
- Future work bullet (one only): "Replace the rendered scene with a real camera capture of a physical mini-golf table." This positions the work as a stepping-stone to actual robotics CV.
- **Image bookmark:** the printed terminal output of `benchmark.py` after a real run.

### How to record the GIFs (one-liner)

```bash
# from /Users/petereaton/Desktop/131/final
python3 compare/side_by_side.py        # play with it, screen-record the window
# then convert .mov to .gif:
ffmpeg -i recording.mov -vf "fps=15,scale=720:-1:flags=lanczos" -y demo.gif
```

If ffmpeg is not installed: `brew install ffmpeg`.

---

## Where to look first when you pick this up

1. Read this document, in order.
2. From `final/`, the pipeline runs from scratch like this:
   ```bash
   # Collect more demos (the existing 55 are kept; new shots append):
   python3 game.py
   # Retrain both models on the current dataset:
   python3 test1_privileged/train.py
   python3 test2_image/train.py
   # Quantitative benchmark over 50 scenes x 100 samples per model:
   python3 compare/benchmark.py
   # Live visual comparison:
   python3 compare/side_by_side.py
   ```
3. Read `README.md`. It contains the precise ML input/output for every stage of both models - that is the cheat sheet for hard technical questions.
4. Then collect ~150 real demos in `game.py`, retrain, regenerate the benchmark numbers, and capture the GIFs.

The whole project is currently three Python files in the top level plus four more under `test1_privileged/`, `test2_image/`, and `compare/`. Nothing else.
