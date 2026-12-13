# Temporal window for motion blur: handoff

> **Update 2026-12-13:** superseded by `DEBLUR_REPORT.md` for the current state, final numbers and next steps. Two statements below are corrected there: CoMoGaussian's paper numbers are scored at the given test poses, and the COLMAP copy of the data changes results by several dB.

State as of 2026-12-08. This continues `HANDOFF.md` (state 2026-11-28, the Mip-SSS anti-aliasing work); read that file for the repository rules and the earlier milestones. This file covers only the thread that started on 2026-12-04.

Paths: `<ws>` is the workspace directory that contains this repository as `<ws>/sss`. Run outputs are in `<ws>/runs`, data in `<ws>/data`, rasterizer builds in `<ws>/ext_*`. None of those are in git.

The code of this thread and a results snapshot (`results/deblur/`, see its README) were committed and pushed on 2026-12-08 at the user's request, while three training queues were still running; the snapshot marks them. Models, full logs and data stay outside git. Commit or push only with the user's explicit OK each time; the fork is public.

## 1. Goal

An ICML 2027 paper (abstract Jan 14, full paper Jan 22, 2027 AoE) with a positive method contribution. The current candidate:

> **Temporal window.** The in-pixel transmittance window of this project (one Gaussian-moment window per pixel, `--mip_window`) is extended over the exposure time. Each primitive gets a screen velocity; one rasterization pass then renders the motion-blurred image, instead of averaging N sharp renders as the deblurring methods do.

The user's instructions for this thread, in order:

1. Measure on the field's own deblurring benchmarks, not on self-made tests.
2. Use our own code only. No rival code installs.
3. The window need not be tied to SSS; a plain-Gaussian version is allowed later.
4. First get ahead of the published methods on the benchmark table. Hyper-parameter tuning and ablations come after that, not before.
5. Every result table shows our numbers next to the 2025–2026 methods to beat.
6. Quality first, speed measurements afterwards.

## 2. How the user wants to work

- Replies in Turkish, English ML terms kept. Short and plain; the user is not a Gaussian-splatting specialist.
- Durations for ETAs, never clock times.
- Facts only: never report a number that was not produced. When a prediction fails, say so.
- Hypothesis, falsifiable prediction, test. No try-and-see tricks.
- Use results already on disk before recomputing anything.
- Standing OK to start trainings and cheap follow-ups without asking.
- The GPU is shared with the user's other projects. Never touch their processes. Kill only your own jobs, by explicit PID after checking the command line (`pgrep -f <script>` matches your own shell).

## 3. Benchmark and protocol

**Data** (`<ws>/data/deblur`, manifest in `manifest.json`): Deblur-NeRF synthetic camera-motion blur, 5 scenes (`blurcozy2room`, `blurfactory`, `blurpool`, `blurtanabata`, `blurwine`), 600×400, 34 images, every 8th is a sharp test image. Also downloaded and not yet used: 10 real camera-motion scenes, the defocus sets, ExBluRF (8 scenes). Papers call the scenes CozyRoom, Factory, Pool, Tanabata, Trolley (Trolley = wine).

**Two scoring protocols exist in the field** (checked in papers and official code):

| Protocol | Who | Training poses | Test poses |
| --- | --- | --- | --- |
| (a) as given | Deblur-NeRF, DP-NeRF, Deblurring 3DGS, BAGS, and the paper numbers of CRiM-GS / CoMoGaussian | fixed, or the calibrated pose pinned to the middle of the trajectory | used as given |
| (b) aligned | BAD-NeRF, BAD-Gaussians, DeblurGS, Deblur-GS | free | refined on the sharp test image with the scene frozen, then scored |

- The gap between (a) and (b) is 8–10 dB for free-trajectory methods and 0.2–1 dB for anchored ones. Mixed tables explain most conflicting rival numbers (BAD-Gaussians 22.01 in CoMoGaussian's table versus 28–29 elsewhere).
- Our headline number must be protocol (a) with an anchored trajectory. Protocol (b) is a second row.
- CoMoGaussian is arXiv 2503.05332 (ICCV 2025). Its README says `--pose_optimize False` gives the paper numbers.

**Numbers to beat** (Deblur-NeRF synthetic, PSNR; from CoMoGaussian's appendix table via a page summary, verify against the PDF before citing):

| Method | factory | cozy2room | pool | tanabata | wine | mean |
| --- | --- | --- | --- | --- | --- | --- |
| CoMoGaussian | 29.32 | 33.34 | 32.45 | 29.53 | 30.45 | 31.02 |
| DP-NeRF | 25.91 | 32.65 | 31.96 | 27.61 | 28.03 | 29.23 |
| Deblur-NeRF | 25.60 | 32.08 | 31.61 | 27.11 | 27.45 | 28.77 |
| Deblurring 3DGS | 24.01 | 31.45 | 31.87 | 27.01 | 26.88 | 28.24 |
| BAGS | 22.35 | 32.21 | 28.72 | 26.79 | 26.61 | 27.34 |
| Mip-Splatting (no blur model) | 18.21 | 25.25 | 30.57 | 21.54 | 20.82 | 23.28 |

## 4. Code

### Rasterizer (CUDA, `submodules/diff-t-rasterization`)

- `cuda_rasterizer/mip_window.h`: `TWinState`, `twin_init`, `twin_eval`, `twin_update`. The window lives over (x, y, τ). With per-primitive velocity v and A = [I, −v], alpha is the existing 2D window formula with centre A c and covariance A S Aᵀ; the update is 3D moment matching; the window state is stop-gradient.
- `forward.cu` / `backward.cu`: kernel `renderTWindowCUDA`, input `velocities2D`, output `dL_dvel`. Settings flag `mip_twindow`.
- `t_renderer/__init__.py`: `render(..., velocities2D=None)`; reads `pipe.mip_twindow`. It raises with `mip_window > 1`, `mip_kernel_size > 0` or `mip_option_b`.
- Reference and checks: `mip_sss/raster_ref.py::rasterize_twindow` (float64), `scripts/twindow_checks.py` prints `TWINDOW_CHECKS=OK`. With v = 0 the output is bitwise equal to `mip_window = 1`; with the flag off it is bitwise equal to the old build.
- Build: `<ws>/ext_twindow` (use with `PYTHONPATH=<ws>/ext_twindow`). `ext_window` is the older in-pixel-window build, `ext_gb` the official Gaussian Blending.
- Known limits: float32 `powf` loses precision at very large ν (the benchmark config uses ν = 100).

### Training wrapper `scripts/deblur_train.py` (`train.py` itself is unchanged)

Per training image it learns a camera trajectory and forms the blurry image; test views are rendered sharp. Environment variables:

| Variable | Meaning |
| --- | --- |
| `ARM` | `ms<N>` = mean of N sharp renders along the trajectory (`ms1` = no blur model); `tw` = one temporal window; `tw<N>` = exposure cut into N windows; `twa` = adaptive, passes = ceil(path length / `TW_PX`), at most `TW_MAX` |
| `TW_PX`, `TW_MAX` | 5 px and 8 by default |
| `POSE_FREE=1` | free trajectory; without it the old symmetric straight line about the dataset pose |
| `POSE_K` | control offsets per image, Bezier curve (4 = cubic); needs `POSE_FREE=1` |
| `POSE_ANCHOR=1` | the curve is shifted so its mid-exposure point is the dataset pose (protocol a) |
| `POSE_NET=1` | control offsets come from a small MLP on a per-image embedding instead of free parameters |
| `GAMMA=1` | the scene holds linear radiance; gamma 2.2 is applied after the exposure average |
| `POSE_LR`, `POSE_ITERS`, `HOLD`, `SEED` | pose learning rate (1e-3 → 1e-5), schedule length, test hold, seed |

The trajectory is applied to the primitives as a rigid world transform (class `Moved`), so autograd reaches the pose parameters. Learned poses are saved as `blur_poses.pt` (+ `blur_pose_names.txt` from 2026-12-08 on).

### Evaluation and diagnostics (`scripts/`)

- `deblur_testpose_eval.py`: test PSNR raw (protocol a) and after test-pose alignment (protocol b); `TP_WINDOW=1` renders with the pixel window, `GAMMA=1` must match training, `TP_SAVE=<dir>` writes GT | render | error images.
- `deblur_rendermode.py`: point render versus window render of a saved model.
- `deblur_forward_check.py`, `deblur_length_bias.py`, `deblur_grad_check.py`: accuracy of each blur model, its blur-length bias and its gradients against a 65-render reference on a known motion.
- `deblur_testviews.py`: side-by-side test views.

Pitfall: `cfg_args` stores the original model path. A script that evaluates a moved run directory must set `cfg.model_path` itself; only `deblur_testpose_eval.py` does.

### Drivers (`<ws>/runs`)

`run_deblur_fair.sh <arm> <K>` (free), `run_deblur_anch.sh <arm> <K>` (anchored), `run_deblur_gamma.sh` (free + gamma), `run_deblur_gamma_anch.sh` (anchored + gamma), `run_deblur_net.sh` (anchored + gamma + network trajectory). All write to `runs/driver_fair.log`: a `train exit=` line, `RESULT ... raw X aligned Y` lines, then `FAIR_DONE <tag>`. Run directories: `runs/deblur_20261204/<scene>_<tag>`. Config: `runs/deblur_20261204/synth.json` (cap 300k primitives, ν 100, 30k iterations). The older log `driver_deblur.log` holds the first, symmetric-pose runs.

## 5. Results so far

All numbers: Deblur-NeRF synthetic, novel views, PSNR, single runs. "Window render" = test views rendered with the pixel window (temporal window with zero velocity).

### Old setup (symmetric straight-line poses, point render, protocol a)

| Arm | renders | factory | cozy2room | pool | tanabata | wine | mean |
| --- | --- | --- | --- | --- | --- | --- | --- |
| no blur model | 1 | 18.22 | 24.86 | 30.22 | 21.35 | 20.54 | 23.04 |
| one temporal window | 1 | 18.98 | 27.61 | 31.13 | 23.46 | 22.59 | 24.75 |
| adaptive windows | 1.2–4.6 | 22.99 | 28.17 | 31.31 | 24.83 | 23.59 | 26.18 |
| mean of 5 renders | 5 | 22.41 | 28.88 | 32.31 | 25.55 | 24.41 | 26.71 |

### Current setup (cubic Bezier trajectory, adaptive windows, window render)

| Variant | protocol | factory | cozy2room | pool | tanabata | wine | mean |
| --- | --- | --- | --- | --- | --- | --- | --- |
| anchored | (a) raw | 23.19 | 30.29 | 32.43 | 25.97 | 25.22 | 27.42 |
| anchored | (b) aligned | 23.40 | 30.68 | 32.88 | 26.12 | 25.48 | 27.71 |
| free | (b) aligned | 24.17 | 30.32 | 33.15 | 26.10 | 26.18 | 27.98 |
| free + gamma | (b) aligned | 26.51 | 32.31 | running | running | running | |
| anchored + gamma | (a) raw | running | queued | queued | queued | queued | |
| anchored + gamma + network trajectory | (a) raw | running | queued | | | | |

cozy2room, free, aligned: adaptive windows (3.1 passes) 30.32 versus mean of 10 renders 30.11. The window matches the multi-render ceiling of our own pipeline.

### Findings that shaped the setup

1. **One window is accurate only for short blur.** On a known motion its residual grows with blur length and is about twice that of 5 renders at 10–20 px; at 20 px its opacity gradient is 1.4 times too strong, and the trained scene fills with opaque streaks (factory fell from 21.2 dB at 7k steps to 19.0 at 30k). Two windows match 5 renders in residual. This is why the adaptive arm exists.
2. **Sampling with end points over-blurs.** `ms5` recovers 0.8 times the true blur length, so learned lengths are not comparable between arms.
3. **Free poses were wrongly discarded at first.** A free-pose run scored 18.86 raw and was taken for a failure; aligned it scores 29.97. Anchoring costs only about 0.5 dB, so protocol (a) is affordable.
4. **Window-trained models need the window at test time.** Point render of the same model is 1–3.5 dB lower. Always report the window render.
5. **Blur is formed in linear light.** Sharp test renders were 1.5–2.4% too bright on all factory views; the data averages in linear space and then applies gamma, we averaged in sRGB. With `GAMMA=1` the bias falls below 0.4% and PSNR rises by 2.3 dB (factory) and 2.0 dB (cozy2room). Whether the rivals model this is not verified; CoMoGaussian's learned pixel-wise blending weights could absorb it.
6. **Test-pose alignment converges**: 1500 and 6000 steps give the same factory score.

### What CoMoGaussian does (from its paper, partly via a page summary)

Per-image embedding → neural ODE for a rigid trajectory with the calibrated pose in the middle of 9 poses; an unconstrained affine refinement (+0.6 dB); the blurry image is a learned pixel-wise softmax weighting of the 9 renders by a shallow CNN, plus a scalar mask; Mip-Splatting base; 40k iterations; 1.33 h training (Deblurring 3DGS 0.20 h). Its own ablation on real scenes: N = 5 renders 26.90, N = 9 27.85, N = 13 27.81, so its quality depends little on the number of renders.

## 6. Running when this was written

Three queues, results arrive in `runs/driver_fair.log`:

- `twa_freeK4_gamma` on tanabata, wine, pool;
- `twa_anchK4_gamma` on all 5 scenes (this is the headline row);
- `twa_anchK4_gamma_net` on factory and cozy2room.

Check for `FAIR_DONE` lines; if a queue died (the machine rebooted twice in this period and several runs exited silently with codes 132 / 139), relaunch the driver: it skips runs whose `model/point_cloud/iteration_30000` exists.

## 7. Next steps, in order

1. Fill the two gamma rows of the table and compare the anchored + gamma mean with DP-NeRF (29.23) and CoMoGaussian (31.02).
2. Read the network-trajectory test against its free-parameter twin on factory and cozy2room.
3. If a gap to CoMoGaussian remains, the untested differences are: 40k instead of 30k iterations; the base model (SSS untuned, 300k cap, sparse initial cloud) versus their Mip-Splatting; their affine refinement.
4. Two ideas to tie the window closer to the camera motion, not started and not checked for prior art: learn the time density of the exposure (where the camera dwells) and feed it to the window as a non-uniform time profile; carry the trajectory curvature inside one window instead of cutting the curve into straight parts.
5. A test-image-free alignment for free poses: transfer the learned corrections of the neighbouring training cameras to each test camera. Needs a run made after `blur_pose_names.txt` was added.
6. Only after the quality table: speed measurements on an empty GPU (all timings so far are from a shared GPU and do not count), then the real Deblur-NeRF scenes and ExBluRF, then tuning and ablations. Tune on two scenes and report one run of the chosen setting on all scenes.

## 8. Honest assessment

- The window does not add quality by itself. It reaches the multi-render result of the same pipeline with fewer passes; the claim it supports is "same quality, cheaper", and that still needs a clean timing.
- The gains since 2026-12-07 came from the setup (curved trajectories, protocol, linear-light averaging), not from the window.
- We are ahead of CoMoGaussian on one scene (pool) and behind on the others; factory is the largest gap (26.51 aligned with gamma versus 29.32).
