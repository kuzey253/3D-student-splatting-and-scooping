# Deblurring thread: status report and handoff

State as of 2026-12-13. This report covers everything done on motion-blur deblurring since 2026-12-04. It continues `HANDOFF_TEMPORAL_WINDOW.md` (written 2026-12-08, covers the first four days in more detail) and replaces its "next steps". Read this file first.

**One-paragraph summary.** The goal was to beat CoMoGaussian (ICCV 2025, arXiv 2503.05332) on the Deblur-NeRF synthetic benchmark, starting from our temporal window (one-pass integration over the exposure time). We did not get there. Our best own-code result is 28.97 dB (5-scene mean, test poses as given) against CoMoGaussian's 31.02. Putting the window inside CoMoGaussian's code makes it worse, and eight further ideas tested on top of the original CoMoGaussian code gave no gain. What exists and works: the temporal-window rasterizer in two code bases, a reproduction of CoMoGaussian that matches the paper, an error-breakdown tool, and a set of facts about the benchmark protocol that are easy to get wrong.

All numbers are novel-view PSNR in dB on Deblur-NeRF synthetic camera-motion blur (5 scenes, 600×400, 29 blurry training views and 5 sharp test views per scene), single runs unless stated.

## 1. Where things are

| What | Where |
| --- | --- |
| Our own trainer with the temporal window (SSS base) | `scripts/deblur_train.py`, `scripts/deblur_testpose_eval.py`, rasterizer in `submodules/diff-t-rasterization` (see `HANDOFF_TEMPORAL_WINDOW.md`) |
| Results of the own-code runs | `results/deblur/` (logs, per-run scores, drivers) |
| Everything built on CoMoGaussian's code | `deblur_como/` (this commit) |
| `deblur_como/overlay/` | our new files, to be copied into a CoMoGaussian checkout (commit `cd6d536`) at the same relative paths. No original file is modified. |
| `deblur_como/patches/rasterizer_tw.patch` | turns a copy of `submodules/diff-gaussian-rasterization-pose-backprop` into the temporal-window rasterizer `diff-gaussian-rasterization-tw` |
| `deblur_como/patches/build_fixes_gcc13.diff` | two missing includes needed to build the original code with gcc 13 |
| `deblur_como/drivers/` | queue scripts that produced every number below, plus the NAFNet helper |
| `deblur_como/logs/driver_como.log` | one line per finished run |
| `deblur_como/diag/` | diagnostic scripts and their text reports |
| `deblur_como/mobgs/` | environment setup and log of the MoBGS reproduction (dynamic scenes) |
| `scripts/deblur_como_snapshot.py` | regenerates `deblur_como/` from the working folders |

Paths in the copied files were rewritten: `<ws>` is the workspace directory that holds this repository as `<ws>/sss`, `<conda>` is the conda root. Replace them before running a script. Trained models and full logs are not in git.

### Setting up CoMoGaussian with our additions

1. Clone `github.com/Jho-Yonsei/CoMoGaussian` at commit `cd6d536` into `<ws>/third_party/CoMoGaussian` and apply `patches/build_fixes_gcc13.diff`.
2. Environment: Python 3.10, torch 2.8.0+cu128, `scikit-image==0.19.0` (a newer version crashes the evaluation at iteration 4000), matplotlib.
3. Copy `overlay/` over the checkout.
4. Only for the window variant: copy `submodules/diff-gaussian-rasterization-pose-backprop` to `submodules/diff-gaussian-rasterization-tw`, apply `patches/rasterizer_tw.patch` inside `submodules/`, and `pip install` it. It installs as a separate package `diff_gaussian_rasterization_tw`; the original rasterizer stays in use for plain renders.
5. Data: CoMoGaussian's own release (their Google Drive link), folder `synthetic_camera_motion_blur/<scene>/images_1`. **Use their copy.** See section 2. Their poses for the five scenes are in `deblur_poses/` (with checksums); the images are the same in both releases, so replacing `sparse/` is enough.

All our training variants are thin wrappers that import CoMoGaussian's `train.py`, replace a few functions and call its main loop (`train_orig_keep_kernel.py` is the base wrapper; it also saves the trajectory network next to each checkpoint as `como_kernel.pth`). In-training test numbers are written to `<run>/model/psnr.txt`, not to `train.log`.

## 2. Protocol facts (read before comparing any number)

1. **Which COLMAP poses you use changes the result by 5 dB.** The images of CoMoGaussian's release and of the Deblurring-3DGS release of the same benchmark are byte-identical, but the `sparse/` folders differ in 4 of 5 scenes. Official CoMoGaussian on factory: 23.62 dB with the other copy, 29.46 dB (at 16k iterations) with its own copy. Paper: 29.32. Everything from 2026-12-09 on uses CoMoGaussian's copy; older own-code numbers (section 3) use the other copy.
2. **CoMoGaussian's paper numbers are scored at the given test poses** (no test-time pose optimisation). Our reproduction on their copy confirms this. Earlier statements in `HANDOFF_TEMPORAL_WINDOW.md` and `results/deblur/README.md` that their numbers are "aligned" are wrong.
3. Their `render.py --pose_optimize False` is parsed as `True` (argparse `type=bool`). Pass `--pose_optimize ""`, or read the "Before Pose Optimization" line.
4. The field has two test-pose protocols. Methods with free trajectories (BAD-Gaussians, DeblurGS, Deblur-GS) refine the test poses on the sharp test image; anchored methods (Deblur-NeRF, DP-NeRF, Deblurring 3DGS, CoMoGaussian, CRiM-GS) do not. The gap is 8–10 dB for free-trajectory methods and under 1 dB for anchored ones. This comes from a literature scan done by web agents; verify in the PDFs before citing.
5. **Run-to-run spread of the original CoMoGaussian on factory is large**: 28.92 and 29.46 at 16k with identical settings; the linear-light variant gave 29.23, 29.71 and 30.03. Do not trust a single-run difference below about 1 dB on one scene.
6. Training plateaus after 16k iterations on factory (28.92 at 16k, 29.01 at 40k), so most probes were stopped at 16k (about 21 minutes instead of 56).

Rival numbers used as the bar (CoMoGaussian paper, 40k iterations; read from a page summary, verify before citing):

| Method | factory | cozy2room | pool | tanabata | wine | mean |
| --- | --- | --- | --- | --- | --- | --- |
| CoMoGaussian | 29.32 | 33.34 | 32.45 | 29.53 | 30.45 | 31.02 |
| DP-NeRF | 25.91 | 32.65 | 31.96 | 27.61 | 28.03 | 29.23 |
| Deblur-NeRF | 25.60 | 32.08 | 31.61 | 27.11 | 27.45 | 28.77 |
| Deblurring 3DGS | 24.01 | 31.45 | 31.87 | 27.01 | 26.88 | 28.24 |

## 3. Own code (SSS base + temporal window), final numbers

These complete the rows marked RUNNING in `results/deblur/README.md`. Old pose copy, 30k iterations, adaptive number of windows (`twa`), cubic trajectory (`K4`), window render at test.

| Setting | scoring | factory | cozy2room | pool | tanabata | wine | mean |
| --- | --- | --- | --- | --- | --- | --- | --- |
| no blur model | given poses | 18.22 | 24.86 | 30.22 | 21.35 | 20.54 | 23.04 |
| mean of 5 renders, straight line | given poses | 22.41 | 28.88 | 32.31 | 25.55 | 24.41 | 26.71 |
| window, anchored trajectory | given poses | 23.19 | 30.29 | 32.43 | 25.97 | 25.22 | 27.42 |
| window, anchored, linear light | given poses | 25.71 | 32.18 | 32.47 | 27.67 | 26.82 | **28.97** |
| window, anchored, linear light | aligned | 26.07 | 32.44 | 32.89 | 27.92 | 27.13 | 29.29 |
| window, free trajectory, linear light | aligned | 26.51 | 32.31 | 33.17 | 28.05 | 28.38 | 29.68 |

- Linear light (`GAMMA=1`: average the exposure in linear radiance, then apply the display curve) was worth about 2 dB here. The benchmark's blur was synthesised in linear light.
- Two CoMoGaussian-style parts added to our trainer were negative: per-pixel pass weights from a small CNN (`PIX_W=1`: factory 25.18 vs 25.71, cozy2room unchanged) and a trajectory network (`POSE_NET=1`: cozy2room 31.54 vs 32.18; with a higher learning rate the paths blow up).
- One window is accurate only for short blur (about 5 px per window). Long blur needs several windows, so the one-pass advantage disappears on the scenes that matter (factory: 20–26 px).

## 4. The window inside CoMoGaussian (closed)

`train_tw.py` replaces CoMoGaussian's 9 renders by `TW_WINDOWS` ∈ {1, 2, 4, 8} window passes over its own learned trajectory. Factory, CoMoGaussian's pose copy, test PSNR at 4k / 8k / 12k / 16k:

| Variant | 4k | 8k | 12k | 16k |
| --- | --- | --- | --- | --- |
| original (9 renders) | 25.92 | 28.50 | 29.26 | 29.46 |
| 4 windows | 22.84 | 24.06 | 24.11 | 24.10 |
| 4 windows, 17 trajectory poses | 22.91 | 23.66 | 23.85 | 23.83 |
| 8 windows | 23.82 | 25.92 | 26.24 | 26.53 |

What was measured about the 5 dB gap (4 windows, 16k):

- As a forward model the window is *more* accurate than 9 renders (known camera translation of 20 px, PSNR against 65 renders: 4 windows 48.9, 9 renders 40.0). Gradients agree with finite differences. So it is not a renderer bug.
- The gap splits into a rigid sub-pixel shift of the whole scene (1.8 dB), colour (0.2 dB) and a blurrier scene (3.6 dB; render/truth gradient ratio 0.84 vs 0.93).
- The shift has a clear source: the blurry training images are not centred on the given poses (blur centre of mass is (−0.30, −0.77) px off on average). The original absorbs this offset in its trajectories and keeps the scene in place; the window training pulls the trajectories onto the given pose and moves the scene instead. Starting the window training from the original's state does not prevent it.
- The same displacement appears whenever the sharp render is tied to the given training pose (window, anchored exposure, physical exposure model, 2D prior). Why the scene also ends up blurrier was not found.
- The window's gain over 9 renders is the same on depth edges and on flat regions, so it comes from the continuous trail, not from tracking occlusion over time. This removes the main novelty argument we had planned.
- Eight windows are already slower than nine plain renders (9.5 vs 11.3 it/s).
- Prior art: RoMo-GS (arXiv 2610.24605) integrates each Gaussian analytically over the exposure with scalar compositing. It must be read and cited before any claim about a one-pass exposure integral.

Scripts: `overlay/tw_*.py`; reports: `diag/shift_source_*.txt`, `diag/blur_kernels_factory.txt`, `diag/error_parts.txt`, `diag/edge_check.txt`, `diag/pose_gradient_check.txt`.

## 5. Ideas tested on the original CoMoGaussian (all on factory, their pose copy, 16k unless stated)

Reference: original 29.46 and 28.92 at 16k (two runs), 29.01 at 40k, paper 29.32.

| Idea | Wrapper / driver | Result at 16k | Verdict |
| --- | --- | --- | --- |
| Physical exposure model (uniform time weights, no mask, anchored trajectory) | `train_phys.py`, `run_phys_probe.sh` | 25.37 / 24.30 / 23.95 (anchor / uniform / full) | negative |
| 2D deblurring prior on the sharp render (NAFNet-GoPro, three schedules) | `train_prior.py`, `run_prior_probe.sh` | 20.87 / 20.04 / 20.34 | negative; scene displaced by 1–2 px |
| More trajectory poses | `run_num_poses_probe.sh` | 17 poses 28.57, 33 poses 22.89 | negative, also slower |
| Fewer training views | `train_fewer_views.py`, `run_night_fewer_views.sh` | half 27.56, quarter 18.65 | reference only (3 of 14 runs done) |
| Blur kernel from a 2D network instead of pixels | `prior_kernel_check.py` | NAFNet-implied and learned kernels agree within the tool's own error (length ratio 0.92, direction gap 2.2°) | dead without training |
| More Gaussians (lower densification threshold) | `run_densify_probe.sh` | 0.0001: 29.48 (125k Gaussians, LPIPS 0.046 vs 0.064); 0.00005: 27.67 | no PSNR gain |
| Stochastic exposure (1 or 3 fresh renders of 9 per step, rest cached) | `train_stoch.py`, `run_stoch_probe.sh` | 18.97 / 24.18; only about 2× faster | negative |
| Linear-light averaging | `train_linear.py`, `run_linear_probe.sh`, `run_linear_full_all_scenes.sh` | see below | no gain over the paper |

Linear light in the original CoMoGaussian, all five scenes, 40k iterations:

| | factory | cozy2room | pool | tanabata | wine | mean |
| --- | --- | --- | --- | --- | --- | --- |
| linear light, 16k | 29.23 | 33.27 | 31.83 | 29.40 | 29.88 | 30.72 |
| linear light, 40k | 29.30 | 33.43 | 31.94 | 29.78 | 29.03 | 30.70 |
| CoMoGaussian paper (40k) | 29.32 | 33.34 | 32.45 | 29.53 | 30.45 | 31.02 |

- Two earlier 16k runs on factory gave 30.03 and 29.71, which looked like a gain; the third gave 29.23. It is inside the run-to-run spread.
- Wine drops from 30.11 at 24k to 29.03 at 40k. Not investigated.
- Likely reason it helps our code and not theirs (untested): CoMoGaussian learns per-pixel weights over its renders and can absorb the mismatch itself.

## 6. Where CoMoGaussian's remaining error is

`overlay/error_breakdown.py -m <model> --iteration N --out <folder>` splits the test error by frequency band, direction and image region and writes truth | render | 8× error images. Factory, original model at 40k (`diag/error_breakdown_factory_40k.txt`):

- 65 % of the squared error is above 0.125 cycles/px; the finest band keeps only 0.68 of the truth's power.
- Detail kept is flat over directions (0.75–0.85) and not correlated with the directions the training blur preserves. "Unobserved directions" is not the cause on this scene.
- The error is not concentrated on edges (the 10 % strongest-gradient pixels hold about 20 %). Visually: missing fine texture (bricks, wood grain), thin edge lines, floaters at the image borders.
- More Gaussians do not add the detail (section 5).

So the one measured lead is "fine detail is lost, and the cause is none of: trajectory form, number of poses, capacity, blur direction". This comparison was done on single models, and with the spread of point 5 in section 2 it should be repeated over several runs before building on it.

## 7. Dynamic scenes (parked)

MoBGS (AAAI 2026, public code) was installed and its seesaw scene reproduced: 30.44 dB with its own aligned evaluation, 26.97 unaligned during training. Nothing of ours was put into it. Setup script and log are in `deblur_como/mobgs/`. Its preprocessed Stereo Blur data (6 scenes) is 1.2 GB and not in git.

## 8. Literature notes (from web agents; unverified in the PDFs)

- Open problems the 2024–2026 papers name themselves: training cost of N renders per step; no adaptation to the blur level (CoMoGaussian's own limitation: the same 9 poses for moderate and severe blur; nobody attempted it); low light with blur and noise (LuSh-NeRF, FLED-GS; weak benchmarks); defocus and motion together; specular surfaces under blur.
- Crowded: few views with blur, pose-free and feed-forward methods, new trajectory parameterisations.
- Nobody was found who samples the exposure time stochastically in deblurring NeRF/3DGS; our prototype of it failed (section 5).
- BSGS (ACM MM 2025, arXiv 2510.12493): 30.24 synthetic mean, code not released at the time of checking.

## 9. Suggested next steps

1. Decide first whether the fine-detail lead is real: run `error_breakdown.py` on three or more original models from separate runs and check which numbers are stable.
2. If it is, the cheapest untested hypothesis is the image-border error (floaters, regions seen by few cameras); it was seen in the images but never measured.
3. The blur-level adaptivity that CoMoGaussian names as its own limitation is unattempted in the literature. Our one test in that direction (more windows for longer blur, section 4) was inside the window variant, which has its own unsolved problem; it was not tested in the original with renders.
4. Do not spend more time on: the window inside CoMoGaussian, anchoring the trajectory to the given pose, 2D priors on the sharp render, more poses, more Gaussians.
5. Final numbers must be 40k iterations on all five scenes, on CoMoGaussian's pose copy, at the given test poses, and repeated runs on factory.

## 10. Rules that applied to this work

- Rival code is never modified in place; our changes are new files or patches.
- No number in this report was estimated; when a prediction failed it is listed as failed.
- Nothing here is tuned on the test views except where stated (all probes on factory report test PSNR during training, which is how CoMoGaussian's own code reports it).
