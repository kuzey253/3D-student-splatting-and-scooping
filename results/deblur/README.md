# Deblurring benchmark results (temporal window thread)

> **Update 2026-12-13:** the rows marked RUNNING below have finished and two statements here were corrected (CoMoGaussian's paper numbers are scored at the given test poses; the COLMAP copy matters). See `DEBLUR_REPORT.md` at the repository root for the final tables and everything done after this snapshot.

Snapshot of 2026-12-08. Context, protocol and code map: `HANDOFF_TEMPORAL_WINDOW.md` at the repository root. All numbers: Deblur-NeRF synthetic camera-motion blur, novel views, PSNR, single runs, 30k iterations. Paths were rewritten: `<ws>` is the workspace directory that holds this repository as `<ws>/sss`.

## Contents

| Path | What |
| --- | --- |
| `driver_deblur.log` | first runs: symmetric straight-line poses (arms sss, ms2, ms5, tw, tw2, twa), with my notes on crashes and restarts |
| `driver_fair.log` | current setup: `train exit=` lines and `RESULT <run> window=<0/1> raw X aligned Y` lines (raw = test poses as given, aligned = after test-pose alignment; window=1 = pixel-window render at test) |
| `drivers/` | the queue scripts that produced the logs |
| `runs/<scene>_<tag>/` | per run: `cfg_args`, `train_seconds`, `train_summary.log` (evaluation and pose-statistics lines of the training log), `testpose_w0.json` / `testpose_w1.json` (per-view rows: raw PSNR, aligned PSNR, SSIM, rotation, translation) where scored |
| `synth.json` | training config (cap 300k primitives, ν 100, 30k iterations) |
| `data_manifest.json` | scenes, hold, image folder, counts, size |
| `diag/` | GT / render / 4× error images of one test view (factory and cozy2room, with and without the linear-light model) and the factory comparison no-model / 5 renders / one window |

Models and full training logs are not in git; they are in `<ws>/runs/deblur_20261204`.

## Run tags

`<arm>` = `sss` (no blur model), `ms<N>` (mean of N renders), `tw` (one temporal window), `tw2` (two), `twa` (adaptive number of windows). No suffix = symmetric straight-line poses. `freeK4` = free cubic Bezier trajectory; `anchK4` = the same curve with its mid point pinned to the dataset pose; `gamma` = linear-light averaging; `net` = trajectory from a small network.

## Tables

### Symmetric straight-line poses, point render, test poses as given

| Arm | renders | factory | cozy2room | pool | tanabata | wine | mean |
| --- | --- | --- | --- | --- | --- | --- | --- |
| sss | 1 | 18.22 | 24.86 | 30.22 | 21.35 | 20.54 | 23.04 |
| tw | 1 | 18.98 | 27.61 | 31.13 | 23.46 | 22.59 | 24.75 |
| twa | 1.2–4.6 | 22.99 | 28.17 | 31.31 | 24.83 | 23.59 | 26.18 |
| ms5 | 5 | 22.41 | 28.88 | 32.31 | 25.55 | 24.41 | 26.71 |
| ms2 | 2 | 20.02 | 27.36 | 31.83 | 23.62 | 22.58 | 25.08 |

### Cubic trajectory, adaptive windows, window render

| Tag | scoring | factory | cozy2room | pool | tanabata | wine | mean |
| --- | --- | --- | --- | --- | --- | --- | --- |
| twa_anchK4 | raw | 23.19 | 30.29 | 32.43 | 25.97 | 25.22 | 27.42 |
| twa_anchK4 | aligned | 23.40 | 30.68 | 32.88 | 26.12 | 25.48 | 27.71 |
| twa_freeK4 | aligned | 24.17 | 30.32 | 33.15 | 26.10 | 26.18 | 27.98 |
| twa_freeK4_gamma | aligned | 26.51 | 32.31 | queued | RUNNING | queued | |
| twa_anchK4_gamma | raw | RUNNING | queued | queued | queued | queued | |
| twa_anchK4_gamma_net | raw | RUNNING | queued | | | | |
| ms10_freeK4 | aligned | stopped | 30.11 | | | | |

RUNNING / queued: in progress when this snapshot was committed (tanabata free + gamma at 88%, factory anchored + gamma at 52%, factory network trajectory at 14%). Their results will appear in `<ws>/runs/driver_fair.log`; this folder must be refreshed afterwards.

### Published numbers on the same scenes (from the CoMoGaussian appendix via a page summary; verify against the PDF before citing; all scored with test poses as given)

| Method | factory | cozy2room | pool | tanabata | wine | mean |
| --- | --- | --- | --- | --- | --- | --- |
| CoMoGaussian | 29.32 | 33.34 | 32.45 | 29.53 | 30.45 | 31.02 |
| DP-NeRF | 25.91 | 32.65 | 31.96 | 27.61 | 28.03 | 29.23 |
| Deblur-NeRF | 25.60 | 32.08 | 31.61 | 27.11 | 27.45 | 28.77 |
| Deblurring 3DGS | 24.01 | 31.45 | 31.87 | 27.01 | 26.88 | 28.24 |
| BAGS | 22.35 | 32.21 | 28.72 | 26.79 | 26.61 | 27.34 |
| Mip-Splatting | 18.21 | 25.25 | 30.57 | 21.54 | 20.82 | 23.28 |

## Caveats

- Single runs, no seeds.
- All timings in `train_seconds` are from a GPU shared by two or three jobs; they are not speed measurements.
- Several runs in `driver_deblur.log` died without a traceback (exit 132 / 139) or with CUDA out-of-memory when other jobs filled the GPU; the machine also rebooted twice. Those rows are marked in the log.
- `ms10` was never completed on all scenes.
