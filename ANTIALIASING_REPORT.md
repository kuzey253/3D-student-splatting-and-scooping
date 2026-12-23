# Anti-aliasing thread: status report

State as of 2026-12-23. This is the anti-aliasing part of the project: what was built, the final numbers, what did not work, and how to rerun it. Results snapshot: `results/antialiasing/`.

**Summary.** SSS (Student Splatting and Scooping) has no anti-aliasing: trained at full resolution and rendered at 1/8, it falls to 26.57 dB on multi-scale Blender and 25.30 dB on Mip-NeRF 360. Replacing the single transmittance value of a pixel by four small Gaussian windows raises this to 40.09 and 32.67 dB without retraining. That is within 0.9 dB (Blender) and 0 dB (Mip-NeRF 360) of supersampling the same model. The averages over the four test scales are above Gaussian Blending (GB, arXiv 2511.15102) on both benchmarks. The idea of keeping transmittance as a distribution inside the pixel is GB's; ours is the Gaussian form of the window, the use of several windows per pixel, and the implementation for SSS.

## 1. Method

A pixel normally keeps one number `T`, the transmittance that is left. It cannot tell which part of the pixel is already covered. Here `T` is a Gaussian inside the pixel: mass `T`, centre `c`, covariance `S`, starting as the pixel box (`T = 1`, `S = I/12`). For a splat with screen mean `mu`, covariance `Sigma` and opacity `o`:

    alpha = o * sqrt(|Sigma| / |Sigma + S|) * exp(-1/2 (mu - c)^T (Sigma + S)^-1 (mu - c))
    w     = T * alpha

The covered part `w` is removed and the window is re-fitted to what is left (moment matching of mass, mean and covariance), so it moves away from the covered side. With `K` = 2 or 4 windows the pixel is split into halves or quarters and each part has its own window. For Student-t kernels the same form is used with the t density; all models below use nu = 10,000, which is practically Gaussian, so they do not test the non-Gaussian case.

- Code: `submodules/diff-t-rasterization/cuda_rasterizer/mip_window.h`, `renderWindowCUDA` in `forward.cu` and `backward.cu`, option `--mip_window {1,2,4}`. NOTES.md items 60 and 61.
- Checked against a float64 reference (`scripts/colab/m7_checks.py`): images within 8.8e-5, gradients within 9.2e-5; with the option off the image is bitwise equal to the earlier build.

## 2. Results

PSNR in dB, computed on the whole image, single runs. All models except those of section 2.3 are trained at full resolution only.

### 2.1 Multi-scale Blender (8 scenes, 200 test views)

The low-resolution ground truth is the full-resolution image, composited on white and then box-downsampled. The official low-resolution files darken object edges; GB reports this flaw (its appendix B.2) and corrects it in the same spirit. Scores against the official files are in the JSON files.

| method | 1 | 1/2 | 1/4 | 1/8 | mean |
| --- | --- | --- | --- | --- | --- |
| SSS | 33.92 | 33.59 | 30.08 | 26.57 | 31.04 |
| SSS + 2D Mip filter | 33.69 | 34.65 | 33.44 | 30.87 | 33.16 |
| SSS + 1 window | 33.84 | 35.87 | 37.17 | 36.66 | 35.88 |
| SSS + 2 windows | 33.83 | 35.89 | 37.65 | 38.20 | 36.39 |
| **SSS + 4 windows** | 33.82 | 35.89 | 38.19 | 40.09 | **37.00** |
| SSS, supersampling (reference) | 33.92 | 35.93 | 38.27 | 40.95 | 37.27 |
| GB, official code, our run | 33.78 | 35.67 | 36.71 | 35.66 | 35.46 |
| GB at 2x2, our run | – | 35.87 | 38.15 | 39.61 | – |
| GB, paper | 33.91 | 35.78 | 36.81 | 35.81 | 35.58 |
| GB at 2x2, paper | 33.64 | 35.65 | 37.84 | 39.41 | 36.64 |

### 2.2 Mip-NeRF 360 zoom-out (9 scenes)

GB's protocol: trained at 1/4 (outdoor) or 1/2 (indoor) of the original size, tested at 1, 1/2, 1/4, 1/8 of that, box-downsampled ground truth.

| method | 1 | 1/2 | 1/4 | 1/8 | mean |
| --- | --- | --- | --- | --- | --- |
| SSS | 28.20 | 28.70 | 27.63 | 25.30 | 27.46 |
| SSS + 2D Mip filter | 28.30 | 29.35 | 30.32 | 30.48 | 29.61 |
| SSS + 1 window | 28.31 | 29.44 | 30.87 | 32.02 | 30.16 |
| SSS + 2 windows | 28.31 | 29.45 | 30.94 | 32.33 | 30.26 |
| **SSS + 4 windows** | 28.31 | 29.46 | 31.02 | 32.67 | **30.37** |
| SSS, 4x4 supersampling (reference) | 28.32 | 29.47 | 31.03 | 32.65 | 30.37 |
| GB, official code, our run | 27.00 | 28.01 | 29.27 | 30.31 | 28.65 |
| GB at 2x2, our run | 27.00 | 28.02 | 29.39 | 30.79 | 28.80 |
| GB, paper | 27.55 | 28.62 | 29.92 | 30.58 | 29.17 |
| Mip-Splatting, from the GB paper | 27.50 | 28.27 | 29.22 | 28.89 | 28.47 |

Four windows are above our GB run in 9 of 9 scenes (per scene: `results/antialiasing/mipnerf360/m360_table.md`). Test views, ground truth and metric were cross-checked against GB's own saved images (`m360_crosscheck.md`).

### 2.3 Training variants on Blender

| training | render | 1 | 1/2 | 1/4 | 1/8 | mean |
| --- | --- | --- | --- | --- | --- | --- |
| full resolution, no window | 4 windows | 33.82 | 35.89 | 38.19 | 40.09 | 37.00 |
| full resolution, 4 windows | 4 windows | 34.05 | 35.99 | 38.13 | 39.81 | 37.00 |
| multi-scale (40/20/20/20 %), 4 windows at the small scales | 4 windows | 33.51 | 35.68 | 38.16 | 40.34 | 36.92 |

Training with windows does not raise the mean. Multi-scale training gains 0.25 dB at 1/8 and loses at the larger scales; the supersampling reference at 1/8 stays at 40.95. GB trained on all scales reports 38.39 at 1/8 and 36.19 on average in its paper. The multi-scale model rendered with one window gets 37.23 and 35.94, which is below GB.

### 2.4 How to read the comparison with GB

- Four windows do the same job as GB at 2x2, so GB 2x2 is the fair rival. On Blender the two are equal at 1/2 and 1/4 (+0.02, +0.04 dB) and four windows lead by 0.48 dB at 1/8.
- On Mip-NeRF 360 most of the lead is the SSS base model: 1.31 dB is already there at scale 1 against our GB run, 0.76 dB against the paper.
- Our GB run on Mip-NeRF 360 is about 0.5 dB below the GB paper at scale 1. The cause was not found; use the paper numbers when comparing.
- GB's own script averages the PSNR of the three colour channels, which reads up to 0.23 dB higher than whole-image PSNR.

## 3. What did not work

| idea | test | outcome |
| --- | --- | --- |
| Small-scale training iterations on Mip-NeRF 360 | 2 scenes, half of the iterations | stump +0.1 to +0.2 dB, bonsai -0.3 to +0.1 dB: no net gain |
| Damping the view-dependent colour for specular zoom-in (named as future work by GB) | render-time test, models trained at 1/8 | at most +0.09 dB |
| Merging small splats into groups with view-dependent opacity | 8 scenes, 20 views, 1/8 | 37.37 dB against 36.94 for the best constant opacity and 40.04 without merging |
| Merged groups that also know where they cover, per view | same | 37.56 dB; even an exact coverage mask gives 37.67 |

The remaining error is mostly not aliasing. For structures larger than 8 pixels, the full-resolution Blender models have a mean squared error of 0.96e-4 on training views and 3.04e-4 on test views.

## 4. Open points

- No clean speed comparison. On a shared GPU, four windows took about 6 times as long as the plain render on Mip-NeRF 360.
- LPIPS was not computed for our Mip-NeRF 360 renders.
- No run-to-run spread was measured on Mip-NeRF 360.
- The window was not tested with a clearly non-Gaussian nu.

## 5. Reproducing

`<ws>` is the workspace that holds this repository as `<ws>/sss`. Replace it in the copied driver scripts. Trained models and images are not in git. The window rasterizer is built into `<ws>/ext_window` (`pip install --target`) and used through `PYTHONPATH`.

| step | file |
| --- | --- |
| Blender training and evaluation | `results/antialiasing/drivers/run_ms8.sh`, `run_window_train.sh`, `scripts/window_eval.py` |
| Blender multi-scale training | `drivers/run_multiscale.sh`, `utils/small_scale_train.py` (off by default) |
| Mip-NeRF 360 data, training, evaluation | `scripts/m360_box_data.py`, `scripts/m360_make_config.py`, `drivers/run_m360_train.sh`, `scripts/window_eval_360.py`, `scripts/m360_collect.py` |
| GB on Mip-NeRF 360 and the cross-check | `drivers/run_m360_followup.sh`, `run_m360_gb_rerender.sh`, `run_m360_gb_2x2.sh`, `scripts/m360_gb_2x2.py`, `scripts/m360_crosscheck.py` |
| Negative tests | `scripts/specular_sh_probe.py`, `scripts/group_merge_probe.py`, `scripts/group_footprint_probe.py` and their drivers |
| Refresh the snapshot | `scripts/antialiasing_snapshot.py` |
