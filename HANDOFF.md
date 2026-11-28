# Mip-SSS handoff: goal, design, results, and next steps

State as of 2026-11-28. Repository: this directory (`sss/` in the workspace) on branch `mip-sss`, head `57dd391`, pushed to the user's public fork https://github.com/kuzey253/3D-student-splatting-and-scooping. Read this first, then `ReadMe.md` (the original task spec) and `PLAN.md` (milestones and status), which sit one level up in the workspace, outside this repository, and `NOTES.md` (59 numbered entries: every deviation, finding and decision).

## 1. Overall goal

Add Mip-Splatting's two anti-aliasing filters to **SSS (Student Splatting and Scooping)** and measure the effect with Mip-Splatting's multi-scale protocol.

- **SSS** renders scenes with Student-t components instead of Gaussians. Each component learns its own degree of freedom ν (ν = 1 is Cauchy with heavy tails, ν → ∞ is Gaussian). Opacity can be negative ("scooping"), and training uses SGHMC. Its 2D kernel is `T(u) = [1 + dᵀΣ⁻¹d/ν]^(−(ν+2)/2)`, with peak 1.
- **Mip-Splatting** adds two filters to 3D Gaussian Splatting:
  - a **3D smoothing filter**: σ3 = √0.2 · depth / focal, from the training cameras;
  - a **2D screen-space filter**: convolve with 𝒩(0, sI), s = 0.1 px².

  Both are closed-form for Gaussians.
- **The problem:** a t convolved with a Gaussian is not a t, so the filters need new math. The aim is robustness when rendering at a different scale than training (zoom-out and zoom-in aliasing), not higher quality at the training scale.

## 2. Design (chosen at the M1 gate; pinned in `mip_sss/design.py`)

- **Option A (fast path):** a t on Σ′ = Σ + sI, with opacity scaled by √(|Σ|/|Σ′|). One determinant ratio; exact at s = 0; mass-preserving. Its tails are too heavy for sub-pixel, small-ν components.
- **Option B (exact in the limit):** the t is a scale mixture of Gaussians, λ ~ Gamma((ν+2)/2, rate ν/2), so each node is filtered exactly. It uses an `adaptive_tail` quadrature, K = 12, τ = 1/255, extent ±3 widths, with **Option A as a control variate**: `T_B = T_A + Σ_k ω_k (g_k − h_k)`. Mass and the s = 0 limit are exact for any K. Max alpha error is 2.4e-4 for ν in [1, 1e4].
- **Hybrid:** per component per frame, Option A if λ_min(Σ2)/s ≥ ρ(ν), from the table in `mip_sss/fastpath_table.py` (ε = 1e-3, 10% margin); otherwise Option B. Option A covers every size from ν ≥ 400. There is no Gaussian fallback, so ν always has a gradient.
- **3D filter:** under Option A, the 3D covariance becomes Σ3 + σ3²I and opacity is scaled by √(∏s²/∏(s²+σ3²)). Under Option B the filter is applied per node before projection. σ3 is recomputed before training, after every relocation and every 100 iterations, and stored in the PLY.
- **Accuracy criterion (changed by the user at the gate, NOTES 15):** max alpha error ≤ 1e-3 over the whole domain, with exact limits and exact 2D mass. It replaces the README's relative-error criterion, which would need K = 32.
- **SSS integration (M5):**
  - relocation runs on the 3D-filtered ("effective") opacity;
  - optional filtered scale regularizer;
  - SGHMC unchanged.

### Flags, all default off; with all off the arithmetic is exactly SSS's

| Flag | Kind | Effect |
| --- | --- | --- |
| `--mip_kernel_size s` | pipeline | 2D filter (use 0.1) |
| `--mip_filter_3d`, `--mip_filter_3d_variance 0.2` | pipeline | 3D filter |
| `--mip_option_b` | pipeline | hybrid with Option B, instead of Option A everywhere |
| `--mip_relocate_effective` | optimization | relocate on the effective opacity; needs the 3D filter |
| `--mip_reg_filtered` | optimization | scale regularizer on the filtered scales |
| `--mip_exact_nu_grad` | pipeline | diagnostic: exact ν gradient for fast-path components |

## 3. Milestone status

| Milestone | What | Status | Report |
| --- | --- | --- | --- |
| M1 | PyTorch float64 reference, two independent references (λ-integral, FFT), quadrature study of 121 rules, fast-path table, test suite | done | `results/m1/REPORT.md` |
| M0 | SSS baselines on Colab | done: train 23.45 dB vs paper 23.32; garden 28.07 vs 28.09 | `results/m0/M0_REPORT.md` |
| M2 | 2D filter (Option A) in SSS's CUDA rasterizer | done, GPU-verified | `results/m2/M2_REPORT.md` |
| M3 | 3D smoothing filter (Option A) | done, GPU-verified | `results/m3/M3_REPORT.md` |
| M4 | Option B in CUDA (`mip_optionb.h`), forward and backward | done, GPU-verified. A float32 det mismatch between kernels caused NaNs; found and fixed (NOTES 43–48) | `results/m4/M4_REPORT.md` |
| M5 | SSS integration, relocation drift study, ν-drift diagnosis | done | `results/m5/M5_REPORT.md` |
| M6 | Experiments | **started:** tooling done; pilot partly done (Option B arm missing) | `results/report/index.html`, NOTES 55–59 |

Tests: 562 passing (`python3 -m pytest tests -q`, CPU only, about 3 minutes).

## 4. Key results so far

### Training-resolution sanity (T&T `train`, 7000 iterations, one run each)

All 15 runs fall within 19.61–19.85 dB. Identical configurations differ by up to 0.16 dB between sessions, so there is no regression and no resolved gain. That is expected, because the filters target other scales.

### ν drift (M4–M5)

Under Option B, about 30% of components end at the bound ν = 1 (3% for the fast path alone), which makes Option B rendering 4–5× slower. The cause is the **exact ν gradient**:
- SSS's backward drops the term −½·ln(1 + b/ν)·G (NOTES 13);
- Option B components get the exact gradient.

The evidence (`--mip_exact_nu_grad`):

| Configuration | Share at ν = 1 |
| --- | --- |
| fast path, SSS's gradient | 3.0% |
| fast path, exact gradient everywhere | 50.1% |
| Option B, exact gradient everywhere | 61.6% |

Quality at the training scale is unchanged. FPS drops, because SSS's radius at ν = 1 is 9.9·√λmax against 3·√λmax for large ν. ν = 1 is absorbing: the activation is Hardtanh(1, 1e4).

### Relocation drift (M5, `results/m5/relocation_drift.md`)

SSS's relocation drifts up to 0.17 in alpha even without filters, mostly because it squares its scale factor (an upstream quirk, kept). Relocating the effective opacity cuts the drift for pixel-sized components from 0.10 to 0.01.

### M6 pilot: Blender lego, zoom-out

Single-scale train at 800×800, test at 1/1–1/8 (200 views per scale), 30k iterations. A100 40 GB, one run each. Run: `results/m6/run_20261103_175727`.

PSNR per test scale (dB):

| Configuration | 1/1 | 1/2 | 1/4 | 1/8 |
| --- | --- | --- | --- | --- |
| SSS (cap 300k) | 36.22 | 35.30 | 30.16 | 25.71 |
| Mip-Splatting dda02ab (rerun) | 35.90 | 35.45 | 31.86 | 28.27 |
| SSS + Option A (both filters, effective relocation) | 35.43 | 36.03 | 33.79 | 30.81 |
| SSS + Option B | **lost** (VM died at iteration 1,880/30,000) | | | |

Cost of each run:

| Configuration | Train time | Render FPS | Peak GPU memory | Components |
| --- | --- | --- | --- | --- |
| SSS | 16.8 min | 136 | 4.7 GB | 300k |
| Mip-Splatting | 8.2 min | 345 | 4.8 GB | 294k |
| SSS + Option A | 27.4 min | 43 | 9.0 GB | 300k |

- **New, unexplained finding (NOTES 59):** on lego, SSS + Option A ends with 36.9% of components at ν = 1 (median 36), even with SSS's own ν gradient; plain SSS has 1.2% (median 2,690). On `train` the same filters left ν unchanged. This explains Option A's low FPS. The stats tool estimates that 59% of visible pairs would take the Option B path on this model, so Option B will be expensive on lego.
- **Caveats:** one scene; single stochastic runs; the SSS component cap is provisional; A100 timings don't transfer to the G4.

## 5. Open questions (decisions for the user, or work to do)

1. **Rerun Option B on lego.** It was lost twice to Colab VM loss. Put `lego_b` first in `RUNS`. On the A100 it ran at 14.8 it/s early in training, an estimated 35–60 min.
2. **Diagnose the ν drift under the filters on Blender** (Fig. 15 of the report). Candidate causes: the 2D filter, the 3D filter, effective relocation, or the random 100k-point initialization. Ablate one at a time, at 7k iterations.
3. **Which ν gradient Option B should use** (the user's call, from M5): keep the exact gradient (it drifts), or derive a per-node analogue of SSS's dropped term.
4. **SSS cap for Blender.** Set it per scene from Mip-Splatting's final counts; lego was 294,431.
5. **The full M6 matrix** (README "Experiments"):
   - zoom-out on 8 Blender scenes;
   - zoom-in on 9 Mip-NeRF 360 scenes (train at `-r 8`, test at 8, 4, 2, 1);
   - a sanity check at the training resolution;
   - configurations: SSS · Mip-Splatting · SSS+A · SSS+B hybrid · B with each filter alone · B at several K · the SSS + exact-ν-gradient baseline (gate item 6).

   Report PSNR/SSIM/LPIPS per scale, FPS, train time, memory, component count, and ν histograms. Several seeds are needed for differences under 0.2 dB. Expected per the README: Option B beats Option A mainly at 1/4 and 1/8. **If not, say so; do not tune until it does.**

## 6. How to run things

CPU tests and studies (from the repository root):

```bash
python3 -m pytest tests -q
python3 scripts/m6_report_data.py --out results/report/report_data.json --template results/report/template.html --html results/report/index.html
```

GPU runs go on Google Colab through the `colab` CLI and the runner `scripts/colab/run_m0.sh`:
- It packages the working tree and records the git state and image versions.
- It trains detached and polls with separate short commands.
- It collects each finished run immediately and re-attaches a lost session automatically.
- It answers every remote step with `M0_<STEP>=OK|FAIL`; read those answers, not exit codes.
- Results land in `results/m0/<dry|run>_<timestamp>/`; move them to `results/m6/`.

Example, the lego pilot:

```bash
RUNS="lego_sss:lego:protocol=stmt lego_mip:lego:protocol=stmt,method=mip \
lego_a:lego:protocol=stmt,mip_kernel_size=0.1,mip_filter_3d=true,mip_relocate_effective=true \
lego_b:lego:protocol=stmt,mip_kernel_size=0.1,mip_filter_3d=true,mip_option_b=true,mip_relocate_effective=true"
SESSION=g4 DRY=1 MIP=1 SCENES=lego RUNS="$RUNS" bash scripts/colab/run_m0.sh   # always dry-run first
SESSION=g4 MIP=1 SCENES=lego RUNS="$RUNS" bash scripts/colab/run_m0.sh
```

Run options (not passed to `train.py`):

| Option | Effect |
| --- | --- |
| `protocol=stmt` | multi-scale Blender: train on full resolution, test at all four scales |
| `protocol=zoomin` | 360 scene: train at `-r 8`, render at 8/4/2/1 |
| `method=mip` | Mip-Splatting baseline; the runner's `MIP=1` step clones `dda02ab` and builds it |

Other config keys override `configs/<scene>.json` (Blender scenes use `configs/blender.json`). The runner also takes `PARITY=1 OLD_REF=<sha>` for the flag-off bitwise check, `M3CHECKS`/`M4CHECKS`/`M5CHECKS=1` for the GPU checks, and `ATTACH_ARGS=""` on a 40 GB A100.

Data comes from public URLs: T&T/DB (Inria), Mip-NeRF 360 (Google), and Blender from a Hugging Face mirror whose files were verified file by file against a second mirror. The VM checks a manifest digest (NOTES 55).

## 7. Rules the user set (follow them)

**From the README:**
- Never report numbers you did not produce; mark estimates as estimates.
- Plain SSS must stay bit-for-bit identical with all flags off; re-check with `PARITY=1` after any rasterizer change.
- When a check fails, stop and report; never loosen a tolerance.
- Log every deviation in `NOTES.md`.
- Deliverables: a branch with all flags, the test suite, the quadrature error table, a results table with the commands that produced it, and NOTES.

**Working rules:**
- Python scripts go in `scripts/`.
- Commit regularly (commits are pre-approved).
- **Push only with the user's explicit OK each time.** The fork is public: check every push for `COLAB_GPU_RUNBOOK.md`, `.env` and tokens.
- **GPU:** never start a VM without the user's explicit go-ahead, and quote time and compute units first. G4 costs about 10 units/h; the A100 40 GB about 6.7 units/h; the balance was about 403 units on 2026-11-04.
- Dry-run first, and read its answers.
- Stop the VM when done, kill any keep-alive helpers, and confirm with `attach_session.py` that the backend reports no runtimes.
- Record image versions with every run that will be compared.
- Never print or handle secrets (the HF token lives in `.env`).
- `COLAB_GPU_RUNBOOK.md` (untracked, gitignored) is the user's runbook: read it, never commit it.

**Colab behaviour to expect:** the CLI sometimes loses the session name mid-run ("Session 'g4' not found"), and VMs have vanished during long Option B runs. The runner now handles both partly. G4 and A100 sometimes return 503; retry later.

## 8. Where things are

| Path | Contents |
| --- | --- |
| `mip_sss/` | float64 reference: kernels, quadrature, references, design, relocation, filter3d, analysis |
| `submodules/diff-t-rasterization/cuda_rasterizer/` | CUDA: `forward.cu`, `backward.cu`, `mip_optionb.h` (all Option B per-component code) |
| `scene/nt_model.py`, `train.py`, `t_renderer/` | SSS training with the flags wired in |
| `scene/dataset_readers.py`, `scripts/convert_blender_data.py` | multi-scale Blender (ported verbatim from Mip-Splatting) |
| `scripts/m6_metrics.py` | per-scale PSNR/SSIM/LPIPS |
| `scripts/m0_component_stats.py` | ν and ρ histograms, estimated Option B share |
| `scripts/colab/` | runner, remote steps, pipeline, GPU check scripts |
| `results/m0`–`m6/` | every run (summaries, per-scale metrics, stats, logs) and the milestone reports |
| `results/report/index.html` | full illustrated report (17 figures); also published privately at https://claude.ai/artifact/9kxLtQt6nhTbDkPpCqR8VH |
| `NOTES.md` | decision log; read entries 13, 15–16, 22, 43–59 at least |
