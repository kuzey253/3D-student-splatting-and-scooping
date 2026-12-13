"""Copy our CoMoGaussian-based deblurring work into the repository as a sanitized snapshot.

The work lives outside the repository (new files inside a CoMoGaussian checkout, queue scripts and
diagnostics in the runs folder). This script copies those files to `deblur_como/` and rewrites machine
paths: `<ws>` = workspace directory that holds this repository as `<ws>/sss`, `<conda>` = conda root.
No original CoMoGaussian file is copied; the modified rasterizer is stored as a patch.

    [SNAPSHOT_REWRITES="name=placeholder,..."] python scripts/deblur_como_snapshot.py
"""
import os
import shutil
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
WORKSPACE = REPO.parent
COMO = WORKSPACE / "third_party" / "CoMoGaussian"
RUNS = WORKSPACE / "runs"
DIAG = RUNS / "como_20261208" / "diag"
OUT = REPO / "deblur_como"

PATH_REWRITES = [
    (str(WORKSPACE), "<ws>"),
    (str(Path.home() / "miniconda3"), "<conda>"),
    (str(Path.home()), "<home>"),
]
# Further machine-specific names, given at call time as SNAPSHOT_REWRITES="old=new,old2=new2".
for pair in filter(None, os.environ.get("SNAPSHOT_REWRITES", "").split(",")):
    PATH_REWRITES.append(tuple(pair.split("=", 1)))
TEXT_SUFFIXES = {".py", ".sh", ".log", ".txt", ".md", ".patch", ".diff", ".json"}
MAX_IMAGE_BYTES = 1_500_000

# Our new files inside the CoMoGaussian checkout (same relative paths in overlay/).
OVERLAY_FILES = [
    "train_orig_keep_kernel.py",
    "train_tw.py",
    "train_linear.py",
    "train_phys.py",
    "train_prior.py",
    "train_stoch.py",
    "train_fewer_views.py",
    "render_gamma.py",
    "error_breakdown.py",
    "prior_kernel_check.py",
    "gaussian_renderer/twindow.py",
    "tw_checks.py",
    "tw_blur_kernel_check.py",
    "tw_drift_check.py",
    "tw_edge_check.py",
    "tw_extent_gradient_check.py",
    "tw_gradient_bias_check.py",
    "tw_offset_check.py",
    "tw_pose_gradient_check.py",
    "tw_shift_source_check.py",
]
DRIVER_PATTERNS = [
    "run_como_*.sh",
    "run_deblur_*.sh",
    "run_linear_*.sh",
    "run_num_poses_probe.sh",
    "run_densify_probe.sh",
    "run_stoch_probe.sh",
    "run_phys_probe.sh",
    "run_prior_probe.sh",
    "run_prior_kernel_check.sh",
    "run_night_fewer_views.sh",
    "run_orig_kernel_diag.sh",
    "run_tw4_drift_diag.sh",
    "run_tw_fix_probe.sh",
    "finish_tw4_drift_diag.sh",
    "score_factory_tw4_cd.sh",
    "chain_como.sh",
    "night_como.sh",
    "queue_cd.sh",
    "wait_next.sh",
    "wait_gpu_*.sh",
]
TOOL_FILES = ["nafnet_deblur.py", "setup_nafnet.sh"]
RASTERIZER_ORIGINAL = "diff-gaussian-rasterization-pose-backprop"
RASTERIZER_WINDOW = "diff-gaussian-rasterization-tw"
PATCH_EXCLUDES = ["build", "*.egg-info", "__pycache__", "*.so", "glm"]


def sanitize(text):
    """Replace machine-specific paths by placeholders."""
    for old, new in PATH_REWRITES:
        text = text.replace(old, new)
    return text


def copy_file(source, target):
    """Copy one file; text files are sanitized, large images are skipped."""
    target.parent.mkdir(parents=True, exist_ok=True)
    if source.suffix in TEXT_SUFFIXES:
        target.write_text(sanitize(source.read_text(errors="replace")))
    elif source.stat().st_size <= MAX_IMAGE_BYTES:
        shutil.copyfile(source, target)
    else:
        print("skipped (too large):", source.name)


def copy_overlay():
    for relative in OVERLAY_FILES:
        copy_file(COMO / relative, OUT / "overlay" / relative)


def write_rasterizer_patch():
    """Patch that turns a copy of CoMoGaussian's rasterizer into the temporal-window rasterizer."""
    command = ["diff", "-ruN"]
    for pattern in PATCH_EXCLUDES:
        command += ["-x", pattern]
    command += [RASTERIZER_ORIGINAL, RASTERIZER_WINDOW]
    result = subprocess.run(command, cwd=COMO / "submodules", capture_output=True, text=True)
    (OUT / "patches").mkdir(parents=True, exist_ok=True)
    (OUT / "patches" / "rasterizer_tw.patch").write_text(sanitize(result.stdout))


def write_build_patch():
    """The two include fixes needed to build the original code with gcc 13."""
    result = subprocess.run(["git", "diff", "--submodule=diff"], cwd=COMO, capture_output=True, text=True)
    (OUT / "patches" / "build_fixes_gcc13.diff").write_text(sanitize(result.stdout))


def copy_drivers():
    for pattern in DRIVER_PATTERNS:
        for source in sorted(RUNS.glob(pattern)):
            copy_file(source, OUT / "drivers" / source.name)
    for name in TOOL_FILES:
        copy_file(WORKSPACE / "tools" / name, OUT / "drivers" / name)
    mobgs = RUNS / "mobgs_20261209"
    for name in ["setup_env.sh", "run_mobgs_repro.sh", "driver_mobgs.log"]:
        copy_file(mobgs / name, OUT / "mobgs" / name)


def copy_logs_and_diagnostics():
    copy_file(RUNS / "driver_como.log", OUT / "logs" / "driver_como.log")
    for source in sorted(DIAG.iterdir()):
        if source.is_file() and source.suffix in {".py", ".txt", ".png"}:
            copy_file(source, OUT / "diag" / source.name)


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    copy_overlay()
    write_rasterizer_patch()
    write_build_patch()
    copy_drivers()
    copy_logs_and_diagnostics()
    file_count = sum(1 for path in OUT.rglob("*") if path.is_file())
    print("wrote", file_count, "files to", OUT)


if __name__ == "__main__":
    main()
