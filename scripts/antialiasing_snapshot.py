"""Copy the anti-aliasing results into the repository as a sanitized snapshot (`results/antialiasing/`).

The runs live outside the repository. Only small text results (scores, tables, driver scripts, driver logs) are copied;
trained models, images and training logs are not. Machine paths become placeholders: `<ws>` = workspace directory that
holds this repository as `<ws>/sss`, `<conda>` = conda root.

    python scripts/antialiasing_snapshot.py
"""
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
WORKSPACE = REPO.parent
RUNS = WORKSPACE / "runs"
OUT = REPO / "results" / "antialiasing"

PATH_REWRITES = [
    (str(WORKSPACE), "<ws>"),
    (str(Path.home() / "miniconda3"), "<conda>"),
    (str(Path.home()), "<home>"),
]

# target folder -> (root, patterns); the path below the root is kept
RESULT_FILES = {
    "blender_fullres": (RUNS / "run_20261130_ms8", [
        "*/window_eval/window_eval.json", "*/window_eval/window_eval.md", "gb_official/*/gb_eval/gb_eval.json"]),
    "blender_multiscale": (RUNS / "multiscale_20261222", ["blender_multiscale.json", "*/window_eval/window_eval.*"]),
    "mipnerf360": (RUNS / "m360_20261215", [
        "m360_table.md", "m360_crosscheck.md", "*/config.json", "*/window_eval_360/window_eval_360.*",
        "gb_official/*/gb_2x2/gb_2x2.json"]),
    "probe_specular": (RUNS / "specular_20261217", ["*.sh_probe.json"]),
    "probe_group_merge": (RUNS / "group_merge_20261222", ["*.json"]),
    "probe_group_footprint": (RUNS / "group_footprint_20261222", ["*.json"]),
}
DRIVERS = [
    "run_ms8.sh", "run_window_train.sh", "run_multiscale.sh", "run_m360_train.sh", "run_m360_followup.sh",
    "run_m360_gb_rerender.sh", "run_m360_gb_2x2.sh", "run_m360_small_scale.sh", "run_specular_probe.sh",
    "run_group_merge.sh", "run_group_footprint.sh",
]
DRIVER_LOGS = ["driver_m360.log", "driver_m360_small.log", "driver_multiscale.log", "driver_specular.log"]


def copy_text(source, target):
    text = source.read_text()
    for old, new in PATH_REWRITES:
        text = text.replace(old, new)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text)


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    for folder, (root, patterns) in RESULT_FILES.items():
        for pattern in patterns:
            for source in sorted(root.glob(pattern)):
                copy_text(source, OUT / folder / source.relative_to(root))
    for name in DRIVERS:
        copy_text(RUNS / name, OUT / "drivers" / name)
    for name in DRIVER_LOGS:
        copy_text(RUNS / name, OUT / "logs" / name)
    files = [path for path in OUT.rglob("*") if path.is_file()]
    print("wrote", len(files), "files,", sum(path.stat().st_size for path in files) // 1024, "KiB")


if __name__ == "__main__":
    main()
