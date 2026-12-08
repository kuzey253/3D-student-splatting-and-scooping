"""Prepare the datasets on a local machine (the Colab runner's data step, without Colab).

Reads the archives in <data>/zips and writes
  <data>/nerf_synthetic/<scene>   the converter's input (only the files it reads)
  <data>/blender_ms/<scene>       multi-scale Blender, as scripts/convert_blender_data.py writes it
  <data>/mipnerf360/<scene>       360_v2.zip, extracted in full (7 scenes)
  <data>/mipnerf360_extra/<scene> 360_extra_scenes.zip, extracted in full (flowers, treehill)
  <data>/tandt_db/{tandt,db}/<scene>

The Blender archive must match the manifest digest pinned in scripts/colab/remote_m0.py (NOTES 55).
zipfile checks every member's CRC-32 while extracting. Finished parts are skipped on a rerun.

    python scripts/local_data.py --data ../data [--only blender 360 360_extra tandt]
"""
import argparse
import importlib.util
import json
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

SSS = Path(__file__).resolve().parents[1]
ARCHIVES = {"blender": "nerf_synthetic.zip", "360": "360_v2.zip", "360_extra": "360_extra_scenes.zip",
            "tandt": "tandt_db.zip"}
SIZES = {"nerf_synthetic.zip": 1675257656, "360_v2.zip": 12535427936, "360_extra_scenes.zip": 4488140217,
         "tandt_db.zip": 682628995}  # Content-Length of each URL on 2026-11-28


def remote_m0():
    spec = importlib.util.spec_from_file_location("remote_m0", SSS / "scripts/colab/remote_m0.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def check_size(z):
    if z.stat().st_size != SIZES[z.name]:
        raise RuntimeError(f"{z.name}: {z.stat().st_size} bytes, expected {SIZES[z.name]}")


def extract_all(z, dest):
    """Extract a whole archive into dest (CRC-checked); a marker file records completion."""
    marker = dest / f".extracted_{z.name}"
    if marker.exists():
        print(f"{z.name}: already extracted in {dest}")
        return
    check_size(z)
    dest.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with zipfile.ZipFile(z) as f:
        f.extractall(dest)
        n = sum(not i.is_dir() for i in f.infolist())
    marker.write_text(f"{n} files\n")
    print(f"{z.name}: {n} files into {dest} in {time.time() - t0:.0f}s")


def blender(zips, data):
    m0 = remote_m0()
    z = zips / ARCHIVES["blender"]
    check_size(z)
    raw, out = data / "nerf_synthetic", data / "blender_ms"
    with zipfile.ZipFile(z) as f:
        keep, digest = m0.blender_members(f.infolist())
        if digest != m0.BLENDER_MANIFEST_SHA256:
            raise RuntimeError(f"manifest {digest} != pinned {m0.BLENDER_MANIFEST_SHA256}")
        print(f"nerf_synthetic.zip: manifest digest matches the pinned one ({len(keep)} files)")
        for scene in m0.BLENDER_SCENES:
            if (out / scene / "metadata.json").exists():
                continue
            for rel, info in keep.items():
                if rel.startswith(scene + "/"):
                    target = raw / rel
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with f.open(info) as src, open(target, "wb") as dst:
                        shutil.copyfileobj(src, dst, 1 << 20)
    out.mkdir(parents=True, exist_ok=True)
    for scene in m0.BLENDER_SCENES:
        meta = out / scene / "metadata.json"
        if not meta.exists():
            t0 = time.time()
            p = subprocess.run([sys.executable, "-I", str(SSS / "scripts/convert_blender_data.py"), "--blender_dir",
                                str(raw), "--object_name", scene, "--out_dir", str(out)],
                               capture_output=True, text=True, cwd=SSS)
            if p.returncode:
                print((p.stdout + p.stderr)[-3000:])
                raise RuntimeError(f"converting {scene} failed")
            print(f"{scene}: converted in {time.time() - t0:.0f}s")
        m = json.loads(meta.read_text())
        n = {k: len(m[k]["file_path"]) for k in ("train", "test")}
        if n != {"train": 400, "test": 800}:
            raise RuntimeError(f"{scene}: unexpected multi-scale counts {n}")
        print(f"{scene}: multi-scale {n}, {len(list((out / scene).glob('images_*/*.png')))} images on disk")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--only", nargs="*", default=list(ARCHIVES), choices=list(ARCHIVES))
    a = ap.parse_args()
    data, zips = a.data.resolve(), a.data.resolve() / "zips"
    if "blender" in a.only:
        blender(zips, data)
    if "360" in a.only:
        extract_all(zips / ARCHIVES["360"], data / "mipnerf360")
    if "360_extra" in a.only:
        extract_all(zips / ARCHIVES["360_extra"], data / "mipnerf360_extra")
    if "tandt" in a.only:
        extract_all(zips / ARCHIVES["tandt"], data / "tandt_db")
    print(f"disk free: {shutil.disk_usage(data).free / 1e9:.0f} GB")


if __name__ == "__main__":
    main()
