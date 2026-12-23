"""Training config of one Mip-NeRF 360 scene for the zoom-out protocol.

Starts from the scene's SSS config (budget and schedule) and changes only what the protocol needs:
the images come from `images_box` at their own size, and nu is fixed at 1e4 as in the multi-scale
Blender models.

    python scripts/m360_make_config.py --base configs/garden.json --out <run>/config.json \
        [--set small_scale_prob=0.5 small_scale_window=4]

--set adds further options of train.py (values are parsed as JSON).
"""
import argparse
import json
from pathlib import Path

PROTOCOL_OVERRIDES = {
    "images": "images_box",
    "resolution": 1,
    "nu_degree": 10000,
    "degree_lr": 0,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()
    config = json.loads(args.base.read_text())
    config.update(PROTOCOL_OVERRIDES)
    for assignment in args.set:
        key, value = assignment.split("=", 1)
        config[key] = json.loads(value)
    args.out.write_text(json.dumps(config, indent=1))


if __name__ == "__main__":
    main()
