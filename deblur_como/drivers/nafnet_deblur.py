"""Deblur every image of a folder with a pretrained NAFNet (single-image motion deblurring).

    conda run -n nafnet python tools/nafnet_deblur.py --input_dir <scene>/images_1 --output_dir <out> --model gopro

The outputs keep the file names and the resolution of the inputs. Used as an external sharp-image prior for the
blurry training views; NAFNet sees each image on its own, so the outputs are not guaranteed to agree across views.
"""
import argparse
import os
import sys

import cv2
import numpy as np
import torch

NAFNET_REPO = "<ws>/third_party/NAFNet"
WEIGHT_FILES = {
    "gopro": "experiments/pretrained_models/NAFNet-GoPro-width64.pth",
    "reds": "experiments/pretrained_models/NAFNet-REDS-width64.pth",
}
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg")


def load_model(model_name):
    """The width-64 NAFNet of the official test configurations, with its pretrained weights."""
    sys.path.insert(0, NAFNET_REPO)
    from basicsr.models.archs.NAFNet_arch import NAFNetLocal

    model = NAFNetLocal(width=64, enc_blk_nums=[1, 1, 1, 28], middle_blk_num=1, dec_blk_nums=[1, 1, 1, 1])
    checkpoint = torch.load(os.path.join(NAFNET_REPO, WEIGHT_FILES[model_name]), map_location="cpu")
    model.load_state_dict(checkpoint["params"], strict=True)
    return model.cuda().eval()


def read_image(path):
    """RGB image as a float tensor of shape (1, 3, H, W) in [0, 1]."""
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return torch.from_numpy(rgb).permute(2, 0, 1)[None].cuda()


def write_image(path, image):
    """Save a (1, 3, H, W) float tensor in [0, 1] as an 8-bit image."""
    rgb = image[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    bgr = cv2.cvtColor((rgb * 255.0).round().astype(np.uint8), cv2.COLOR_RGB2BGR)
    cv2.imwrite(path, bgr)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--model", choices=sorted(WEIGHT_FILES), default="gopro")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    model = load_model(args.model)
    names = sorted(name for name in os.listdir(args.input_dir) if name.lower().endswith(IMAGE_EXTENSIONS))

    with torch.no_grad():
        for name in names:
            deblurred = model(read_image(os.path.join(args.input_dir, name)))
            write_image(os.path.join(args.output_dir, name), deblurred)
    print(f"deblurred {len(names)} images with NAFNet-{args.model} -> {args.output_dir}")


if __name__ == "__main__":
    main()
