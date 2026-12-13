#!/bin/bash
# One-time setup of NAFNet (2D image deblurring, third_party/NAFNet) as an external sharp-image prior.
# Creates the conda env `nafnet` and downloads the two pretrained motion-deblurring models.
# User OK for this install: 2026-12-10.

set -e

CONDA=<conda>/bin/conda
ENV_PYTHON=<conda>/envs/nafnet/bin/python
NAFNET=<ws>/third_party/NAFNet
WEIGHTS=$NAFNET/experiments/pretrained_models

# Google Drive file ids from NAFNet's readme
GOPRO_WIDTH64_ID=1S0PVRbyTakYY9a82kujgZLbMihfNBLfC
REDS_WIDTH64_ID=14D4V4raNYIOhETfcuuLI3bGLB-OYIv6X

if [ ! -x "$ENV_PYTHON" ]; then
  "$CONDA" create -y -n nafnet python=3.10
fi

# same torch build as the comogaussian env (works on the RTX 5090)
"$ENV_PYTHON" -m pip install torch==2.8.0 torchvision --index-url https://download.pytorch.org/whl/cu128
"$ENV_PYTHON" -m pip install -r "$NAFNET/requirements.txt" gdown

mkdir -p "$WEIGHTS"
"$ENV_PYTHON" -m gdown "$GOPRO_WIDTH64_ID" -O "$WEIGHTS/NAFNet-GoPro-width64.pth"
"$ENV_PYTHON" -m gdown "$REDS_WIDTH64_ID" -O "$WEIGHTS/NAFNet-REDS-width64.pth"

ls -la "$WEIGHTS"
echo "NAFNET_SETUP_DONE"
