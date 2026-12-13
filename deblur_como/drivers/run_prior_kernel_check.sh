#!/bin/bash
# Training-free test of "use a 2D deblurring network for the blur kernels, not for the pixels":
# compares CoMoGaussian's learned kernels with the kernels implied by NAFNet-GoPro on the factory scene.
# See third_party/CoMoGaussian/prior_kernel_check.py for what is printed.

ROOT=<ws>
COMO_PYTHON=<conda>/envs/comogaussian/bin/python
NAFNET_PYTHON=<conda>/envs/nafnet/bin/python
MODEL=$ROOT/runs/como_20261208/blurfactory_cd_kerneldiag/model
ITERATION=12000
PRIOR=$ROOT/data/deblur/nafnet_prior/blurfactory/gopro
WORK=$ROOT/runs/como_20261208/diag/prior_kernel_factory
REPORT=$ROOT/runs/como_20261208/diag/prior_kernel_factory.txt

cd "$ROOT/third_party/CoMoGaussian" || exit 1

"$COMO_PYTHON" prior_kernel_check.py -m "$MODEL" --iteration "$ITERATION" --work "$WORK" --stage export || exit 1

"$NAFNET_PYTHON" "$ROOT/tools/nafnet_deblur.py" \
  --input_dir "$WORK/synthetic_blurry" --output_dir "$WORK/synthetic_deblurred" --model gopro || exit 1

"$COMO_PYTHON" prior_kernel_check.py -m "$MODEL" --iteration "$ITERATION" --work "$WORK" --stage compare \
  --prior_dir "$PRIOR" > "$REPORT" || exit 1

grep -E "MEAN|LONGER" "$REPORT"
