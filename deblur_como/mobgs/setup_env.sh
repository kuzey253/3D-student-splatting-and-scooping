#!/bin/bash
# Conda environment "mobgs" for the official MoBGS code (third_party/MoBGS, commit 0a1e0d3).
#
# It starts as a copy of the "comogaussian" environment, because that one already has
# torch 2.8.0 + cu128 (needed for the RTX 5090). On top it adds what the MoBGS README
# asks for: gsplat v1.4.0 and simple-knn, plus mmengine (imported by train.py).

CONDA=<conda>/bin/conda
ENV_DIR=<conda>/envs/mobgs
PIP="$ENV_DIR/bin/pip"
PYTHON="$ENV_DIR/bin/python"
# simple-knn from the CoMoGaussian checkout: same code, already has the missing <cfloat> include.
SIMPLE_KNN=<ws>/third_party/CoMoGaussian/submodules/simple-knn
GSPLAT="git+https://github.com/nerfstudio-project/gsplat.git@v1.4.0"

# CUDA toolkit used for the earlier rasterizer builds.
export CUDA_HOME=<conda>/envs/buildenv
# gsplat's build does not look in the conda toolkit's header folder by itself.
export CPATH=$CUDA_HOME/targets/x86_64-linux/include${CPATH:+:$CPATH}
export LIBRARY_PATH=$CUDA_HOME/targets/x86_64-linux/lib:$CUDA_HOME/lib${LIBRARY_PATH:+:$LIBRARY_PATH}

set -x
if [ ! -d "$ENV_DIR" ]; then
  "$CONDA" create -y -n mobgs --clone comogaussian
fi
"$PIP" install --no-build-isolation "$GSPLAT"
"$PIP" install --no-build-isolation "$SIMPLE_KNN"
"$PIP" install mmengine

# Further imports of the MoBGS code that its README does not list.
"$PIP" install iopath fvcore easydict flow_vis trimesh ffmpeg-python
# MoBGS builds a camera matrix from one-element arrays; numpy >= 1.24 rejects that.
"$PIP" install "numpy==1.23.5"
# pytorch3d: copied from the buildenv environment, which has the same python (3.10)
# and torch (2.8.0+cu128), instead of a half-hour source build.
OTHER_SITE=<conda>/envs/buildenv/lib/python3.10/site-packages
THIS_SITE=$ENV_DIR/lib/python3.10/site-packages
if [ ! -d "$THIS_SITE/pytorch3d" ]; then
  cp -r "$OTHER_SITE"/pytorch3d "$OTHER_SITE"/pytorch3d-0.7.9* "$THIS_SITE"/
fi

cd <ws>/third_party/MoBGS
"$PYTHON" -c "import gsplat, simple_knn, mmengine, pytorch3d, torch; print('IMPORT_OK', gsplat.__version__, torch.__version__)"
echo "SETUP_EXIT $?"
