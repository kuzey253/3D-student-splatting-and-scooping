#!/bin/bash
# 2026-11-30: the zoom-out comparison on ALL 8 multi-scale Blender scenes (user: lego alone is not a fair comparison).
# Fixed nu = 1e4 SSS, trained at 1/1 (STMT); per scene: k x k supersampling table (20 views) + window models (3 views, 1/8 and 1/4).
R=<ws>/runs
cd <ws>/sss; PY=../.venv/bin/python
export M0_MIP=<ws>/third_party/mip-splatting M0_ROOT=$R/run_20261130_ms8 M0_DATA=<ws>/data/blender_ms
mkdir -p $M0_ROOT/lego_nu1e4; cp ../runs/checks_20261128/env.json $M0_ROOT/
{ echo "head $(git rev-parse HEAD)"; echo "status:"; git status --short; git diff; } > $M0_ROOT/GIT_STATE.txt
blend() { # scene model
  $PY scripts/blend_probe.py --model $2 --out $M0_ROOT/$1_nu1e4/blend --models mip gb gm gms2 gms4 --levels 3 2 --views 0 80 160 --save_images 0 > $M0_ROOT/$1_nu1e4/blend.log 2>&1
  echo "$1 blend exit=$?" >> $R/driver_ms8.log; }
blend lego $R/run_20261128_fixed_nu/lego_nu1e4/model
for s in chair drums ficus hotdog materials mic ship; do
  $PY scripts/colab/m0_pipeline.py --runs "${s}_nu1e4:$s:protocol=stmt,degree_lr=0,nu_degree=10000" >> $M0_ROOT/pipeline.log 2>&1
  echo "$s train exit=$?" >> $R/driver_ms8.log
  M=$M0_ROOT/${s}_nu1e4/model
  $PY scripts/ss_equiv.py --model $M --out $M0_ROOT/${s}_nu1e4/ss_equiv > $M0_ROOT/${s}_nu1e4/ss_equiv.log 2>&1; echo "$s ss_equiv exit=$?" >> $R/driver_ms8.log
  blend $s $M
done
echo ALL_DONE >> $R/driver_ms8.log
