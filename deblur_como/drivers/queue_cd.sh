#!/bin/bash
# 2026-12-09: user decided to measure on CoMoGaussian's own pose copy. pool is skipped (its poses are identical in both copies).
# Lane A: original CoMoGaussian on the remaining scenes, after the running factory_cd job. Lane B: + 4 windows, starts when fewer than 5 of our trainings run.
cd <ws>/runs
ntrain() { pgrep -fc "envs/comogaussian/bin/python train(_tw)?\.py"; }
( while kill -0 2957250 2>/dev/null; do sleep 30; done; SCENES="blurcozy2room blurtanabata blurwine" PORT=6071 ./run_como_repro_cd.sh ) &
( while [ "$(ntrain)" -ge 5 ]; do sleep 60; done; TW_WINDOWS=4 PORT=6072 SCENES="blurfactory blurcozy2room blurtanabata blurwine" ./run_como_tw_cd.sh ) &
wait; echo "CD_QUEUE_DONE $(date +%H:%M)" >> driver_como.log
