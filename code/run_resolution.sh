#!/bin/bash
# Resolution study, question 2: train FNO and CNN at s = 31 and s = 121 with the
# same N = 1000 samples and 4000 steps as the s = 61 runs of the main sweep.
# The FNO uses physical padding (identical to the 9-pixel pad at s = 61).
# Completed runs are skipped. Afterwards:  $PY resolution_study.py
cd "$(dirname "$0")"
PY=${PY:-python}
run () {  # model res extra-flags
  tag=$1_N1000_seed0_res$2$3
  if [ -f ../results/logs/${tag}.json ]; then echo "skip $tag"; return; fi
  echo "start $tag $(date)"
  $PY train.py --model $1 --ntrain 1000 --train_res $2 ${4} --threads 4 > ../results/logs/${tag}.txt 2>&1
  echo "done  $tag $(date) exit=$?"
}
( run fno 31 _ppad --physical_pad; run fno 121 _ppad --physical_pad ) &
( run cnn 31 "" ""; run cnn 121 "" "" ) &
wait
echo "resolution sweep done $(date)"
