#!/bin/bash
# Dataset-size sweep: FNO and CNN queues run concurrently (4 CPU threads each).
# Completed runs (results/logs/<tag>.json exists) are skipped, so the sweep can be resumed.
# Recommended launch (keeps the Mac awake and survives closing the terminal):
#   PY=~/miniforge3/envs/phifd/bin/python nohup caffeinate -i ./run_all.sh > ../results/sweep.log 2>&1 &
cd "$(dirname "$0")"
PY=${PY:-python}
STEPS=${STEPS:-4000}
mkdir -p ../results/logs
run_queue () {
  model=$1
  for N in 100 250 500 1000 2000; do
    tag=${model}_N${N}_seed0
    if [ -f ../results/logs/${tag}.json ]; then echo "skip $tag"; continue; fi
    echo "start $tag $(date)"
    $PY train.py --model $model --ntrain $N --steps $STEPS --threads 4 > ../results/logs/${tag}.txt 2>&1
    echo "done  $tag $(date) exit=$?"
  done
}
run_queue fno &
run_queue cnn &
wait
echo "sweep done $(date)"
