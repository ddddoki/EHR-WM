#!/bin/bash
set -eu
cd "$(dirname "$0")"
fold=$1
pids=()
for arm in TFT GRU; do
 for seed in 1203 1204 1205; do
    tag=oof_${arm}_${seed}_${fold}
    [ ! -f "$tag.json" ] || continue
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "${BASELINE_PYTHON:-python}" -u run.py "$arm" "$seed" "$fold" >"$tag.log" 2>&1 &
    pids+=($!)
 done
done
status=0
while :; do
 live=0
 for pid in "${pids[@]}"; do if kill -0 "$pid" 2>/dev/null; then live=1; fi; done
 if [ "$live" -eq 0 ]; then break; fi
 nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits
 sleep 4
done
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
