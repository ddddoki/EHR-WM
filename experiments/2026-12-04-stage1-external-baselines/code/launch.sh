#!/bin/bash
set -eu
umask 077
cd "$(dirname "$0")"
P=${BASELINE_PYTHON:-python}
sed -e '/^from torchvision.utils import make_grid/d' -e 's/from omegaconf import OmegaConf,DictConfig/DictConfig = dict/' -e 's/^       predicted_quantiles =/        predicted_quantiles =/' tft_source.py >tft_adapt.py
for seed in 1203 1204 1205; do
 for model in TFT GRU; do
  tag=${model}_${seed}
  [ ! -f "$tag.json" ] || continue
  while true; do
   for gpu in $(nvidia-smi --query-gpu=index --format=csv,noheader,nounits); do
    free=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
    procs=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits)
    if [ -z "$procs" ] && [ "$free" -ge 47000 ] && mkdir "gpu_$gpu.lock" 2>/dev/null; then
      (trap 'rmdir "gpu_$gpu.lock"' EXIT; export CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader); echo "GPU $gpu $(date -Is)"; "$P" -u run.py "$model" "$seed") > "$tag.log" 2>&1 &
      break 2
    fi
   done
   sleep 6
  done
 done
done
wait
