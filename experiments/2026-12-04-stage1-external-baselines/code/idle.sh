#!/bin/bash
set -eu
umask 077
cd "$(dirname "$0")"
tag=$1;shift
while true; do
 for gpu in $(nvidia-smi --query-gpu=index --format=csv,noheader,nounits); do
    if mkdir "eval_$gpu.lock" 2>/dev/null; then
      free=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
      procs=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits)
      if [ -z "$procs" ] && [ "$free" -ge 47000 ]; then
        trap 'rmdir "eval_$gpu.lock"' EXIT
        export CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
        echo "$tag GPU $gpu $(date -Is)"
        "$@"
        exit
      fi
      rmdir "eval_$gpu.lock"
    fi
 done
 sleep 7
done
