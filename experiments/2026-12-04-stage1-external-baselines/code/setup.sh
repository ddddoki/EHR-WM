#!/bin/bash
set -eu
cd "$(dirname "$0")"
umask 077
P=${BASELINE_PYTHON:-python}
hub=${HF_ENDPOINT:-https://huggingface.co}
mkdir -p weights
test -s tft_source.py || curl -fsSL --retry 2 --max-time 60 https://raw.githubusercontent.com/rosie068/TFT-multi/main/model.py -o tft_source.py
test -s weights/config.json || curl -fsSL --retry 2 --max-time 60 "$hub/amazon/chronos-2/resolve/main/config.json" -o weights/config.json
test -s weights/model.safetensors || curl -fLsS --retry 2 --max-time 500 "$hub/amazon/chronos-2/resolve/main/model.safetensors?download=true" -o weights/model.safetensors
sha256sum -c - <<'SUMS'
f7dbf2df11d3a07603859674574d4caea5c8e3ec27bbbc418b9e4299eef3b0c2  tft_source.py
ef1143bfdc9c0376d9a056eefca46cb4b1ec3d0ffacd541ff56feb40fb708031  weights/config.json
ddcda3c7508bf2528087723e98a20707cc04b7f370ae275a9fd88078ddba4f42  weights/model.safetensors
SUMS
"$P" -m venv --system-site-packages chronenv
chronenv/bin/python -m pip install --no-deps chronos-forecasting==2.2.2 accelerate==1.10.1
chronenv/bin/python -m pip install transformers==4.49.0 einops==0.8.2 safetensors==0.8.0 psutil==7.2.2
chronenv/bin/python -c 'from chronos import Chronos2Pipeline;print("ready")'
touch chron.ready
