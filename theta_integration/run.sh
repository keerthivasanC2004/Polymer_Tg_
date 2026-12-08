#!/usr/bin/env bash
# Run from any directory. PYTHON may point to a CPU or CUDA PyTorch environment.
set -euo pipefail
cd "$(dirname "$0")/.."
out=${1:?Usage: theta_integration/run.sh NEW_OUTPUT_DIRECTORY [reconstruction options]}
shift
mkdir -p "$(dirname "$out")"
mkdir "$out"
python_cmd=${PYTHON:-python}
export USE_TF=0 MPLBACKEND=Agg
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
export TF_NUM_INTRAOP_THREADS=${TF_NUM_INTRAOP_THREADS:-2}
export TF_NUM_INTEROP_THREADS=${TF_NUM_INTEROP_THREADS:-1}
export TF_CPP_MIN_LOG_LEVEL=${TF_CPP_MIN_LOG_LEVEL:-2}
# Isolate TensorFlow's conversion pass from the memory needed by Theta.
CUDA_VISIBLE_DEVICES='' "$python_cmd" -m theta_integration.convert "$out"
"$python_cmd" -m theta_integration.reconstruct "$out" "$@"
device=$("$python_cmd" -c 'import sys,json; print(json.load(open(sys.argv[1]))["device"])' "$out/reconstruction.json")
TF_FORCE_GPU_ALLOW_GROWTH=true "$python_cmd" -m theta_integration.evaluate "$out" --device "$device"
