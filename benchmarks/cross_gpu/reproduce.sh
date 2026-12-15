#!/usr/bin/env bash
# Usage: bash reproduce.sh <input-parent> <new-run-directory> <nvidia-smi-index>
set -euo pipefail
if (( $# != 3 )) || [[ ! $3 =~ ^[0-9]+$ ]]; then
    echo "Usage: bash reproduce.sh INPUT_PARENT NEW_RUN_DIRECTORY GPU_INDEX" >&2
    exit 2
fi

base=$(realpath -- "$1")
src=$(cd "$(dirname "$0")" && pwd)
gpu=$3
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
# The experiment runners use assertions for correctness checks.
unset PYTHONOPTIMIZE
for command in python3 nvcc nvidia-smi sha256sum nice; do
    command -v "$command" >/dev/null || { echo "Missing $command" >&2; exit 2; }
done
python3 -c 'import numpy'
python3 "$src"/check_inputs.py "$base"

# Leave archived timings untouched. Fail if the destination already exists.
mkdir -- "$2"
cd -- "$2"
cp "$src"/*.cu "$src"/*.inc "$src"/run_*.py "$src"/pair*.py .

for mod in qwen nem glm ds; do
    mkdir "$mod"
    for name in x w cache dec pre; do ln -s "$base/cross_$mod/$name.bin" "$mod/$name.bin"; done
    if [[ $mod == ds ]]; then
        for name in w.fp8 w.scale; do ln -s "$base/cross_ds/$name.bin" "ds/$name.bin"; done
    fi
    (cd "$mod"; sha256sum *.bin > inputs.sha256)
done
mkdir more
for layer in 1 31 59; do
    mkdir more/l"$layer"
    ln -s "$base/cross_ds/x.bin" more/l"$layer"/x.bin
    for tail in bin fp8.bin scale.bin; do
        ln -s "$base/cross_ds/more/w$layer.$tail" "more/l$layer/w.$tail"
    done
done

for name in cross arith ds seven pairs fast paired_fast; do
    target=$name
    if [[ $name == ds ]]; then target=dsbench; fi
    nice -n 18 nvcc -O3 -std=c++17 -arch="${CUDA_ARCH:-sm_86}" -o "$target" "$name.cu" -lcublas
done

for mod in nem glm qwen; do
    nice -n 18 python3 -u run_cross.py "$gpu" "$mod"
done
nice -n 18 python3 -u run_ds.py "$gpu" ds --matrix-only
nice -n 18 python3 -u run_ds.py "$gpu" ds
for mod in nem glm qwen ds; do
    nice -n 18 python3 -u run_arith.py "$gpu" "$mod"
done
nice -n 18 python3 -u pair.py "$gpu"
nice -n 18 python3 -u run_seven.py "$gpu" ds
nice -n 18 python3 -u pair_fast.py "$gpu"
nice -n 18 python3 -u run_fast.py "$gpu" ds

mkdir merged
cp pairs*.csv prepare*.csv */*_mem.csv */*_raw.csv merged/
for mod in nem glm qwen ds; do cp "$mod"/inputs.sha256 "merged/${mod}_inputs.sha256"; done
echo "Completed CUDA runs. Raw tables and checksums are in $PWD/merged"
