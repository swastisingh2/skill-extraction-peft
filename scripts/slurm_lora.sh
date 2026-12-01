#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#
# Submit from the repository root. Set the partition, walltime, array range,
# job dependencies and log destination in the sbatch invocation.
# sweep 0..5, grid 0..23, ablation 0..1. Each model's grid needs its three
# sweeps; each ablation needs its model's 10% training / seed 42 grid result.
set -euo pipefail

stage=${1:?usage: slurm_lora.sh sweep|grid|ablation [--print-task]}
index=${SLURM_ARRAY_TASK_ID:?missing SLURM_ARRAY_TASK_ID}
if [[ ! "$index" =~ ^[0-9]{1,2}$ ]]; then
    echo "Invalid array index: $index" >&2
    exit 2
fi
index=$((10#$index))
models=(bert jobbert)
rates=(1e-4 3e-4 1e-3)
seeds=(42 43 44)
fractions=(0.1 0.25 0.5 1.0)
case "$stage" in
    sweep)
        ((index < 6)) || { echo 'Sweep array range is 0..5' >&2; exit 2; }
        args=(sweep --model "${models[index/3]}" --sweep-lr "${rates[index%3]}") ;;
    grid)
        ((index < 24)) || { echo 'Grid array range is 0..23' >&2; exit 2; }
        args=(grid --model "${models[index/12]}" --seed "${seeds[index/4%3]}"
              --fraction "${fractions[index%4]}") ;;
    ablation)
        ((index < 2)) || { echo 'Ablation array range is 0..1' >&2; exit 2; }
        args=(ablation --model "${models[index]}") ;;
    *) echo "Unknown stage: $stage" >&2; exit 2 ;;
esac
if [[ ${2:-} == --print-task && $# == 2 ]]; then
    printf '%q ' "${args[@]}"
    printf '\n'
    exit 0
elif (($# != 1)); then
    echo 'Expected a stage and optional --print-task' >&2
    exit 2
fi

# sbatch copies this script to a spool path. Its current working directory
# (default: submission directory) points to the actual project checkout.
if [[ ! -f scripts/run_lora.py ]]; then
    echo 'Submit from the repository root or supply --chdir to sbatch' >&2
    exit 1
fi
python=${PYTHON:-$PWD/.venv/bin/python}
export PYTHONUNBUFFERED=1
export ACCELERATE_USE_CPU=false
"$python" -c 'import sys, torch; sys.exit("This Slurm worker requires CUDA") if not torch.cuda.is_available() else print("CUDA:", torch.cuda.get_device_name(0))'
if [[ -n ${LORA_RESULTS_DIR:-} ]]; then args+=(--results-dir "$LORA_RESULTS_DIR"); fi
if [[ -n ${LORA_CKPT_DIR:-} ]]; then args+=(--ckpt-dir "$LORA_CKPT_DIR"); fi
exec "$python" scripts/run_lora.py "${args[@]}"
