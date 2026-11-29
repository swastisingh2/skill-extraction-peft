#!/usr/bin/env bash
# Classifier-only experiments (frozen encoder, train the token-classification head).
#
#   scripts/run_classifier_only.sh sweep          # LR sweep: both models, 100% data, seed 42
#   LR_BERT=3e-3 LR_JOBBERT=3e-3 scripts/run_classifier_only.sh grid
#                                                 # 2 models x 4 fractions x 3 seeds
# Any extra args are passed to train.py (e.g. --ckpt_dir /fast/local/disk).
set -euo pipefail
cd "$(dirname "$0")/.."

MODE=${1:?usage: $0 sweep|grid [train.py args]}; shift
EPOCHS=${EPOCHS:-30}       # the linear head is cheap and slow to converge; early stopping ends runs
PATIENCE=${PATIENCE:-3}

run() {  # model lr fraction seed outdir
  local name="$1_classifier_only_frac$3_seed$4_lr$2"
  if [[ -f "$5/$name.json" ]]; then echo "skip $name (done)"; return; fi
  python train.py --model "$1" --strategy classifier_only --lr "$2" --fraction "$3" --seed "$4" \
    --epochs "$EPOCHS" --patience "$PATIENCE" --out_dir "$5" --run_name "$name" "${@:6}"
}

case "$MODE" in
  sweep)
    for model in bert jobbert; do
      for lr in 1e-3 3e-3 1e-2; do
        run "$model" "$lr" 1.0 42 results/classifier_only/lr_sweep "$@"
      done
    done ;;
  grid)
    : "${LR_BERT:?set LR_BERT (pick from the sweep)}" "${LR_JOBBERT:?set LR_JOBBERT}"
    for seed in 42 43 44; do
      for frac in 0.1 0.25 0.5 1.0; do
        run bert    "$LR_BERT"    "$frac" "$seed" results/classifier_only "$@"
        run jobbert "$LR_JOBBERT" "$frac" "$seed" results/classifier_only "$@"
      done
    done ;;
  *) echo "unknown mode $MODE"; exit 1 ;;
esac
