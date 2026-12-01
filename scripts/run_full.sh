#!/usr/bin/env bash
# Full fine-tuning: select one LR per model on dev F1, then run the grid.
set -euo pipefail
cd "$(dirname "$0")/.."

MODE=${1:?usage: $0 sweep|grid [train.py args]}; shift
EPOCHS=${EPOCHS:-30}
PATIENCE=${PATIENCE:-3}

run() {  # model lr fraction seed outdir
  local name="$1_full_frac$3_seed$4_lr$2"
  local result="$5/$name.json"
  if [[ -f "$result" ]] && python -c '
import json, sys
with open(sys.argv[1]) as f:
    run = json.load(f)
    scores = [run[s][m] for s in ("val", "test") for m in ("precision", "recall", "f1")]
    sys.exit(not all(isinstance(score, (int, float)) for score in scores))
' "$result" 2>/dev/null; then
    echo "skip $name (done)"
    return
  fi
  python train.py --model "$1" --strategy full --lr "$2" --fraction "$3" --seed "$4" \
    --epochs "$EPOCHS" --patience "$PATIENCE" --out_dir "$5" --run_name "$name" "${@:6}"
}

case "$MODE" in
  sweep)
    for model in bert jobbert; do
      for lr in 1e-3 3e-3 1e-2 1e-4 1e-5; do
        run "$model" "$lr" 1.0 42 results/full/lr_sweep "$@"
      done
    done ;;
  grid)
    : "${LR_BERT:?set LR_BERT (pick from the sweep)}" "${LR_JOBBERT:?set LR_JOBBERT}"
    for seed in 42 43 44; do
      for frac in 0.1 0.25 0.5 1.0; do
        run bert    "$LR_BERT"    "$frac" "$seed" results/full "$@"
        run jobbert "$LR_JOBBERT" "$frac" "$seed" results/full "$@"
      done
    done ;;
  *) echo "unknown mode $MODE"; exit 1 ;;
esac
