#!/usr/bin/env bash
# Partial fine-tuning: freeze embeddings + lower layers, train the top k layers + head.
#
#   scripts/run_partial.sh sweep          # LR sweep: both models, k=$SWEEP_K, 100% data, seed 42
#   LR_BERT=... LR_JOBBERT=... scripts/run_partial.sh grid
#                                         # 2 models x $KS x 4 fractions x 3 seeds
# Seed-42 grid runs also save word-level test predictions to results/partial/predictions/.
# Any extra args are passed to train.py (e.g. --ckpt_dir /fast/local/disk).
set -euo pipefail
cd "$(dirname "$0")/.."

MODE=${1:?usage: $0 sweep|grid [train.py args]}; shift
EPOCHS=${EPOCHS:-30}
PATIENCE=${PATIENCE:-3}
SWEEP_K=${SWEEP_K:-4}
KS=${KS:-"2 4 8"}

run() {  # model lr fraction seed k outdir predict(0|1)
  local name="$1_partial_frac$3_seed$4_lr$2_k$5"
  local result="$6/$name.json"
  local extra=()
  if [[ "$7" == 1 ]]; then extra+=(--save_predictions); fi
  if [[ -f "$result" ]] && python -c '
import json, sys
with open(sys.argv[1]) as f:
    run = json.load(f)
    scores = [run[s][m] for s in ("val", "test") for m in ("precision", "recall", "f1")]
    sys.exit(not all(isinstance(score, (int, float)) for score in scores))
' "$result" 2>/dev/null && { [[ "$7" == 0 ]] || [[ -f "$6/predictions/$name.test.jsonl" ]]; }; then
    echo "skip $name (done)"
    return
  fi
  python train.py --model "$1" --strategy partial --unfreeze_layers "$5" --lr "$2" \
    --fraction "$3" --seed "$4" --epochs "$EPOCHS" --patience "$PATIENCE" \
    --out_dir "$6" --run_name "$name" "${extra[@]}" "${@:8}"
}

case "$MODE" in
  sweep)
    for model in bert jobbert; do
      for lr in 1e-5 3e-5 1e-4 3e-4; do
        run "$model" "$lr" 1.0 42 "$SWEEP_K" results/partial/lr_sweep 0 "$@"
      done
    done ;;
  grid)
    : "${LR_BERT:?set LR_BERT (pick from the sweep)}" "${LR_JOBBERT:?set LR_JOBBERT}"
    for seed in 42 43 44; do
      predict=$([[ "$seed" == 42 ]] && echo 1 || echo 0)
      for k in $KS; do
        for frac in 0.1 0.25 0.5 1.0; do
          run bert    "$LR_BERT"    "$frac" "$seed" "$k" results/partial "$predict" "$@"
          run jobbert "$LR_JOBBERT" "$frac" "$seed" "$k" results/partial "$predict" "$@"
        done
      done
    done ;;
  *) echo "unknown mode $MODE"; exit 1 ;;
esac
