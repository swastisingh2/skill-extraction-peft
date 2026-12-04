#!/usr/bin/env bash
# Partial fine-tuning: freeze embeddings + lower layers, train the top k layers + head.
#
#   scripts/run_partial.sh all     # sweep -> pick LR per model -> 72-run grid -> summary
#   scripts/run_partial.sh sweep   # LR sweep only: both models, k=$SWEEP_K, 100% data, seed 42
#   scripts/run_partial.sh grid    # grid only; LR_BERT / LR_JOBBERT override the sweep's pick
#   scripts/run_partial.sh select  # print the LRs the sweep selects
#
# Every mode is idempotent: a run is skipped when its result JSON is complete (and, for
# seed 42 grid runs, its predictions file exists). train.py writes both atomically at the
# end of a run, so a job killed by its walltime leaves nothing behind except checkpoints,
# which are cleared before the run restarts. Chain jobs and rerun the same command.
#
# Environment: PYTHON (default .venv/bin/python if present, else python), CKPT_DIR
# (default checkpoints; use this instead of --ckpt_dir), EPOCHS, PATIENCE, SWEEP_K, KS.
# Extra args are passed to train.py.
set -euo pipefail
cd "$(dirname "$0")/.."

MODE=${1:?usage: $0 all|sweep|grid|select [train.py args]}; shift
if [[ -z ${PYTHON:-} ]]; then
  if [[ -x .venv/bin/python ]]; then PYTHON=.venv/bin/python; else PYTHON=python; fi
fi
EPOCHS=${EPOCHS:-30}
PATIENCE=${PATIENCE:-3}
SWEEP_K=${SWEEP_K:-4}
KS=${KS:-"2 4 8"}
CKPT_DIR=${CKPT_DIR:-checkpoints}
SWEEP_LRS=(1e-5 3e-5 1e-4 3e-4)
SWEEP_DIR=results/partial/lr_sweep
GRID_DIR=results/partial
export PYTHONUNBUFFERED=1

log() { echo "[run_partial $(date '+%F %T')] $*"; }

complete() {  # result.json -> exit 0 if val and test scores are all numbers
  [[ -f "$1" ]] && "$PYTHON" -c '
import json, sys
with open(sys.argv[1]) as f:
    run = json.load(f)
scores = [run[s][m] for s in ("val", "test") for m in ("precision", "recall", "f1")]
sys.exit(not all(isinstance(score, (int, float)) for score in scores))
' "$1" 2>/dev/null
}

run() {  # model lr fraction seed k outdir predict(0|1) [train.py args]
  local name="$1_partial_frac$3_seed$4_lr$2_k$5"
  local result="$6/$name.json"
  local extra=()
  if [[ "$7" == 1 ]]; then extra+=(--save_predictions); fi
  if complete "$result" && { [[ "$7" == 0 ]] || [[ -f "$6/predictions/$name.test.jsonl" ]]; }; then
    echo "skip $name (done)"
    return
  fi
  # Checkpoints left by a run that hit the walltime would mix into this run's rotation.
  rm -rf "${CKPT_DIR:?}/$name"
  log "start $name"
  "$PYTHON" train.py --model "$1" --strategy partial --unfreeze_layers "$5" --lr "$2" \
    --fraction "$3" --seed "$4" --epochs "$EPOCHS" --patience "$PATIENCE" \
    --out_dir "$6" --ckpt_dir "$CKPT_DIR" --run_name "$name" ${extra[@]+"${extra[@]}"} "${@:8}"
  log "done  $name"
}

sweep() {
  for model in bert jobbert; do
    for lr in "${SWEEP_LRS[@]}"; do
      run "$model" "$lr" 1.0 42 "$SWEEP_K" "$SWEEP_DIR" 0 "$@"
    done
  done
}

select_lr() {  # model -> prints the sweep LR (as spelled in SWEEP_LRS) with the best val F1
  "$PYTHON" - "$SWEEP_DIR" "$1" "$SWEEP_K" "${SWEEP_LRS[@]}" <<'EOF'
import json, sys
from pathlib import Path

directory, model, k, *candidates = sys.argv[1:]
best = {}  # float lr -> val F1
for path in sorted(Path(directory).glob("*.json")):
    r = json.loads(path.read_text(encoding="utf-8"))
    if (r.get("model"), r.get("strategy"), r.get("unfreeze_layers"), r.get("fraction"), r.get("seed")) \
            == (model, "partial", int(k), 1.0, 42):
        best[r["lr"]] = r["val"]["f1"]
missing = [c for c in candidates if float(c) not in best]
if missing:
    sys.exit(f"{model}: sweep incomplete, missing lr {missing} in {directory}")
# Highest dev F1; ties go to the smaller LR. Print the candidate's own spelling so grid
# run names stay identical across resumed jobs.
winner = max(candidates, key=lambda c: (best[float(c)], -float(c)))
print(winner)
for c in candidates:
    print(f"  {model} lr={c}: val F1={best[float(c)]:.4f}{'  <- selected' if c == winner else ''}",
          file=sys.stderr)
EOF
}

grid() {  # bert_lr jobbert_lr [train.py args]
  local lr_bert=$1 lr_jobbert=$2; shift 2
  for seed in 42 43 44; do
    local predict=0
    if [[ "$seed" == 42 ]]; then predict=1; fi
    for k in $KS; do
      for frac in 0.1 0.25 0.5 1.0; do
        run bert    "$lr_bert"    "$frac" "$seed" "$k" "$GRID_DIR" "$predict" "$@"
        run jobbert "$lr_jobbert" "$frac" "$seed" "$k" "$GRID_DIR" "$predict" "$@"
      done
    done
  done
}

selected_lrs() {  # sets LR_BERT / LR_JOBBERT from the env or the sweep
  if [[ -z ${LR_BERT:-} ]]; then LR_BERT=$(select_lr bert); fi
  if [[ -z ${LR_JOBBERT:-} ]]; then LR_JOBBERT=$(select_lr jobbert); fi
  echo "Selected LR: bert=$LR_BERT jobbert=$LR_JOBBERT"
}

case "$MODE" in
  sweep)
    sweep "$@" ;;
  select)
    selected_lrs ;;
  grid)
    selected_lrs
    grid "$LR_BERT" "$LR_JOBBERT" "$@" ;;
  all)
    log "step 1/4: LR sweep (k=$SWEEP_K, 100% data, seed 42)"
    sweep "$@"
    log "step 2/4: select LR per model on val F1"
    unset LR_BERT LR_JOBBERT  # 'all' always uses the sweep's choice
    selected_lrs
    log "step 3/4: grid (k in $KS x 4 fractions x 3 seeds x 2 models)"
    grid "$LR_BERT" "$LR_JOBBERT" "$@"
    log "step 4/4: summarize"
    "$PYTHON" scripts/summarize_results.py --strategy partial
    log "all done" ;;
  *) echo "unknown mode $MODE (use all|sweep|grid|select)" >&2; exit 1 ;;
esac
