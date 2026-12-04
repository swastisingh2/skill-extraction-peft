# Skill extraction on SkillSpan

BERT (`bert-base-cased`) and JobBERT (`jjzha/jobbert-base-cased`) share a token-classification
pipeline at 10/25/50/100% of the training data. The implemented strategies are classifier-only, partial fine-tuning, full fine-tuning, and LoRA.

## Setup

```bash
./setup.sh
source .venv/bin/activate
```

## Files

| Path | What |
|---|---|
| `skillx/data.py` | Load SkillSpan, merge labels, subword alignment, stratified subsets |
| `data/subsets.json` | Fixed train subset indices (seeds 42/43/44 × 10/25/50/100%) |
| `skillx/strategies.py` | Fine-tuning strategies and trainable-parameter counts |
| `skillx/metrics.py` | Span-level P/R/F1 via seqeval (overall + per type) |
| `train.py` | Train + evaluate one config, write `results/<run>.json` |
| `scripts/make_subsets.py` | Regenerate `data/subsets.json` and print data stats |
| `scripts/run_classifier_only.sh` | LR sweep + full grid |
| `scripts/run_full.sh` | Full fine-tuning LR sweep and grid |
| `scripts/run_partial.sh` | Partial fine-tuning LR sweep, automatic LR selection, k × fraction × seed grid, and summary (resumable) |
| `scripts/run_lora.py` | LoRA learning-rate selection, formal grid, and rank/module ablations |
| `scripts/slurm_lora.sh` | Run one LoRA configuration per GPU with Slurm arrays |

## Run

The two baseline strategies use the same workflow. Run the learning rate sweep on a GPU with 100% of
the training data and seed 42. For each model, choose the rate with the highest `val.f1`
in `results/<strategy>/lr_sweep/` and pass it to the grid. The commands below use the
rates selected for the reported results.

```bash
# Classifier-only
scripts/run_classifier_only.sh sweep
LR_BERT=1e-2 LR_JOBBERT=3e-3 scripts/run_classifier_only.sh grid

# Full fine-tuning
scripts/run_full.sh sweep
LR_BERT=1e-05 LR_JOBBERT=1e-04 scripts/run_full.sh grid
```

Each grid runs 2 models × 4 training fractions × 3 seeds and saves results in
`results/<strategy>/`. Both scripts default to 30 epochs with early stopping after
3 epochs without an improvement in validation F1. To run a single configuration,
use `python train.py --model jobbert --strategy full --fraction 0.1 --seed 42`
with `--strategy full` or `--strategy classifier_only`.

Each run writes a JSON file with val/test span P/R/F1 (overall, Skill, Knowledge), trainable/total
params, train time, GPU, args and the per-epoch log.
Generate the two baseline tables with `python scripts/summarize_results.py --strategy both`.

### Running LoRA

The LoRA launcher runs the learning-rate sweep, the main grid and the rank/target ablations.
It reuses completed runs by default. To train all 34 configurations in a fresh output directory:

```bash
python scripts/run_lora.py all --results-dir scratch_results/lora
```

The stages can also run separately as `sweep`, `grid` and `ablation`. On Slurm use
`scripts/slurm_lora.sh` with array ranges 0–5, 0–23 and 0–1 respectively.
Each trained run saves its validation-selected adapter and tokenizer in
`checkpoints/<run_name>/best_adapter/`. Set `SKILLSPAN_DATA_DIR` to use a local copy of the
official release containing `train.json`, `dev.json` and `test.json`.

The [run environment](results/lora/provenance/environment.json) records package versions,
dataset and model revisions, and input checksums. To use the Purdue V100 build in a fresh
checkout, run `UV_CONSTRAINT=results/lora/provenance/constraints.txt UV_TORCH_BACKEND=cu126 ./setup.sh`.

### Running partial fine-tuning

Partial fine-tuning freezes the embeddings and the lower encoder layers and trains the top
k layers and the classification head (`--strategy partial --unfreeze_layers K`). One command
runs every stage in order:

```bash
scripts/run_partial.sh all
```

1. Learning-rate sweep with k=4, 100% data and seed 42 over 1e-5, 3e-5, 1e-4 and 3e-4, written
   to `results/partial/lr_sweep/`.
2. For each model, selection of the rate with the highest `val.f1`.
3. Grid of k ∈ {2, 4, 8} × 4 training fractions × 3 seeds × 2 models (72 runs) in `results/partial/`.
   Seed-42 runs also save word-level test predictions to `results/partial/predictions/`, which is
   not committed.
4. `python scripts/summarize_results.py --strategy partial`.

Completed runs are skipped, so the same command can be resubmitted as chained Slurm jobs and
continues where the previous job stopped. The stages also run separately as `sweep`, `select`
(print the selected rates) and `grid` (`LR_BERT` and `LR_JOBBERT` override the sweep's choice).
Set `KS`, `SWEEP_K`, `CKPT_DIR` or `PYTHON` to change the defaults.

## Classifier-only results

Test-set span F1 ×100, mean ± std over seeds 42/43/44. Encoder frozen; only the linear head
(3,845 params, 0.004% of the model) is trained. LR chosen per model on dev F1 at 100% data:
BERT 1e-2, JobBERT 3e-3 (`results/classifier_only/lr_sweep/`).

| Train data | BERT | JobBERT | JobBERT − BERT |
|---|---|---|---|
| 10% (481 sents) | 20.6 ± 1.4 | 25.7 ± 1.4 | +5.1 |
| 25% (1,201) | 24.4 ± 1.3 | 29.5 ± 0.4 | +5.1 |
| 50% (2,400) | 25.2 ± 0.8 | 31.5 ± 0.6 | +6.3 |
| 100% (4,800) | 26.9 ± 0.5 | 32.6 ± 0.4 | +5.7 |

- JobBERT beats BERT at every data size by 5–6 F1, well above seed noise. The gain stays about the
  same as training data grows.
- JobBERT with 10% of the data roughly matches BERT with 50% (25.7 vs 25.2).
- Knowledge spans are much easier than skill spans. At 100%, knowledge F1 is 38.8 / 47.9 and skill F1
  is 16.0 / 19.2 (BERT / JobBERT). Most of the domain gain is on knowledge.
- Every run stopped early (epochs 6–20, cap 30). A full run takes 1.5–2.5 minutes on one GPU.
- Caveats: LR was tuned on one seed at 100% data. BERT's best LR is above the proposal's 1e-3 and
  only narrowly beat 3e-3 on dev (26.2 vs 25.9).

[Full results table](results/classifier_only/summary.md) · [Per-run results](results/classifier_only/)

Regenerate the table with `python scripts/summarize_results.py --strategy classifier_only`.

## Full fine-tuning results

Test-set span F1 ×100, mean ± sample standard deviation over seeds 42, 43, and 44.
Both models update all 107,723,525 parameters. The learning rates selected on dev F1
were `1e-5` for BERT and `1e-4` for JobBERT. [Sweep results](results/full/lr_sweep/)

| Train data | BERT | JobBERT | JobBERT − BERT |
|---|---|---|---|
| 10% (481 sents) | 36.4 ± 0.7 | 44.7 ± 1.0 | +8.3 |
| 25% (1,201) | 43.5 ± 0.7 | 50.6 ± 1.4 | +7.1 |
| 50% (2,400) | 50.6 ± 0.3 | 55.1 ± 1.9 | +4.5 |
| 100% (4,800) | 53.8 ± 0.4 | 58.0 ± 0.5 | +4.2 |

- JobBERT's lead narrowed from 8.3 F1 points at 10% of the training data to 4.2 at 100%.
- With half the training data, JobBERT scored 55.1, above BERT's 53.8 with the full set.

[Full results table](results/full/summary.md) · [Per-run results](results/full/)

Regenerate the table with `python scripts/summarize_results.py --strategy full`.

## Partial fine-tuning results

Test-set span F1 ×100, mean ± sample standard deviation over seeds 42, 43, and 44.
The embeddings and lower layers are frozen; the top k of 12 encoder layers and the linear head are
trained. The k=4, full-data, seed-42 validation sweep selected a learning rate of `1e-4` for both
BERT (dev F1 51.7) and JobBERT (55.3). [Sweep results](results/partial/lr_sweep/)

| k | Trainable params | Train data | BERT | JobBERT | JobBERT − BERT |
|---|---|---|---|---|---|
| 2 | 14,179,589 (13.2%) | 10% (481 sents) | 32.2 ± 1.7 | 38.8 ± 2.9 | +6.7 |
| | | 25% (1,201) | 39.7 ± 1.4 | 44.2 ± 1.9 | +4.5 |
| | | 50% (2,400) | 44.1 ± 0.7 | 48.9 ± 1.4 | +4.8 |
| | | 100% (4,800) | 48.1 ± 0.8 | 52.8 ± 0.7 | +4.7 |
| 4 | 28,355,333 (26.3%) | 10% (481 sents) | 37.8 ± 0.4 | 42.5 ± 1.1 | +4.7 |
| | | 25% (1,201) | 44.9 ± 2.0 | 50.3 ± 0.6 | +5.3 |
| | | 50% (2,400) | 50.2 ± 1.2 | 53.0 ± 1.7 | +2.8 |
| | | 100% (4,800) | 52.8 ± 0.4 | 56.3 ± 1.2 | +3.4 |
| 8 | 56,706,821 (52.6%) | 10% (481 sents) | 41.8 ± 0.6 | 45.6 ± 3.1 | +3.8 |
| | | 25% (1,201) | 46.7 ± 1.8 | 51.5 ± 1.5 | +4.7 |
| | | 50% (2,400) | 51.5 ± 1.5 | 56.2 ± 2.1 | +4.7 |
| | | 100% (4,800) | 55.5 ± 1.5 | 58.2 ± 1.5 | +2.7 |

- F1 rose with k for both models at every training fraction.
- JobBERT had higher mean F1 at all 12 settings, by 2.7 to 6.7 points. The largest gap was with
  two trainable layers and 481 training sentences.
- With 8 trainable layers and all training data, JobBERT scored 58.2, compared with 58.0 for full
  fine-tuning. BERT with k=8 scored 55.5, compared with 53.8 for full fine-tuning; the two strategies used different learning rates
  (`1e-4` and `1e-5`), so this comparison is not controlled for learning rate.
- Runs used a Tesla V100-PCIE-16GB. Each took 1–9 minutes and stopped early after 8–28 epochs (cap 30).

[Full results table](results/partial/summary.md) · [Per-run results](results/partial/)

Regenerate the table with `python scripts/summarize_results.py --strategy partial`.

## LoRA results

Test-set span F1 ×100, mean ± sample standard deviation over seeds 42, 43 and 44.
Both models train rank-8 adapters on the query and value projections in all 12 layers
and update the token classifier (298,757 trainable parameters, 0.277% of the model).
Adapter alpha is 16 and dropout is 0.1. The full-data, seed-42 validation sweep
selected learning rates of 3e-4 for BERT and 1e-3 for JobBERT. [Sweep results](results/lora/lr_sweep/)

| Train data | BERT | JobBERT | JobBERT − BERT |
|---|---|---|---|
| 10% (481 sents) | 31.7 ± 2.2 | 43.0 ± 1.8 | +11.3 |
| 25% (1,201) | 42.6 ± 1.3 | 51.1 ± 1.1 | +8.5 |
| 50% (2,400) | 46.5 ± 0.5 | 50.5 ± 1.3 | +4.0 |
| 100% (4,800) | 51.6 ± 0.9 | 57.6 ± 0.9 | +6.0 |

- JobBERT had higher mean F1 at all four training fractions. Its largest gain was
  11.3 points with 481 training sentences.
- With all training data, JobBERT LoRA scored 57.6, compared with 58.0 for full
  fine-tuning and 32.6 for classifier-only training. At 50%, full fine-tuning led LoRA by 4.5 points.
- On the 10% subset with seed 42, rank-4 query/value and rank-8 value-only adapters
  scored 42.9 and 43.7 development F1 for JobBERT, and 1.9 and 2.0 for BERT.
  The main adapters scored 42.9 and 33.0 respectively on the same validation split.

[Full results and ablation table](results/lora/summary.md) · [Per-run results](results/lora/)

Regenerate the table with `python scripts/summarize_results.py --strategy lora`.

## Data decisions

- **Dataset size.** The public HF release has 4,800 / 3,174 / 3,569 train/dev/test sentences
  (~11.5k). The proposal's 14.5k includes the license-restricted "big" source, which isn't released.
- **Labels.** Skills and knowledge are annotated as two separate layers. We merge them into one
  5-label BIO scheme: `O, B/I-Skill, B/I-Knowledge`. Where spans overlap, the skill span is kept and the
  whole knowledge span is dropped. That drops 164/2,969 train, 50/1,093 dev and 17/1,174 test
  knowledge spans.
- **Subword alignment.** Only the first subword of each word is labelled; the rest get -100.
  `max_length=256` truncates 31 train sentences and no dev/test sentences. The code asserts that every
  dev/test word is evaluated.
- **Control characters.** Lone control-character words (`\x95`, `\x1a`, `‍`) are deleted by the
  tokenizer, so they are mapped to `[UNK]` and keep their label.
- **Subsets.** Stratified by source (house/tech) × has-skill × has-knowledge, and nested
  (10% ⊂ 25% ⊂ 50% ⊂ 100%). Max stratum-share deviation is 0.15%.
