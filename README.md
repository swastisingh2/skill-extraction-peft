# Skill extraction on SkillSpan

BERT (`bert-base-cased`) and JobBERT (`jjzha/jobbert-base-cased`) share a token-classification
pipeline at 10/25/50/100% of the training data. The implemented strategies are classifier-only, full fine-tuning, and LoRA.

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
| `scripts/run_lora.py` | LoRA learning-rate selection, formal grid, and rank/module ablations |
| `scripts/slurm_lora.sh` | Run one LoRA configuration per GPU with Slurm arrays |

## Run

Both strategies use the same workflow. Run the learning rate sweep on a GPU with 100% of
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

### LoRA

LoRA uses the same five-label task, validation set, fixed training subsets and span scorer as the two baselines. It trains low-rank updates to the attention query and value projections in all 12 encoder layers together with the five-class token head. The main configuration uses rank 8, alpha 16 and dropout 0.1. This updates 298,757 parameters. For each backbone, choose among learning rates 0.0001, 0.0003 and 0.001 using the highest overall validation F1 on the full training set with seed 42. Ties select the smaller rate. The 24 formal runs use the selected rate for that backbone and select the checkpoint by validation F1 before scoring the test split.

The ablations change rank to 4 with alpha 8, or restrict rank 8 to the value projection. Each has 151,301 trainable parameters. Compare them with the main configuration on validation at 10% training data and seed 42. Run the full protocol from the checkout with the following commands.

```bash
python scripts/run_lora.py all
python scripts/summarize_results.py --strategy lora
```

The stages `sweep`, `grid` and `ablation` can also run separately. On Slurm their respective array indices are 0–5, 0–23 and 0–1. Submit from the checkout on a GPU partition with one GPU per task. A grid task needs the three sweep JSONs for its backbone. An ablation task needs that backbone's seed-42, 10% grid JSON. The launcher checks existing JSONs before reusing them. A `--dev_only` run writes validation metrics with a null test field. With a local copy of the official release, set `SKILLSPAN_DATA_DIR` to the directory containing `train.json`, `dev.json`, and `test.json`. Otherwise the original Hugging Face loader is used.

Each LoRA run retains the validation-selected adapter and tokenizer in `checkpoints/<run_name>/best_adapter/`. The JSON records overall and per-type scores, settings and wall time for the call to `Trainer.train()`, including per-epoch evaluation and checkpointing.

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
