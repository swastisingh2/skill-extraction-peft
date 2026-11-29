# Skill Extraction: Data Pipeline + Classifier-Only Fine-Tuning

BERT (`bert-base-cased`) vs JobBERT (`jjzha/jobbert-base-cased`) on SkillSpan with a frozen encoder
(only the token-classification head is trained), at 10/25/50/100% of the training data.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # Python 3.10–3.12 recommended
pip install -r requirements.txt
```

## Files

| Path | What |
|---|---|
| `skillx/data.py` | Load SkillSpan, merge labels, subword alignment, stratified subsets |
| `data/subsets.json` | Fixed train subset indices (seeds 42/43/44 × 10/25/50/100%) |
| `skillx/strategies.py` | Classifier-only freezing + trainable-parameter count |
| `skillx/metrics.py` | Span-level P/R/F1 via seqeval (overall + per type) |
| `train.py` | Train + evaluate one config, write `results/<run>.json` |
| `scripts/make_subsets.py` | Regenerate `data/subsets.json` and print data stats |
| `scripts/run_classifier_only.sh` | LR sweep + full grid |

## Run

```bash
python train.py --model jobbert --strategy classifier_only --fraction 0.1 --seed 42
scripts/run_classifier_only.sh sweep                               # pick LR on dev F1
LR_BERT=... LR_JOBBERT=... scripts/run_classifier_only.sh grid     # 2 models x 4 fractions x 3 seeds
```

Each run writes a JSON file with val/test span P/R/F1 (overall, Skill, Knowledge), trainable/total
params, train time, GPU, args and the per-epoch log.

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
