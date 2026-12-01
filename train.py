"""Train + evaluate one (model, strategy, fraction, seed) configuration.

    python train.py --model jobbert --strategy classifier_only --fraction 0.1 --seed 42

Writes results/<run_name>.json with test/val span metrics, trainable params,
train time and the per-epoch log. Checkpoints are deleted unless --keep_checkpoints.
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import torch
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    set_seed,
)

from skillx.data import (
    ID2LABEL, LABEL2ID, LABELS, MODELS, load_skillspan, load_subset_indices, tokenize_splits,
)
from skillx.metrics import build_compute_metrics
from skillx.strategies import DEFAULT_LR, STRATEGIES, apply_strategy, count_params


class SkillSpanTrainer(Trainer):
    def _load_best_model(self):
        best, info = AutoModelForTokenClassification.from_pretrained(
            self.state.best_model_checkpoint, local_files_only=True, output_loading_info=True,
        )
        if any(info.values()):
            raise RuntimeError(f"Incomplete token-classification checkpoint: {info}")
        self.model.load_state_dict(best.state_dict(), strict=True)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS), required=True)
    ap.add_argument("--strategy", choices=list(STRATEGIES), required=True)
    ap.add_argument("--fraction", type=float, default=1.0, choices=[0.1, 0.25, 0.5, 1.0])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lr", type=float, default=None, help="default depends on strategy")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--warmup_ratio", type=float, default=0.1)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--patience", type=int, default=3, help="early stopping on val F1 (epochs)")
    ap.add_argument("--max_steps", type=int, default=-1, help="debug: stop after N steps")
    ap.add_argument("--run_name", default=None)
    ap.add_argument("--out_dir", default="results")
    ap.add_argument("--ckpt_dir", default="checkpoints", help="where per-epoch checkpoints go (use fast local disk)")
    ap.add_argument("--keep_checkpoints", action="store_true")
    ap.add_argument("--cpu", action="store_true", help="force CPU (torch MPS breaks on macOS < 14.4)")
    return ap.parse_args()


def main():
    args = parse_args()
    lr = args.lr if args.lr is not None else DEFAULT_LR[args.strategy]
    run_name = args.run_name or f"{args.model}_{args.strategy}_frac{args.fraction}_seed{args.seed}_lr{lr:g}"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(args.ckpt_dir) / run_name
    set_seed(args.seed)

    # ---- data ----
    ckpt = MODELS[args.model]
    tokenizer = AutoTokenizer.from_pretrained(ckpt)
    raw = load_skillspan()
    # The seed picks both the training subset (from data/subsets.json) and the
    # head's random init, so seeds 42/43/44 give 3 independent repeats per config.
    raw["train"] = raw["train"].select(load_subset_indices(args.fraction, args.seed))
    data = tokenize_splits(raw, tokenizer)

    # ---- model ----
    # Adds a fresh linear head (768 -> 5 labels) on top of the pretrained encoder;
    # the "MISSING classifier.*" load warning is expected.
    model = AutoModelForTokenClassification.from_pretrained(
        ckpt, num_labels=len(LABELS), id2label=ID2LABEL, label2id=LABEL2ID,
    )
    model = apply_strategy(model, args.strategy)
    params = count_params(model)
    print(f"[{run_name}] train sents={len(data['train'])}  trainable={params['trainable_params']:,} "
          f"({params['trainable_pct']:.3f}%)", file=sys.stderr)

    # ---- training ----
    # AdamW + linear decay with 10% warmup; evaluate on dev every epoch, keep the
    # epoch with the best dev span-F1, stop after `patience` epochs without gain.
    targs = TrainingArguments(
        output_dir=str(ckpt_dir),
        learning_rate=lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=64,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        warmup_steps=args.warmup_ratio,  # float < 1 = ratio of total steps
        weight_decay=args.weight_decay,
        lr_scheduler_type="linear",
        optim="adamw_torch",
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        logging_steps=25,
        seed=args.seed,
        report_to="none",
        use_cpu=args.cpu,
        dataloader_pin_memory=torch.cuda.is_available(),
    )
    trainer = SkillSpanTrainer(
        model=model,
        args=targs,
        train_dataset=data["train"],
        eval_dataset=data["validation"],
        processing_class=tokenizer,
        data_collator=DataCollatorForTokenClassification(tokenizer),
        compute_metrics=build_compute_metrics(ID2LABEL),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=args.patience)],
    )
    t0 = time.time()
    train_out = trainer.train()
    train_time = time.time() - t0

    # ---- evaluation (best checkpoint by val F1) ----
    # Skipped LayerNorm weights were harmless with a frozen encoder. Full FT updates
    # them, so SkillSpanTrainer restores BERT's legacy gamma/beta keys as well.
    # The "early stopping ... did not find eval_f1" warnings come from these two calls
    # (val_/test_ prefixes) after training and are harmless.
    val = trainer.evaluate(data["validation"], metric_key_prefix="val")
    test = trainer.evaluate(data["test"], metric_key_prefix="test")

    result = {
        "run_name": run_name,
        "model": args.model,
        "checkpoint": ckpt,
        "strategy": args.strategy,
        "fraction": args.fraction,
        "seed": args.seed,
        "lr": lr,
        "train_sentences": len(data["train"]),
        "epochs_run": train_out.metrics.get("epoch"),
        "best_step": trainer.state.best_global_step,
        "train_time_sec": train_time,
        "device": torch.cuda.get_device_name(0) if trainer.args.device.type == "cuda" else str(trainer.args.device),
        **params,
        "val": {k.removeprefix("val_"): v for k, v in val.items()},
        "test": {k.removeprefix("test_"): v for k, v in test.items()},
        # no filesystem paths in results (they get committed and shared)
        "args": {k: v for k, v in vars(args).items() if k not in ("ckpt_dir", "out_dir")},
        "log_history": trainer.state.log_history,
    }
    with open(out_dir / f"{run_name}.json", "w") as fh:
        json.dump(result, fh, indent=2)
    print(f"[{run_name}] test F1={test['test_f1']:.4f}  P={test['test_precision']:.4f}  "
          f"R={test['test_recall']:.4f}  time={train_time:.0f}s", file=sys.stderr)

    if not args.keep_checkpoints:
        shutil.rmtree(ckpt_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
