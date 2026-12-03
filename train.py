"""Train + evaluate one (model, strategy, fraction, seed) configuration.

    python train.py --model jobbert --strategy classifier_only --fraction 0.1 --seed 42

Writes results/<run_name>.json with test/val span metrics, trainable params,
train time and the per-epoch log. With --save_predictions, word-level test-set
predictions also go to results/predictions/<run_name>.test.jsonl. Epoch checkpoints are deleted unless
--keep_checkpoints. LoRA also retains the selected adapter and tokenizer.
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from peft import PeftModel, get_peft_model_state_dict, set_peft_model_state_dict
from safetensors.torch import load_file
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
from skillx.metrics import build_compute_metrics, to_tag_sequences
from skillx.strategies import DEFAULT_LR, STRATEGIES, apply_strategy, count_params


class SkillSpanTrainer(Trainer):
    def _load_best_model(self):
        if isinstance(self.model, PeftModel):
            # An adapter contains LoRA matrices and the trained classifier only.
            # Check against the full *adapter* schema before loading into the
            # existing backbone; a missing head would silently change predictions.
            adapter = load_file(str(Path(self.state.best_model_checkpoint) / "adapter_model.safetensors"))
            expected = get_peft_model_state_dict(self.model, save_embedding_layers=False)
            missing = sorted(expected.keys() - adapter.keys())
            extra = sorted(adapter.keys() - expected.keys())
            shape_errors = [key for key in expected.keys() & adapter.keys()
                            if expected[key].shape != adapter[key].shape]
            if missing or extra or shape_errors:
                raise RuntimeError(f"Incomplete LoRA checkpoint: missing={missing}, "
                                   f"unexpected={extra}, shape_mismatches={shape_errors}")
            set_peft_model_state_dict(self.model, adapter)
            return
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
    ap.add_argument("--dev_only", action="store_true", help="Do not tokenize or evaluate the test split")
    ap.add_argument("--lora_rank", type=int, default=8)
    ap.add_argument("--lora_alpha", type=int, help="LoRA scaling numerator (default: twice the rank)")
    ap.add_argument("--lora_dropout", type=float, default=0.1)
    ap.add_argument("--lora_target_modules", nargs="+", default=["query", "value"],
                    help="BERT linear module suffixes, e.g. query value")
    ap.add_argument("--unfreeze_layers", type=int, default=None,
                    help="partial: number of top encoder layers to train (0 = classifier only)")
    ap.add_argument("--save_predictions", action="store_true",
                    help="write word-level test predictions to <out_dir>/predictions/<run>.test.jsonl")
    ap.add_argument("--cpu", action="store_true", help="force CPU (torch MPS breaks on macOS < 14.4)")
    args = ap.parse_args()
    if args.strategy == "lora":
        if args.lora_alpha is None:
            args.lora_alpha = 2 * args.lora_rank
        if min(args.lora_rank, args.lora_alpha) <= 0 or not 0 <= args.lora_dropout < 1:
            ap.error("LoRA rank and alpha must be positive; dropout must be in [0, 1)")
    if args.strategy == "partial":
        if args.unfreeze_layers is None or args.unfreeze_layers < 0:
            ap.error("--strategy partial needs --unfreeze_layers K with K >= 0")
    elif args.unfreeze_layers is not None:
        ap.error("--unfreeze_layers only applies to --strategy partial")
    if args.save_predictions and args.dev_only:
        ap.error("--save_predictions writes test predictions; it cannot be used with --dev_only")
    return args


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def main():
    args = parse_args()
    lr = args.lr if args.lr is not None else DEFAULT_LR[args.strategy]
    default_name = f"{args.model}_{args.strategy}_frac{args.fraction}_seed{args.seed}_lr{lr:g}"
    if args.strategy == "lora":
        default_name += (f"_r{args.lora_rank}_a{args.lora_alpha}_d{args.lora_dropout:g}_"
                         + "-".join(args.lora_target_modules))
    if args.strategy == "partial":
        default_name += f"_k{args.unfreeze_layers}"
    if args.dev_only:
        default_name += "_dev"
    run_name = args.run_name or default_name
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(args.ckpt_dir) / run_name
    epoch_dir = ckpt_dir / "epochs" if args.strategy == "lora" else ckpt_dir
    set_seed(args.seed)

    # ---- data ----
    ckpt = MODELS[args.model]
    tokenizer = AutoTokenizer.from_pretrained(ckpt)
    raw = load_skillspan()
    if args.dev_only:
        raw.pop("test", None)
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
    lora_options = {key: value for key, value in vars(args).items() if key.startswith("lora_")}
    if args.strategy == "lora":
        strategy_options = lora_options
    elif args.strategy == "partial":
        strategy_options = {"unfreeze_layers": args.unfreeze_layers}
    else:
        strategy_options = {}
    model = apply_strategy(model, args.strategy, **strategy_options)
    params = count_params(model)
    print(f"[{run_name}] train sents={len(data['train'])}  trainable={params['trainable_params']:,} "
          f"({params['trainable_pct']:.3f}%)", file=sys.stderr)

    # ---- training ----
    # AdamW + linear decay with 10% warmup; evaluate on dev every epoch, keep the
    # epoch with the best dev span-F1, stop after `patience` epochs without gain.
    targs = TrainingArguments(
        output_dir=str(epoch_dir),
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
        dataloader_pin_memory=torch.cuda.is_available() and not args.cpu,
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
    synchronize(trainer.args.device)
    t0 = time.perf_counter()
    train_out = trainer.train()
    synchronize(trainer.args.device)
    train_time = time.perf_counter() - t0
    if args.strategy == "lora":
        trainer.save_model(str(ckpt_dir / "best_adapter"))

    # ---- evaluation (best checkpoint by val F1) ----
    # Skipped LayerNorm weights were harmless with a frozen encoder. Full FT updates
    # them, so SkillSpanTrainer restores BERT's legacy gamma/beta keys as well.
    # The "early stopping ... did not find eval_f1" warnings come from these two calls
    # (val_/test_ prefixes) after training and are harmless.
    val = trainer.evaluate(data["validation"], metric_key_prefix="val")
    test, predictions = None, None
    if args.save_predictions:
        # predict() returns the same metrics as evaluate() plus the logits; log the
        # metrics so log_history matches runs without --save_predictions.
        out = trainer.predict(data["test"], metric_key_prefix="test")
        trainer.log(out.metrics)
        test = out.metrics
        pred_tags, gold_tags = to_tag_sequences(np.argmax(out.predictions, axis=-1), out.label_ids, ID2LABEL)
        predictions = []
        for i, (row, pred, gold) in enumerate(zip(raw["test"], pred_tags, gold_tags)):
            assert len(pred) == len(row["tokens"]), f"test sentence {i}: word/tag count mismatch"
            predictions.append({"idx": i, "source": row.get("source"), "tokens": row["tokens"],
                                "gold": gold, "pred": pred})
    elif not args.dev_only:
        test = trainer.evaluate(data["test"], metric_key_prefix="test")

    result = {
        "run_name": run_name,
        "model": args.model,
        "checkpoint": ckpt,
        "strategy": args.strategy,
        "fraction": args.fraction,
        "seed": args.seed,
        "lr": lr,
        **({"unfreeze_layers": args.unfreeze_layers} if args.strategy == "partial" else {}),
        "train_sentences": len(data["train"]),
        "epochs_run": train_out.metrics.get("epoch"),
        "best_step": trainer.state.best_global_step,
        "train_time_sec": train_time,
        "device": torch.cuda.get_device_name(0) if trainer.args.device.type == "cuda" else str(trainer.args.device),
        **params,
        "val": {k.removeprefix("val_"): v for k, v in val.items()},
        "test": {k.removeprefix("test_"): v for k, v in test.items()} if test else None,
        # no filesystem paths in results (they get committed and shared)
        "args": {k: v for k, v in vars(args).items() if k not in ("ckpt_dir", "out_dir")
                 and (args.strategy == "lora" or k not in lora_options)
                 and (args.strategy == "partial" or k != "unfreeze_layers")
                 and (args.save_predictions or k != "save_predictions")},
        "log_history": trainer.state.log_history,
    }
    if trainer.is_world_process_zero():
        with TemporaryDirectory(dir=out_dir) as tmp:
            staged = Path(tmp) / "result.json"
            staged.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            staged.replace(out_dir / f"{run_name}.json")
        if predictions is not None:
            pred_dir = out_dir / "predictions"
            pred_dir.mkdir(exist_ok=True)
            with TemporaryDirectory(dir=pred_dir) as tmp:
                staged = Path(tmp) / "predictions.jsonl"
                with staged.open("w", encoding="utf-8") as fh:
                    for record in predictions:
                        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                staged.replace(pred_dir / f"{run_name}.test.jsonl")
        scores, prefix = (test, "test") if test else (val, "val")
        print(f"[{run_name}] {prefix} F1={scores[f'{prefix}_f1']:.4f}  "
              f"P={scores[f'{prefix}_precision']:.4f}  R={scores[f'{prefix}_recall']:.4f}  "
              f"time={train_time:.0f}s", file=sys.stderr)

        if not args.keep_checkpoints:
            shutil.rmtree(epoch_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
