"""Reload a saved SkillSpan adapter and reproduce its nine validation span metrics."""

import argparse
import json
import math
import os
import sys
from itertools import islice
from pathlib import Path

import torch
from datasets import load_dataset
from peft import PeftConfig, PeftModel, get_peft_model_state_dict
from safetensors.torch import load_file
from transformers import AutoModelForTokenClassification, AutoTokenizer, DataCollatorForTokenClassification

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from skillx.data import DATASET_NAME, ID2LABEL, LABEL2ID, LABELS, merge_tags, tokenize_and_align
from skillx.metrics import span_metrics, to_tag_sequences


def validation_rows():
    directory = os.environ.get("SKILLSPAN_DATA_DIR")
    if directory:
        with (Path(directory) / "dev.json").open(encoding="utf-8") as stream:
            yield from (json.loads(line) for line in stream if line.strip())
    else:
        yield from load_dataset(DATASET_NAME, split="validation", streaming=True)


def score_validation(adapter, device, batch_size):
    config = PeftConfig.from_pretrained(adapter)
    base = AutoModelForTokenClassification.from_pretrained(
        config.base_model_name_or_path, revision=config.revision,
        num_labels=len(LABELS), id2label=ID2LABEL, label2id=LABEL2ID,
    )
    model = PeftModel.from_pretrained(base, adapter)
    # Verify that every adapter tensor, including the five-label classifier,
    # was restored before moving the model to the evaluation device.
    saved = load_file(str(adapter / "adapter_model.safetensors"))
    restored = get_peft_model_state_dict(model, save_embedding_layers=False)
    if saved.keys() != restored.keys() or any(not torch.equal(value, restored[key])
                                              for key, value in saved.items()):
        raise ValueError("Reloaded adapter tensors differ from adapter_model.safetensors")
    model.to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(adapter)
    collate = DataCollatorForTokenClassification(tokenizer)
    rows = validation_rows()
    predictions, gold = [], []
    with torch.inference_mode():
        while batch := list(islice(rows, batch_size)):
            words = [row["tokens"] for row in batch]
            labels = [merge_tags(row["tags_skill"], row["tags_knowledge"])[0] for row in batch]
            enc = tokenize_and_align({"tokens": words, "ner_tags": labels}, tokenizer)
            tensors = collate([{key: value[i] for key, value in enc.items()} for i in range(len(batch))])
            expected = tensors.pop("labels")
            inputs = {key: tensor.to(device) for key, tensor in tensors.items()}
            ids = model(**inputs).logits.argmax(dim=-1).cpu().numpy()
            preds, true = to_tag_sequences(ids, expected.numpy(), ID2LABEL)
            if any(len(seq) != len(tokens) for seq, tokens in zip(true, words)):
                raise ValueError("Tokenization dropped validation words")
            predictions.extend(preds)
            gold.extend(true)
    if len(gold) != 3174:
        raise ValueError(f"Expected 3174 public SkillSpan validation sentences; saw {len(gold)}")
    return {"checkpoint": config.base_model_name_or_path, "device": str(device),
            "sentences": len(gold), "words": sum(map(len, gold)), "val": span_metrics(predictions, gold)}


def check_result(actual, recorded):
    if recorded.get("strategy") != "lora" or actual["checkpoint"] != recorded.get("checkpoint"):
        raise ValueError("Result strategy or base checkpoint does not match the adapter")
    differences = []
    for name, value in actual["val"].items():
        expected = recorded["val"].get(name)
        if not isinstance(expected, (int, float)) or not math.isclose(value, expected, rel_tol=0, abs_tol=1e-8):
            differences.append(f"{name}: measured {value}, recorded {expected}")
    if differences:
        raise ValueError("Validation mismatch: " + "; ".join(differences))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--adapter", type=Path, required=True, help="Selected best_adapter directory")
    ap.add_argument("--result", type=Path, help="Optional train.py result JSON to verify")
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    group.add_argument("--cpu", "--no_cuda", dest="device", action="store_const", const="cpu")
    ap.add_argument("--batch_size", type=int, default=64, help="Use 64 to match the team trainer")
    args = ap.parse_args()
    if args.batch_size < 1:
        ap.error("batch_size must be positive")
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    result = score_validation(args.adapter, torch.device(device), args.batch_size)
    if args.result:
        try:
            check_result(result, json.loads(args.result.read_text(encoding="utf-8")))
        except ValueError as error:
            print(json.dumps(result, indent=2))
            ap.exit(1, f"{error}\n")
        result["verified_result"] = str(args.result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
