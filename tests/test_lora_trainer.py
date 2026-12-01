import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from datasets import Dataset, DatasetDict
from peft import PeftModel
from safetensors.torch import load_file, save_file
from transformers import (
    AutoModelForTokenClassification, BertConfig, BertForTokenClassification,
    BertTokenizerFast, TrainingArguments,
)

import train
from skillx.data import ID2LABEL, LABEL2ID
from skillx.strategies import apply_strategy


class LoRATrainerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.base = self.root / "pretrained"
        self.base.mkdir()
        vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "Python", "is", "needed"]
        vocab_path = self.base / "vocab.txt"
        vocab_path.write_text("\n".join(vocab) + "\n")
        BertTokenizerFast(vocab_file=str(vocab_path)).save_pretrained(self.base)
        cfg = BertConfig(
            vocab_size=len(vocab), hidden_size=8, intermediate_size=12, num_attention_heads=2,
            num_hidden_layers=1, id2label=ID2LABEL, label2id=LABEL2ID,
            hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0,
        )
        BertForTokenClassification(cfg).save_pretrained(self.base)
        self.batch = {"input_ids": torch.tensor([[2, 5, 6, 7, 3]]),
                      "labels": torch.tensor([[-100, 3, 0, 1, -100]])}

    def test_real_update_and_strict_best_model_restore(self):
        model = apply_strategy(AutoModelForTokenClassification.from_pretrained(self.base), "lora",
                               lora_rank=2, lora_alpha=4, lora_target_modules=["value"],
                               lora_dropout=0.0)
        original = {k: v.clone() for k, v in model.named_parameters()}
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.01)
        model(**self.batch).loss.backward()
        optimizer.step()
        changed = {k for k, v in model.named_parameters() if not torch.equal(v, original[k])}
        self.assertTrue(any(".value.lora_B" in k for k in changed))
        self.assertTrue(any(".classifier." in k for k in changed))
        self.assertFalse([k for k in changed if ".lora_" not in k and ".classifier." not in k])
        self.assertEqual(model.peft_config["default"].target_modules, {"value"})
        trainer = train.SkillSpanTrainer(model=model, args=TrainingArguments(
            output_dir=str(self.root / "ckpts"), use_cpu=True, report_to="none",
        ))
        checkpoint = self.root / "checkpoint-1"
        trainer.save_model(str(checkpoint))
        trainer.state.best_model_checkpoint = str(checkpoint)
        model.eval()
        with torch.no_grad():
            expected = model(**self.batch).logits.clone()
            for p in model.parameters():
                if p.requires_grad:
                    p.zero_()
            self.assertFalse(torch.equal(model(**self.batch).logits, expected))
            trainer._load_best_model()
            self.assertTrue(torch.equal(model(**self.batch).logits, expected))
            fresh = PeftModel.from_pretrained(
                AutoModelForTokenClassification.from_pretrained(self.base), checkpoint
            ).eval()
            self.assertTrue(torch.equal(fresh(**self.batch).logits, expected))

        weights_path = checkpoint / "adapter_model.safetensors"
        tensors = load_file(weights_path)
        del tensors[next(k for k in tensors if k.endswith("classifier.weight"))]
        save_file(tensors, weights_path)
        with self.assertRaisesRegex(RuntimeError, "classifier"):
            trainer._load_best_model()

    def test_dev_only_entrypoint_keeps_a_reloadable_adapter(self):
        known = Dataset.from_list([
            {"tokens": ["Python", "is", "needed"], "ner_tags": ["B-Knowledge", "O", "B-Skill"]},
            {"tokens": ["Python", "is"], "ner_tags": ["B-Skill", "O"]},
        ])
        # A malformed test split makes it observable if tuning tokenizes official test rows.
        ds = DatasetDict(train=known, validation=known, test=Dataset.from_dict({"forbidden": [1]}))
        out, ckpts = self.root / "results", self.root / "checkpoints"
        argv = [
            "train.py", "--model", "bert", "--strategy", "lora", "--dev_only", "--cpu",
            "--epochs", "1", "--batch_size", "2", "--lora_rank", "2",
            "--lora_target_modules", "value", "--out_dir", str(out),
            "--ckpt_dir", str(ckpts), "--run_name", "tiny",
        ]
        with patch.dict(train.MODELS, {"bert": str(self.base)}), patch.object(
            train, "load_skillspan", return_value=ds
        ), patch.object(train, "load_subset_indices", return_value=[0, 1]), patch.object(sys, "argv", argv):
            train.main()
        result = json.loads((out / "tiny.json").read_text())
        self.assertIsNone(result["test"])
        self.assertEqual(result["args"]["lora_alpha"], 4)
        self.assertEqual(result["args"]["lora_rank"], 2)
        self.assertIn("knowledge_f1", result["val"])
        self.assertIn("skill_f1", result["val"])
        self.assertGreater(result["train_time_sec"], 0)
        adapter = ckpts / "tiny" / "best_adapter"
        restored = PeftModel.from_pretrained(
            AutoModelForTokenClassification.from_pretrained(self.base), adapter,
        )
        self.assertEqual(restored(**self.batch).logits.shape[-1], 5)
        self.assertTrue((adapter / "tokenizer.json").is_file())
        self.assertFalse(list((ckpts / "tiny").rglob("checkpoint-*")))


if __name__ == "__main__":
    unittest.main()
