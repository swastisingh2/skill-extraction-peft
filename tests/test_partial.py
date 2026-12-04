import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from datasets import Dataset, DatasetDict
from transformers import BertConfig, BertForTokenClassification, BertTokenizerFast

import train
from skillx.data import ID2LABEL, LABEL2ID
from skillx.strategies import apply_strategy, count_params

ROOT = Path(__file__).resolve().parents[1]
N_LAYERS = 3


def tiny_config(vocab_size):
    return BertConfig(
        vocab_size=vocab_size, hidden_size=8, intermediate_size=12, num_attention_heads=2,
        num_hidden_layers=N_LAYERS, id2label=ID2LABEL, label2id=LABEL2ID,
        hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0,
    )


def trainable_names(model):
    return {n for n, p in model.named_parameters() if p.requires_grad}


class PartialStrategyTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model_fn = lambda: BertForTokenClassification(tiny_config(8))
        self.batch = {"input_ids": torch.tensor([[2, 5, 6, 7, 3]]),
                      "labels": torch.tensor([[-100, 3, 0, 1, -100]])}

    def layer_params(self, model, i):
        return sum(p.numel() for p in model.bert.encoder.layer[i].parameters())

    def test_k0_matches_classifier_only(self):
        partial = apply_strategy(self.model_fn(), "partial", unfreeze_layers=0)
        head = apply_strategy(self.model_fn(), "classifier_only")
        self.assertEqual(trainable_names(partial), trainable_names(head))
        self.assertTrue(all(n.startswith("classifier.") for n in trainable_names(partial)))
        self.assertEqual(count_params(partial)["trainable_params"], 8 * 5 + 5)

    def test_top_k_layers_and_head_are_trainable(self):
        for k in range(N_LAYERS + 1):
            model = apply_strategy(self.model_fn(), "partial", unfreeze_layers=k)
            names = trainable_names(model)
            unfrozen = {int(n.split(".")[3]) for n in names if n.startswith("bert.encoder.layer.")}
            self.assertEqual(unfrozen, set(range(N_LAYERS - k, N_LAYERS)), f"k={k}")
            self.assertFalse([n for n in names if n.startswith("bert.embeddings.")])
            self.assertTrue({"classifier.weight", "classifier.bias"} <= names)
            expected = 8 * 5 + 5 + sum(self.layer_params(model, i) for i in range(N_LAYERS - k, N_LAYERS))
            self.assertEqual(count_params(model)["trainable_params"], expected, f"k={k}")

    def test_k_equal_to_depth_is_full_minus_embeddings(self):
        model = apply_strategy(self.model_fn(), "partial", unfreeze_layers=N_LAYERS)
        frozen = {n for n, p in model.named_parameters() if not p.requires_grad}
        self.assertTrue(frozen)
        self.assertTrue(all(n.startswith("bert.embeddings.") for n in frozen))

    def test_out_of_range_k_is_rejected(self):
        for k in (-1, N_LAYERS + 1):
            with self.assertRaises(ValueError):
                apply_strategy(self.model_fn(), "partial", unfreeze_layers=k)

    def test_training_step_only_updates_top_layers_and_head(self):
        model = apply_strategy(self.model_fn(), "partial", unfreeze_layers=1)
        before = {n: p.detach().clone() for n, p in model.named_parameters()}
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.01)
        model(**self.batch).loss.backward()
        opt.step()
        changed = {n for n, p in model.named_parameters() if not torch.equal(p, before[n])}
        top = f"bert.encoder.layer.{N_LAYERS - 1}."
        self.assertTrue(any(n.startswith(top) for n in changed))
        self.assertTrue(any(n.startswith("classifier.") for n in changed))
        self.assertFalse([n for n in changed if not (n.startswith(top) or n.startswith("classifier."))])


class PartialEntrypointTests(unittest.TestCase):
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
        BertForTokenClassification(tiny_config(len(vocab))).save_pretrained(self.base)
        known = Dataset.from_list([
            {"tokens": ["Python", "is", "needed"], "ner_tags": ["B-Knowledge", "O", "B-Skill"],
             "source": "tech"},
            {"tokens": ["Python", "is"], "ner_tags": ["B-Skill", "O"], "source": "house"},
        ])
        self.ds = DatasetDict(train=known, validation=known, test=known)

    def run_main(self, *extra):
        out, ckpts = self.root / "results", self.root / "checkpoints"
        argv = ["train.py", "--model", "bert", "--cpu", "--epochs", "1", "--batch_size", "2",
                "--out_dir", str(out), "--ckpt_dir", str(ckpts), *extra]
        with patch.dict(train.MODELS, {"bert": str(self.base)}), patch.object(
            train, "load_skillspan", return_value=self.ds
        ), patch.object(train, "load_subset_indices", return_value=[0, 1]), patch.object(sys, "argv", argv):
            train.main()
        return out

    def test_partial_run_writes_k_metrics_and_predictions(self):
        out = self.run_main("--strategy", "partial", "--unfreeze_layers", "2", "--lr", "1e-3",
                            "--save_predictions")
        name = "bert_partial_frac1.0_seed42_lr0.001_k2"
        result = json.loads((out / f"{name}.json").read_text())
        self.assertEqual(result["unfreeze_layers"], 2)
        self.assertEqual(result["args"]["unfreeze_layers"], 2)
        self.assertTrue(result["args"]["save_predictions"])
        self.assertLess(result["trainable_params"], result["total_params"])
        for key in ("precision", "recall", "f1", "skill_f1", "knowledge_f1"):
            self.assertIn(key, result["test"])
        self.assertTrue(any("test_f1" in row for row in result["log_history"]))
        rows = [json.loads(line) for line in
                (out / "predictions" / f"{name}.test.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["tokens"], ["Python", "is", "needed"])
        self.assertEqual(rows[0]["gold"], ["B-Knowledge", "O", "B-Skill"])
        self.assertEqual(rows[1]["source"], "house")
        self.assertTrue(all(len(r["pred"]) == len(r["tokens"]) for r in rows))

    def test_other_strategies_keep_their_args_schema(self):
        out = self.run_main("--strategy", "classifier_only", "--run_name", "head")
        result = json.loads((out / "head.json").read_text())
        self.assertNotIn("unfreeze_layers", result)
        self.assertNotIn("unfreeze_layers", result["args"])
        self.assertNotIn("save_predictions", result["args"])
        self.assertFalse((out / "predictions").exists())

    def test_cli_validation(self):
        bad = [
            ["--strategy", "partial"],
            ["--strategy", "full", "--unfreeze_layers", "2"],
            ["--strategy", "partial", "--unfreeze_layers", "-1"],
            ["--strategy", "partial", "--unfreeze_layers", "2", "--dev_only", "--save_predictions"],
        ]
        for args in bad:
            with self.subTest(args=args), patch.object(sys, "argv", ["train.py", "--model", "bert", *args]):
                with self.assertRaises(SystemExit):
                    train.parse_args()


class PartialSummaryTests(unittest.TestCase):
    def test_summary_groups_by_k(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for model in ("bert", "jobbert"):
                for k in (2, 4):
                    for seed in (42, 43):
                        f1 = 0.4 + 0.01 * k + (0.05 if model == "jobbert" else 0)
                        scores = {m: f1 for m in ("f1", "precision", "recall", "skill_f1", "knowledge_f1")}
                        row = {"model": model, "unfreeze_layers": k, "fraction": 0.1, "seed": seed,
                               "lr": 1e-4, "train_sentences": 481, "test": scores, "val": scores,
                               "epochs_run": 5.0, "train_time_sec": 10.0, "trainable_params": k * 10,
                               "total_params": 1000, "trainable_pct": k, "device": "cpu"}
                        (root / f"{model}_k{k}_s{seed}.json").write_text(json.dumps(row))
            subprocess.run([sys.executable, str(ROOT / "scripts" / "summarize_results.py"),
                            "--strategy", "partial", "--results-dir", str(root)],
                           check=True, capture_output=True, env={**os.environ, "PYTHONUTF8": "1"})
            summary = (root / "summary.md").read_text(encoding="utf-8")
            self.assertIn("| bert | 2 | 10 | 481 | 2 | 42.0 ± 0.0", summary)
            self.assertIn("| jobbert | 4 | 10 | 481 | 2 | 49.0 ± 0.0", summary)
            self.assertIn("| 2 | +5.0 |", summary)
            self.assertIn("| 4 | +5.0 |", summary)


if __name__ == "__main__":
    unittest.main()
