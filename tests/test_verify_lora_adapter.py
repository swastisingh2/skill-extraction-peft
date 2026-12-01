import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import BertConfig, BertForTokenClassification, BertTokenizerFast

from scripts.verify_lora_adapter import check_result, score_validation
from skillx.data import ID2LABEL, LABEL2ID
from skillx.strategies import apply_strategy


class VerifyAdapterTests(unittest.TestCase):
    def test_validation_only_round_trip_matches_hand_counted_spans(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base, adapter = root / "base", root / "adapter"
            base.mkdir()
            vocab = base / "vocab.txt"
            vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nPython\nSQL\n")
            tokenizer = BertTokenizerFast(vocab_file=str(vocab))
            config = BertConfig(vocab_size=7, hidden_size=8, intermediate_size=12,
                                num_hidden_layers=1, num_attention_heads=2,
                                id2label=ID2LABEL, label2id=LABEL2ID)
            BertForTokenClassification(config).save_pretrained(base)
            model = apply_strategy(BertForTokenClassification.from_pretrained(base), "lora")
            # A known classifier predicts B-Skill on both words.
            with torch.no_grad():
                head = model.classifier.modules_to_save["default"]
                head.weight.zero_()
                head.bias.zero_()
                head.bias[LABEL2ID["B-Skill"]] = 10
            model.save_pretrained(adapter)
            tokenizer.save_pretrained(adapter)
            example = {"tokens": ["Python", "SQL"], "tags_skill": ["B", "O"],
                       "tags_knowledge": ["O", "B"]}
            # No train/test files exist at all.
            (root / "dev.json").write_text((json.dumps(example) + "\n") * 3174)
            with patch.dict(os.environ, {"SKILLSPAN_DATA_DIR": str(root)}):
                result = score_validation(adapter, torch.device("cpu"), 64)
            self.assertEqual(result["sentences"], 3174)
            self.assertEqual(result["words"], 6348)
            expected = {"precision": .5, "recall": .5, "f1": .5, "skill_precision": .5,
                        "skill_recall": 1.0, "skill_f1": 2/3, "knowledge_precision": 0.0,
                        "knowledge_recall": 0.0, "knowledge_f1": 0.0}
            recorded = {"strategy": "lora", "checkpoint": str(base), "val": expected}
            check_result(result, recorded)
            expected["knowledge_f1"] = 1.0
            with self.assertRaisesRegex(ValueError, "knowledge_f1"):
                check_result(result, recorded)


if __name__ == "__main__":
    unittest.main()
