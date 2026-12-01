import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from datasets import load_dataset
from skillx.data import load_skillspan


class LocalReleaseTest(unittest.TestCase):
    def test_local_files_use_the_same_label_merging(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            row = {"tokens": ["Python", "skills"], "source": "house",
                   "tags_skill": ["O", "B"], "tags_knowledge": ["B", "O"]}
            for filename in ("train.json", "dev.json", "test.json"):
                (root / filename).write_text(json.dumps(row) + "\n", encoding="utf-8")

            def load_local(builder, **kwargs):
                self.assertEqual(builder, "json")
                return load_dataset(builder, cache_dir=str(root / "cache"), **kwargs)

            with patch.dict(os.environ, SKILLSPAN_DATA_DIR=tmp), patch(
                "skillx.data.load_dataset", side_effect=load_local
            ):
                data = load_skillspan()
            self.assertEqual(list(data), ["train", "validation", "test"])
            for split in data.values():
                self.assertEqual(split[0]["ner_tags"], ["B-Knowledge", "B-Skill"])
