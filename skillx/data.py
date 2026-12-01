"""SkillSpan loading, label merging, BIO/subword alignment and stratified subsets.

Shared by every fine-tuning strategy so all experiments see identical data.
"""
from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
from datasets import DatasetDict, load_dataset

DATASET_NAME = "jjzha/skillspan"
LABELS = ["O", "B-Skill", "I-Skill", "B-Knowledge", "I-Knowledge"]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
ID2LABEL = {i: l for i, l in enumerate(LABELS)}

MODELS = {
    "bert": "bert-base-cased",
    "jobbert": "jjzha/jobbert-base-cased",
}

MAX_LENGTH = 256  # val/test never exceed this; 31 train sentences get truncated
SUBSETS_PATH = Path(__file__).resolve().parent.parent / "data" / "subsets.json"


# --------------------------------------------------------------------------- #
# Label handling
# --------------------------------------------------------------------------- #
def bio_to_spans(tags: list[str]) -> list[tuple[int, int]]:
    """Return [start, end) spans from a B/I/O sequence (no type suffix).

    A stray "I" with no open span is treated as the start of a new span.
    """
    spans, start = [], None
    for i, t in enumerate(tags):
        if t == "B" or (t == "I" and start is None):
            if start is not None:
                spans.append((start, i))
            start = i
        elif t == "O":
            if start is not None:
                spans.append((start, i))
            start = None
    if start is not None:
        spans.append((start, len(tags)))
    return spans


def merge_tags(tags_skill: list[str], tags_knowledge: list[str]) -> tuple[list[str], int]:
    """Combine the two SkillSpan annotation layers into one 5-label BIO sequence.

    SkillSpan annotates skills and knowledge separately and the two can overlap
    (typically a knowledge span nested in a skill, e.g. "experience with [Python]").
    A single token-classification head needs one label per token, so on overlap
    the skill span wins and the overlapping knowledge span is dropped whole
    (never cut in half, so the output is always valid BIO).

    Returns (labels, number_of_dropped_knowledge_spans).
    """
    n = len(tags_skill)
    labels = ["O"] * n
    skill_spans = bio_to_spans(tags_skill)
    covered = np.zeros(n, dtype=bool)
    for s, e in skill_spans:
        labels[s] = "B-Skill"
        for i in range(s + 1, e):
            labels[i] = "I-Skill"
        covered[s:e] = True
    dropped = 0
    for s, e in bio_to_spans(tags_knowledge):
        if covered[s:e].any():
            dropped += 1
            continue
        labels[s] = "B-Knowledge"
        for i in range(s + 1, e):
            labels[i] = "I-Knowledge"
    return labels, dropped


def stratum_of(source: str, labels: list[str]) -> str:
    has_s = any(l.endswith("Skill") for l in labels)
    has_k = any(l.endswith("Knowledge") for l in labels)
    return f"{source}|skill={int(has_s)}|knowledge={int(has_k)}"


def load_skillspan() -> DatasetDict:
    """Load SkillSpan with merged string labels (`ner_tags`) and a `stratum` column."""
    directory = os.environ.get("SKILLSPAN_DATA_DIR")
    if directory:
        files = {split: str(Path(directory) / name) for split, name in
                 (("train", "train.json"), ("validation", "dev.json"), ("test", "test.json"))}
        ds = load_dataset("json", data_files=files)
    else:
        ds = load_dataset(DATASET_NAME)

    def _add(ex):
        labels, dropped = merge_tags(ex["tags_skill"], ex["tags_knowledge"])
        return {
            "ner_tags": labels,
            "n_dropped_knowledge": dropped,
            "stratum": stratum_of(ex["source"], labels),
        }

    return ds.map(_add)


# --------------------------------------------------------------------------- #
# Tokenisation
# --------------------------------------------------------------------------- #
def tokenize_and_align(examples, tokenizer, max_length: int = MAX_LENGTH):
    """Tokenise pre-split words and align word labels to subwords.

    Only the first subword of each word carries the label; continuation subwords
    and special tokens get -100 so they are ignored by the loss and by seqeval.
    """
    # A few SkillSpan "words" are lone control chars (\x95, \x1a, ‍) that the
    # tokenizer deletes entirely; map them to [UNK] so every word keeps a label.
    cache = {}

    def _fix(w):
        if w not in cache:
            cache[w] = w if tokenizer.tokenize(w) else tokenizer.unk_token
        return cache[w]

    enc = tokenizer(
        [[_fix(w) for w in words] for words in examples["tokens"]],
        is_split_into_words=True,
        truncation=True,
        max_length=max_length,
    )
    all_labels = []
    for b, word_labels in enumerate(examples["ner_tags"]):
        prev = None
        ids = []
        for w in enc.word_ids(batch_index=b):
            if w is None or w == prev:
                ids.append(-100)
            else:
                ids.append(LABEL2ID[word_labels[w]])
            prev = w
        all_labels.append(ids)
    enc["labels"] = all_labels
    return enc


def tokenize_splits(ds: DatasetDict, tokenizer, max_length: int = MAX_LENGTH) -> DatasetDict:
    out = ds.map(
        lambda ex: tokenize_and_align(ex, tokenizer, max_length),
        batched=True,
        remove_columns=ds["train"].column_names,
        load_from_cache_file=False,  # cheap, and avoids stale caches after code edits
    )
    # Evaluation must cover every gold word; make sure nothing was truncated.
    for split in ("validation", "test"):
        if split not in ds:
            continue
        n_words = sum(len(t) for t in ds[split]["tokens"])
        n_labelled = sum(sum(l != -100 for l in row) for row in out[split]["labels"])
        assert n_words == n_labelled, (
            f"{split}: {n_words - n_labelled} words lost to truncation; raise max_length"
        )
    return out


# --------------------------------------------------------------------------- #
# Stratified, nested training subsets
# --------------------------------------------------------------------------- #
FRACTIONS = (0.1, 0.25, 0.5, 1.0)


def make_subsets(train, fractions=FRACTIONS, seed: int = 42) -> dict[str, list[int]]:
    """Stratified subsets of the training split, nested (10% ⊂ 25% ⊂ 50% ⊂ 100%).

    Strata = source (house/tech) x has-skill x has-knowledge, so every subset keeps
    the same mix of domains and of empty vs. labelled sentences. Nesting means a
    larger fraction only *adds* data, which keeps data-efficiency curves clean.
    """
    rng = np.random.default_rng(seed)
    by_stratum: dict[str, list[int]] = defaultdict(list)
    for i, s in enumerate(train["stratum"]):
        by_stratum[s].append(i)
    order = {s: rng.permutation(idx).tolist() for s, idx in sorted(by_stratum.items())}

    subsets = {}
    for f in fractions:
        chosen = []
        for s, idx in order.items():
            k = len(idx) if f >= 1.0 else max(1, round(f * len(idx)))
            chosen.extend(idx[:k])
        subsets[str(f)] = sorted(chosen)
    return subsets


def load_subset_indices(fraction: float, seed: int, path: Path = SUBSETS_PATH) -> list[int]:
    with open(path) as fh:
        table = json.load(fh)
    try:
        return table[f"seed{seed}"][str(float(fraction))]
    except KeyError as e:
        raise KeyError(
            f"No subset for fraction={fraction}, seed={seed} in {path}. "
            "Run scripts/make_subsets.py with that seed."
        ) from e
