"""Span-level evaluation with seqeval.

A predicted span counts as correct only if its boundaries AND type (Skill /
Knowledge) exactly match a gold span. Scored on word-level tags (one per original
SkillSpan token), not subwords. Uses seqeval's default (conlleval-style) mode,
where an I- tag that doesn't follow a matching B-/I- starts a new span.
"""
from __future__ import annotations

import numpy as np
from seqeval.metrics import classification_report, f1_score, precision_score, recall_score


def to_tag_sequences(predictions, label_ids, id2label):
    """Drop -100 positions (special tokens / non-first subwords) -> word-level tags."""
    preds, golds = [], []
    for p_row, l_row in zip(predictions, label_ids):
        p_seq, g_seq = [], []
        for p, l in zip(p_row, l_row):
            if l == -100:
                continue
            p_seq.append(id2label[int(p)])
            g_seq.append(id2label[int(l)])
        preds.append(p_seq)
        golds.append(g_seq)
    return preds, golds


def span_metrics(preds, golds) -> dict:
    report = classification_report(golds, preds, output_dict=True, zero_division=0)
    out = {
        "precision": precision_score(golds, preds, zero_division=0),
        "recall": recall_score(golds, preds, zero_division=0),
        "f1": f1_score(golds, preds, zero_division=0),
    }
    for typ in ("Skill", "Knowledge"):
        r = report.get(typ, {})
        out[f"{typ.lower()}_precision"] = r.get("precision", 0.0)
        out[f"{typ.lower()}_recall"] = r.get("recall", 0.0)
        out[f"{typ.lower()}_f1"] = r.get("f1-score", 0.0)
    return out


def build_compute_metrics(id2label):
    def compute_metrics(eval_pred):
        logits, label_ids = eval_pred
        preds = np.argmax(logits, axis=-1)
        p, g = to_tag_sequences(preds, label_ids, id2label)
        return span_metrics(p, g)

    return compute_metrics
