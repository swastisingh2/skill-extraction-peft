"""Which parameters get updated during fine-tuning."""
from __future__ import annotations

from torch import nn


def count_params(model: nn.Module) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total_params": total, "trainable_params": trainable,
            "trainable_pct": 100.0 * trainable / total}


def classifier_only(model, **_):
    """Freeze the whole encoder (embeddings + all 12 layers); train only the head."""
    for p in model.base_model.parameters():
        p.requires_grad = False
    for p in model.classifier.parameters():
        p.requires_grad = True
    return model


def full(model, **_):
    """Update the embeddings, all encoder layers and the classification head."""
    return model.requires_grad_(True)


STRATEGIES = {"classifier_only": classifier_only, "full": full}
DEFAULT_LR = {"classifier_only": 1e-3, "full": 1e-3}


def apply_strategy(model, name: str, **kwargs):
    if name not in STRATEGIES:
        raise ValueError(f"unknown strategy {name!r}; choose from {list(STRATEGIES)}")
    return STRATEGIES[name](model, **kwargs)
