"""Which parameters get updated during fine-tuning."""
from __future__ import annotations

from peft import LoraConfig, TaskType, get_peft_model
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


def partial(model, *, unfreeze_layers: int, **_):
    """Freeze embeddings and the lower layers; train the top `unfreeze_layers` layers + head."""
    layers = model.base_model.encoder.layer
    if not 0 <= unfreeze_layers <= len(layers):
        raise ValueError(f"unfreeze_layers must be in [0, {len(layers)}], got {unfreeze_layers}")
    classifier_only(model)
    if unfreeze_layers > 0:  # layers[-0:] would select every layer
        for layer in layers[-unfreeze_layers:]:
            layer.requires_grad_(True)
    return model


def lora(model, *, lora_rank=8, lora_alpha=None, lora_dropout=0.1,
         lora_target_modules=("query", "value")):
    """Learn low-rank updates and the five-label head; freeze the pretrained encoder."""
    config = LoraConfig(
        task_type=TaskType.TOKEN_CLS, r=lora_rank,
        lora_alpha=2 * lora_rank if lora_alpha is None else lora_alpha,
        lora_dropout=lora_dropout, target_modules=list(lora_target_modules),
    )
    # PEFT's TOKEN_CLS wrapper also trains and saves the BERT classifier.
    return get_peft_model(model, config)


STRATEGIES = {"classifier_only": classifier_only, "full": full, "partial": partial, "lora": lora}
DEFAULT_LR = {"classifier_only": 1e-3, "full": 1e-3, "partial": 1e-4, "lora": 2e-4}


def apply_strategy(model, name: str, **kwargs):
    if name not in STRATEGIES:
        raise ValueError(f"unknown strategy {name!r}; choose from {list(STRATEGIES)}")
    return STRATEGIES[name](model, **kwargs)
