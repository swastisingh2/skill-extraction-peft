# LoRA results (rank 8, alpha 16, query and value)

Test-set span-level scores ×100, mean ± std over seeds 42/43/44. LR picked per model on dev F1 (see `lr_sweep/`).

| Model | Train % | Sents | Seeds | F1 | P | R | Skill F1 | Knowledge F1 | Epochs | Train time (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| bert | 10 | 481 | 3 | 31.7 ± 2.2 | 27.6 ± 2.7 | 37.3 ± 1.4 | 23.5 ± 2.3 | 40.3 ± 1.8 | 24.3 | 177 |
| bert | 25 | 1201 | 3 | 42.6 ± 1.3 | 38.8 ± 1.6 | 47.2 ± 1.5 | 32.9 ± 3.2 | 51.3 ± 1.0 | 25.0 | 272 |
| bert | 50 | 2400 | 3 | 46.5 ± 0.5 | 42.7 ± 0.7 | 51.1 ± 0.4 | 38.6 ± 0.6 | 53.8 ± 0.4 | 22.3 | 377 |
| bert | 100 | 4800 | 3 | 51.6 ± 0.9 | 48.4 ± 1.6 | 55.1 ± 0.1 | 42.5 ± 1.1 | 59.7 ± 1.4 | 26.3 | 762 |
| jobbert | 10 | 481 | 3 | 43.0 ± 1.8 | 37.8 ± 2.0 | 49.7 ± 1.9 | 33.2 ± 1.5 | 53.1 ± 2.2 | 14.7 | 106 |
| jobbert | 25 | 1201 | 3 | 51.1 ± 1.1 | 47.5 ± 0.5 | 55.2 ± 1.8 | 41.8 ± 0.4 | 59.8 ± 1.5 | 15.7 | 170 |
| jobbert | 50 | 2400 | 3 | 50.5 ± 1.3 | 45.9 ± 1.8 | 56.3 ± 2.0 | 40.9 ± 2.0 | 59.4 ± 0.6 | 8.3 | 140 |
| jobbert | 100 | 4800 | 3 | 57.6 ± 0.9 | 54.0 ± 0.9 | 61.8 ± 1.0 | 49.4 ± 1.6 | 65.2 ± 1.4 | 19.3 | 562 |

## JobBERT − BERT (test F1 ×100)

| Train % | Δ F1 |
|---|---|
| 10 | +11.3 |
| 25 | +8.5 |
| 50 | +4.0 |
| 100 | +6.0 |

Trainable parameters: 298,757 of 108,022,282 (0.277%). LR: bert=0.0003, jobbert=0.001. Devices: Tesla V100-SXM2-32GB.

## Validation-only rank and target comparison

Fixed 10% training subset and seed 42. The rank-8 query/value baseline reuses the grid's validation score. These single-seed trials use each model's selected learning rate.

| Model | LR | Rank | Alpha | Modules | Dev F1 ×100 |
|---|---|---|---|---|---|
| bert | 0.0003 | 8 | 16 | query, value | 33.0 |
| bert | 0.0003 | 4 | 8 | query, value | 1.9 |
| bert | 0.0003 | 8 | 16 | value | 2.0 |
| jobbert | 0.001 | 8 | 16 | query, value | 42.9 |
| jobbert | 0.001 | 4 | 8 | query, value | 42.9 |
| jobbert | 0.001 | 8 | 16 | value | 43.7 |
