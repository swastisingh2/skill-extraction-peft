"""Generate the stratified, nested training subsets and print dataset stats.

    python scripts/make_subsets.py --seeds 42 43 44

Writes data/subsets.json (commit it, so every teammate trains on identical data).
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from skillx.data import FRACTIONS, SUBSETS_PATH, load_skillspan, make_subsets  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = ap.parse_args()

    ds = load_skillspan()
    for split in ds:
        d = ds[split]
        tags = Counter(t for row in d["ner_tags"] for t in row)
        print(f"{split:<10} sents={len(d):>5}  B-Skill={tags['B-Skill']:>5}  "
              f"B-Knowledge={tags['B-Knowledge']:>5}  "
              f"knowledge spans dropped (overlap)={sum(d['n_dropped_knowledge'])}")

    train = ds["train"]
    full_strata = Counter(train["stratum"])
    table = {}
    for seed in args.seeds:
        subsets = make_subsets(train, FRACTIONS, seed)
        table[f"seed{seed}"] = subsets
        for f, idx in subsets.items():
            strata = Counter(train[i]["stratum"] for i in idx)
            worst = max(abs(strata[s] / len(idx) - full_strata[s] / len(train)) for s in full_strata)
            print(f"seed={seed} frac={f:<5} n={len(idx):>5}  max stratum-share deviation={worst:.4f}")

    SUBSETS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(SUBSETS_PATH, "w") as fh:
        json.dump(table, fh)
    print(f"wrote {SUBSETS_PATH}")


if __name__ == "__main__":
    main()
