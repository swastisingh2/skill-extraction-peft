"""Summarize test metrics from the classifier-only and full fine-tuning grids.

    python scripts/summarize_results.py                  # classifier-only
    python scripts/summarize_results.py --strategy full
    python scripts/summarize_results.py --strategy both
"""
import argparse
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TITLES = {
    "classifier_only": "Classifier-only results (frozen encoder, linear head)",
    "full": "Full fine-tuning results",
}


def ms(xs, scale=100.0):
    """'mean ± std' over seeds (std = 0 when there is a single seed)."""
    xs = [x * scale for x in xs]
    sd = st.stdev(xs) if len(xs) > 1 else 0.0
    return f"{st.mean(xs):.1f} ± {sd:.1f}"


def summarize(strategy):
    res = ROOT / "results" / strategy
    runs = defaultdict(list)  # (model, fraction) -> [result, ...]
    for path in sorted(res.glob("*.json")):  # top level only; lr_sweep/ is separate
        r = json.loads(path.read_text())
        runs[(r["model"], r["fraction"])].append(r)
    if not runs:
        raise SystemExit(f"no results in {res}")

    fracs = sorted({f for _, f in runs})
    lines = [
        f"# {TITLES[strategy]}",
        "",
        "Test-set span-level scores ×100, mean ± std over seeds 42/43/44. LR picked per model on "
        "dev F1 (see `lr_sweep/`).",
        "",
        "| Model | Train % | Sents | Seeds | F1 | P | R | Skill F1 | Knowledge F1 | Epochs | Train time (s) |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for model in ("bert", "jobbert"):
        for frac in fracs:
            rs = runs.get((model, frac), [])
            if not rs:
                continue
            t = [r["test"] for r in rs]
            lines.append(
                f"| {model} | {int(frac * 100)} | {rs[0]['train_sentences']} | {len(rs)} "
                f"| {ms([x['f1'] for x in t])} | {ms([x['precision'] for x in t])} "
                f"| {ms([x['recall'] for x in t])} | {ms([x['skill_f1'] for x in t])} "
                f"| {ms([x['knowledge_f1'] for x in t])} "
                f"| {st.mean(r['epochs_run'] for r in rs):.1f} "
                f"| {st.mean(r['train_time_sec'] for r in rs):.0f} |"
            )

    # Domain-adaptation gain at each data size
    lines += ["", "## JobBERT − BERT (test F1 ×100)", "", "| Train % | Δ F1 |", "|---|---|"]
    for frac in fracs:
        b, j = runs.get(("bert", frac)), runs.get(("jobbert", frac))
        if b and j:
            d = st.mean(r["test"]["f1"] for r in j) - st.mean(r["test"]["f1"] for r in b)
            lines.append(f"| {int(frac * 100)} | {d * 100:+.1f} |")

    any_run = next(iter(runs.values()))[0]
    lines += [
        "",
        f"Trainable parameters: {any_run['trainable_params']:,} of {any_run['total_params']:,} "
        f"({any_run['trainable_pct']:.3f}%). LR: "
        + ", ".join(f"{m}={runs[(m, fracs[0])][0]['lr']:g}" for m in ("bert", "jobbert") if (m, fracs[0]) in runs)
        + f". GPU: {any_run['device']}.",
    ]
    out = res / "summary.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--strategy", choices=[*TITLES, "both"], default="classifier_only")
    strategy = parser.parse_args().strategy
    strategies = TITLES if strategy == "both" else [strategy]
    for name in strategies:
        summarize(name)


if __name__ == "__main__":
    main()
