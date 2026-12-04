"""Summarize test metrics from the team's fine-tuning grids.

    python scripts/summarize_results.py                  # classifier-only
    python scripts/summarize_results.py --strategy full
    python scripts/summarize_results.py --strategy both
    python scripts/summarize_results.py --strategy lora
    python scripts/summarize_results.py --strategy partial   # one row per (model, k, fraction)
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
    "partial": "Partial fine-tuning results (top-k encoder layers + head)",
    "lora": "LoRA results (rank 8, alpha 16, query and value)",
}


def ms(xs, scale=100.0):
    """'mean ± std' over seeds (std = 0 when there is a single seed)."""
    xs = [x * scale for x in xs]
    sd = st.stdev(xs) if len(xs) > 1 else 0.0
    return f"{st.mean(xs):.1f} ± {sd:.1f}"


def lora_cohort(directory):
    # Import only for LoRA, keeping existing workflows independent of its launcher.
    if __package__:
        from .run_lora import MODELS, Run, ablation_runs, grid_runs, winning_rate
    else:
        from run_lora import MODELS, Run, ablation_runs, grid_runs, winning_rate
    rows, ablation_lines = [], []
    for model in MODELS:
        lr = winning_rate(directory, model)
        rows.extend(run.read(directory) for run in grid_runs(model, lr))
        baseline = Run(model, 0.1, 42, lr)
        variants = [(baseline, directory)] + [(trial, directory / "ablation") for trial in ablation_runs(model, lr)]
        for trial, folder in variants:
            if (folder / (trial.name + ".json")).exists():
                record = trial.read(folder)
                score = f"{100 * record['val']['f1']:.1f}"
            else:
                score = "pending"
            ablation_lines.append(f"| {model} | {lr:g} | {trial.rank} | {2 * trial.rank} "
                                  f"| {', '.join(trial.targets)} | {score} |")
    appendix = [
        "", "## Validation-only rank and target comparison", "",
        "Fixed 10% training subset and seed 42. The rank-8 query/value baseline reuses the grid's validation score. "
        "These single-seed trials use each model's selected learning rate.", "",
        "| Model | LR | Rank | Alpha | Modules | Dev F1 ×100 |", "|---|---|---|---|---|---|",
        *ablation_lines,
    ]
    return rows, appendix


def summarize(strategy, res=None):
    res = res or ROOT / "results" / strategy
    if strategy == "lora":
        records, appendix = lora_cohort(res)
    else:
        records = (json.loads(path.read_text()) for path in sorted(res.glob("*.json")))
        appendix = []
    if strategy == "partial":
        return summarize_partial(list(records), res)
    runs = defaultdict(list)  # (model, fraction) -> [result, ...]
    for r in records:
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
        + (". Devices: " + ", ".join(sorted({r["device"] for rs in runs.values() for r in rs})) + "."
           if strategy == "lora" else f". GPU: {any_run['device']}."),
    ]
    lines.extend(appendix)
    out = res / "summary.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def summarize_partial(records, res):
    """Like summarize(), but runs are grouped by (model, unfreeze_layers, fraction)."""
    runs = defaultdict(list)
    for r in records:
        runs[(r["model"], r["unfreeze_layers"], r["fraction"])].append(r)
    if not runs:
        raise SystemExit(f"no results in {res}")
    ks = sorted({k for _, k, _ in runs})
    fracs = sorted({f for _, _, f in runs})
    lines = [
        f"# {TITLES['partial']}",
        "",
        "Test-set span-level scores ×100, mean ± std over seeds 42/43/44. k = number of top "
        "encoder layers trained (embeddings and lower layers frozen). LR picked per model on "
        "dev F1 (see `lr_sweep/`).",
        "",
        "| Model | k | Train % | Sents | Seeds | F1 | P | R | Skill F1 | Knowledge F1 | Trainable % "
        "| Epochs | Train time (s) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for model in ("bert", "jobbert"):
        for k in ks:
            for frac in fracs:
                rs = runs.get((model, k, frac), [])
                if not rs:
                    continue
                t = [r["test"] for r in rs]
                lines.append(
                    f"| {model} | {k} | {int(frac * 100)} | {rs[0]['train_sentences']} | {len(rs)} "
                    f"| {ms([x['f1'] for x in t])} | {ms([x['precision'] for x in t])} "
                    f"| {ms([x['recall'] for x in t])} | {ms([x['skill_f1'] for x in t])} "
                    f"| {ms([x['knowledge_f1'] for x in t])} | {rs[0]['trainable_pct']:.2f} "
                    f"| {st.mean(r['epochs_run'] for r in rs):.1f} "
                    f"| {st.mean(r['train_time_sec'] for r in rs):.0f} |"
                )

    lines += ["", "## JobBERT − BERT (test F1 ×100)", "",
              "| k | " + " | ".join(f"{int(f * 100)}%" for f in fracs) + " |",
              "|---|" + "---|" * len(fracs)]
    for k in ks:
        cells = []
        for frac in fracs:
            b, j = runs.get(("bert", k, frac)), runs.get(("jobbert", k, frac))
            if b and j:
                d = st.mean(r["test"]["f1"] for r in j) - st.mean(r["test"]["f1"] for r in b)
                cells.append(f"{d * 100:+.1f}")
            else:
                cells.append("–")
        lines.append(f"| {k} | " + " | ".join(cells) + " |")

    lrs = sorted({(r["model"], r["lr"]) for rs in runs.values() for r in rs})
    lines += [
        "",
        "Trainable parameters per k: "
        + ", ".join(f"k={k}: {next(rs[0] for (m, kk, _), rs in runs.items() if kk == k)['trainable_params']:,}"
                    for k in ks)
        + f" of {next(iter(runs.values()))[0]['total_params']:,}. LR: "
        + ", ".join(f"{m}={lr:g}" for m, lr in lrs)
        + ". Devices: " + ", ".join(sorted({r["device"] for rs in runs.values() for r in rs})) + ".",
    ]
    out = res / "summary.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--strategy", choices=[*TITLES, "both"], default="classifier_only")
    parser.add_argument("--results-dir", type=Path, help="directory containing results for the requested strategy")
    args = parser.parse_args()
    if args.strategy == "both" and args.results_dir:
        parser.error("--results-dir requires a single strategy")
    strategies = ("classifier_only", "full") if args.strategy == "both" else [args.strategy]
    for name in strategies:
        try:
            summarize(name, args.results_dir)
        except (OSError, ValueError) as exc:
            parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
