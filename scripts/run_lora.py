"""Run the team LoRA protocol. Stages run in the order sweep, grid, ablation.

    python scripts/run_lora.py all
    python scripts/run_lora.py sweep --model bert
    python scripts/run_lora.py grid --model bert --seed 42

Only validation F1 selects a learning rate. Run names encode the LoRA variant.
"""
import argparse
import fcntl
import json
import math
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("bert", "jobbert")
RATES = (1e-4, 3e-4, 1e-3)
FRACTIONS = (0.1, 0.25, 0.5, 1.0)
SEEDS = (42, 43, 44)
METRICS = ("precision", "recall", "f1", "skill_f1", "knowledge_f1")
SUBSETS = json.loads((ROOT / "data/subsets.json").read_text())


@dataclass(frozen=True)
class Run:
    model: str
    fraction: float
    seed: int
    lr: float
    rank: int = 8
    targets: tuple = ("query", "value")
    dev_only: bool = False

    @property
    def name(self):
        return (f"{self.model}_lora_frac{self.fraction}_seed{self.seed}_lr{self.lr:g}"
                f"_r{self.rank}_{'-'.join(self.targets)}" + ("_dev" if self.dev_only else ""))

    def train_args(self):
        return dict(
            model=self.model, strategy="lora", run_name=self.name, fraction=self.fraction,
            seed=self.seed, lr=self.lr, epochs=30, patience=3, batch_size=16,
            warmup_ratio=0.1, weight_decay=0.01, max_steps=-1,
            lora_rank=self.rank, lora_alpha=2*self.rank, lora_dropout=0.1,
            lora_target_modules=list(self.targets), dev_only=self.dev_only,
        )

    def read(self, directory, cpu=None):
        """Require the exact requested protocol, including a complete score record."""
        path = directory / (self.name + ".json")
        row = json.loads(path.read_text())
        args = row.get("args", {})
        expected = self.train_args()
        if cpu is not None:
            expected["cpu"] = cpu
        for key, value in expected.items():
            if args.get(key) != value:
                raise ValueError(f"{path}: args.{key} expected {value!r}, got {args.get(key)!r}")
        for key in ("model", "strategy", "run_name", "fraction", "seed", "lr"):
            if row.get(key) != expected[key]:
                raise ValueError(f"{path}: inconsistent {key}")
        if row.get("train_sentences") != len(SUBSETS[f"seed{self.seed}"][str(self.fraction)]):
            raise ValueError(f"{path}: unexpected train_sentences")
        if self.dev_only and row.get("test") is not None:
            raise ValueError(f"{path}: dev-only run unexpectedly contains test results")
        for split in (("val",) if self.dev_only else ("val", "test")):
            scores = row.get(split) or {}
            for metric in METRICS:
                score = scores.get(metric)
                if type(score) not in (int, float) or not math.isfinite(score) or not 0 <= score <= 1:
                    raise ValueError(f"{path}: invalid {split}.{metric}")
        for key in ("epochs_run", "train_time_sec", "trainable_params", "total_params", "trainable_pct"):
            value = row.get(key)
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{path}: invalid {key}")
        return row

    def execute(self, directory, checkpoints, cpu):
        # A second worker on the same run waits for the atomic result and validates it.
        locks = checkpoints / ".locks"
        locks.mkdir(parents=True, exist_ok=True)
        with (locks / (self.name + ".lock")).open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if (directory / (self.name + ".json")).exists():
                self.read(directory, cpu)
                print(f"Reusing {self.name}", flush=True)
                return
            command = [sys.executable, str(ROOT / "train.py"), "--out_dir", str(directory),
                       "--ckpt_dir", str(checkpoints)]
            for key, value in self.train_args().items():
                if value is False:
                    continue
                command.append("--" + key)
                if value is not True:
                    values = value if isinstance(value, list) else [value]
                    command.extend(map(str, values))
            if cpu:
                command.append("--cpu")
            subprocess.run(command, cwd=ROOT, check=True)
            self.read(directory, cpu)


def winning_rate(root, model, cpu=None):
    # Ascending rate order breaks an exact tie in favor of the smaller rate.
    def dev_f1(lr):
        trial = Run(model, 1.0, 42, lr, dev_only=True)
        return trial.read(root / "lr_sweep", cpu)["val"]["f1"]

    return max(RATES, key=dev_f1)


def grid_runs(model, lr, seeds=SEEDS, fractions=FRACTIONS):
    return [Run(model, frac, seed, lr) for seed in seeds for frac in fractions]


def ablation_runs(model, lr):
    return [Run(model, 0.1, 42, lr, rank=4, dev_only=True),
            Run(model, 0.1, 42, lr, targets=("value",), dev_only=True)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("sweep", "grid", "ablation", "all"))
    parser.add_argument("--model", choices=MODELS, help="run one backbone instead of both")
    parser.add_argument("--seed", type=int, choices=SEEDS, help="run one seed of the grid")
    parser.add_argument("--fraction", type=float, choices=FRACTIONS, help="run one training fraction of the grid")
    parser.add_argument("--sweep-lr", type=float, choices=RATES, help="run one learning rate of the sweep")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results/lora")
    parser.add_argument("--ckpt-dir", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    if (args.seed is not None or args.fraction is not None) and args.stage != "grid":
        parser.error("--seed and --fraction apply to the grid stage")
    if args.sweep_lr is not None and args.stage != "sweep":
        parser.error("--sweep-lr applies to the sweep stage")
    root, checkpoints = args.results_dir.resolve(), args.ckpt_dir.resolve()
    stages = ("sweep", "grid", "ablation") if args.stage == "all" else (args.stage,)
    try:
        for stage in stages:
            for model in ((args.model,) if args.model else MODELS):
                if stage == "sweep":
                    for lr in ((args.sweep_lr,) if args.sweep_lr is not None else RATES):
                        Run(model, 1.0, 42, lr, dev_only=True).execute(root / "lr_sweep", checkpoints, args.cpu)
                    continue
                lr = winning_rate(root, model, args.cpu)
                print(f"{model} selected learning rate {lr:g} by validation F1", flush=True)
                if stage == "grid":
                    seeds = (args.seed,) if args.seed else SEEDS
                    fractions = (args.fraction,) if args.fraction is not None else FRACTIONS
                    for run in grid_runs(model, lr, seeds, fractions):
                        run.execute(root, checkpoints, args.cpu)
                else:
                    # The matched 10% grid run already supplies validation F1 for r8 query+value.
                    Run(model, 0.1, 42, lr).read(root, args.cpu)
                    for run in ablation_runs(model, lr):
                        run.execute(root / "ablation", checkpoints, args.cpu)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
