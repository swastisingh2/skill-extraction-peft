import json
import os
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.run_lora import FRACTIONS, RATES, ROOT, SEEDS, SUBSETS, Run, ablation_runs, grid_runs, winning_rate


def record(run, directory, f1=0.3):
    score = dict.fromkeys(("precision", "recall", "f1", "skill_f1", "knowledge_f1"), f1)
    directory.mkdir(exist_ok=True, parents=True)
    result = {
        "model": run.model, "strategy": "lora", "run_name": run.name,
        "fraction": run.fraction, "seed": run.seed, "lr": run.lr,
        "val": score, "test": None if run.dev_only else score,
        "args": {**run.train_args(), "cpu": False},
        "train_sentences": len(SUBSETS[f"seed{run.seed}"][str(run.fraction)]),
        "epochs_run": 4, "train_time_sec": 100,
        "device": "test", "total_params": 100, "trainable_params": 10, "trainable_pct": 10.,
    }
    path = directory / (run.name + ".json")
    path.write_text(json.dumps(result))
    return path


class GridTests(unittest.TestCase):
    def test_slurm_array_maps_to_individual_cli_configs(self):
        def task_args(stage, offset):
            command = ["bash", str(ROOT / "scripts/slurm_lora.sh"), stage, "--print-task"]
            env = dict(os.environ, SLURM_ARRAY_TASK_ID=str(offset))
            out = subprocess.check_output(command, cwd=ROOT, env=env, text=True)
            return shlex.split(out.strip())

        for offset, (model, rate) in enumerate((m, r) for m in ("bert", "jobbert") for r in RATES):
            stage, _, backbone, _, lr = task_args("sweep", offset)
            self.assertEqual((stage, backbone, float(lr)), ("sweep", model, rate))
        for offset, run in enumerate(r for m in ("bert", "jobbert") for r in grid_runs(m, RATES[0])):
            args = task_args("grid", offset)
            self.assertEqual(args, ["grid", "--model", run.model, "--seed", str(run.seed),
                                    "--fraction", str(run.fraction)])
        for offset, model in enumerate(("bert", "jobbert")):
            self.assertEqual(task_args("ablation", offset), ["ablation", "--model", model])
        with self.assertRaises(subprocess.CalledProcessError):
            task_args("grid", 24)

    def test_cli_can_resume_one_sweep_or_grid_item_without_other_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for lr in RATES:
                record(Run("bert", 1.0, 42, lr, dev_only=True), root / "lr_sweep")
            record(Run("bert", 0.5, 44, RATES[0]), root)
            base = [sys.executable, str(ROOT / "scripts/run_lora.py")]
            for opts in (["sweep", "--sweep-lr", "1e-4"], ["grid", "--fraction", "0.5", "--seed", "44"]):
                result = subprocess.run(base + opts + ["--model", "bert", "--results-dir", str(root),
                                        "--ckpt-dir", str(root / "ckpts")], text=True, capture_output=True, check=True)
                self.assertEqual(result.stdout.count("Reusing"), 1)

    def test_selects_separate_lr_by_dev_f1_and_resolves_ties_by_smaller_lr(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "lr_sweep"
            for model, scores in (("bert", [.1, .3, .2]), ("jobbert", [.4, .4, .1])):
                for lr, val_f1 in zip(RATES, scores):
                    record(Run(model, 1.0, 42, lr, dev_only=True), folder, val_f1)
            self.assertEqual(winning_rate(Path(tmp), "bert"), 3e-4)
            self.assertEqual(winning_rate(Path(tmp), "jobbert"), 1e-4)

    def test_mismatched_protocol_and_incomplete_sweep_cannot_be_reused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = Run("bert", 1.0, 42, RATES[0], dev_only=True)
            path = record(run, root / "lr_sweep")
            with self.assertRaises(FileNotFoundError):
                winning_rate(root, "bert")
            row = json.loads(path.read_text())
            row["args"]["max_steps"] = 1
            path.write_text(json.dumps(row))
            with self.assertRaisesRegex(ValueError, "max_steps"):
                run.read(path.parent)

    def test_sweep_rejects_test_output_and_grid_rejects_missing_test_scores(self):
        with tempfile.TemporaryDirectory() as tmp:
            for dev_only in (True, False):
                run = Run("bert", 1.0, 42, RATES[0], dev_only=dev_only)
                path = record(run, Path(tmp))
                row = json.loads(path.read_text())
                row["test"] = row["val"] if dev_only else None
                path.write_text(json.dumps(row))
                with self.assertRaisesRegex(ValueError, "test"):
                    run.read(path.parent)

    def test_grid_covers_24_unique_configs_with_fixed_rank_and_targets(self):
        runs = [r for m in ("bert", "jobbert") for r in grid_runs(m, RATES[1])]
        self.assertEqual(len(set(runs)), 24)
        self.assertEqual({r.seed for r in runs}, set(SEEDS))
        self.assertEqual({r.fraction for r in runs}, set(FRACTIONS))
        self.assertTrue(all((r.rank, r.targets, r.dev_only) == (8, ("query", "value"), False) for r in runs))

    def test_final_summary_uses_selected_test_grid_and_dev_only_ablations(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for model in ("bert", "jobbert"):
                for lr in RATES:
                    record(Run(model, 1.0, 42, lr, dev_only=True), root / "lr_sweep")
                for run in grid_runs(model, RATES[0]):
                    record(run, root)
                for run in ablation_runs(model, RATES[0]):
                    record(run, root / "ablation", f1=.765)
            subprocess.run([sys.executable, str(ROOT / "scripts/summarize_results.py"),
                            "--strategy", "lora", "--results-dir", str(root)],
                           check=True, capture_output=True, text=True)
            text = (root / "summary.md").read_text()
            self.assertIn("| bert | 100 | 4800 | 3 | 30.0 ± 0.0", text)
            self.assertIn("Validation-only rank and target comparison", text)
            self.assertIn("76.5", text)
