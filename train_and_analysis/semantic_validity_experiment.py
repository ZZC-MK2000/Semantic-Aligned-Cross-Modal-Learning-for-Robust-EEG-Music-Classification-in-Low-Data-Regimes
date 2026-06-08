import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

import pandas as pd


def read_metrics_json(path: Path) -> Dict[str, float]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, TypeError):
        return {}


def _to_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _run_single(config: Dict[str, object], seed: int, args: argparse.Namespace) -> Dict[str, object]:
    project_root = args.project_root.resolve()
    artifacts_dir = project_root / "clip_eeg_image_project" / "artifacts"

    name = str(config["name"])
    text_prompt_mode = str(config["text_prompt_mode"])
    pretrain_epochs = int(config["pretrain_epochs"])

    image_root = args.image_root_base.resolve() / f"{name}_s{seed}"
    train_output_dir = artifacts_dir / f"train_semantic_validity_{name}_s{seed}"
    train_output_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = train_output_dir / "metrics.json"
    stdout_log = train_output_dir / "train_stdout.log"
    stderr_log = train_output_dir / "train_stderr.log"

    if metrics_path.exists() and not args.rerun:
        metrics = read_metrics_json(metrics_path)
        return {
            "config": name,
            "seed": int(seed),
            "text_prompt_mode": text_prompt_mode,
            "pretrain_epochs": pretrain_epochs,
            "best_val_acc": metrics.get("best_val_acc"),
            "test_acc": metrics.get("test_acc"),
            "best_val_clip": metrics.get("best_val_clip"),
            "best_epoch_pretrain": metrics.get("best_epoch_pretrain"),
            "best_epoch_finetune": metrics.get("best_epoch_finetune"),
            "elapsed_sec": metrics.get("elapsed_sec"),
            "return_code": 0,
            "source": "cached_metrics",
            "metrics_path": str(metrics_path),
        }

    cmd = [
        sys.executable,
        "-m",
        "clip_eeg_image_project.src.run_pipeline",
        "--processed-data-dir",
        str(args.processed_data_dir.resolve()),
        "--image-root",
        str(image_root),
        "--train-output-dir",
        str(train_output_dir),
        "--force-channels",
        str(int(args.force_channels)),
        "--trigger-channel-index",
        str(int(args.trigger_channel_index)),
        "--text-prompt-mode",
        text_prompt_mode,
        "--pretrain-epochs",
        str(pretrain_epochs),
        "--finetune-epochs",
        str(int(args.finetune_epochs)),
        "--pretrain-patience",
        str(int(args.pretrain_patience)),
        "--finetune-patience",
        str(int(args.finetune_patience)),
        "--batch-size",
        str(int(args.batch_size)),
        "--pretrain-lr",
        str(float(args.pretrain_lr)),
        "--finetune-lr",
        str(float(args.finetune_lr)),
        "--weight-decay",
        str(float(args.weight_decay)),
        "--image-backbone",
        str(args.image_backbone),
        "--freeze-image-stages",
        str(int(args.freeze_image_stages)),
        "--seed",
        str(int(seed)),
    ]

    if bool(args.eeg_only_image):
        cmd.append("--eeg-only-image")
    if bool(args.no_drop_trigger_channel):
        cmd.append("--no-drop-trigger-channel")
    if bool(args.no_freeze_text_encoder):
        cmd.append("--no-freeze-text-encoder")
    if bool(args.no_image_pretrained):
        cmd.append("--no-image-pretrained")
    if bool(args.use_weighted_sampler):
        cmd.append("--use-weighted-sampler")
    if bool(args.no_train_augment):
        cmd.append("--no-train-augment")

    env = os.environ.copy()
    env["PYTHONPATH"] = str(project_root)

    t0 = time.time()
    proc = subprocess.run(cmd, cwd=str(project_root), env=env, capture_output=True, text=True, check=False)
    elapsed = time.time() - t0

    try:
        stdout_log.write_text(proc.stdout or "", encoding="utf-8")
        stderr_log.write_text(proc.stderr or "", encoding="utf-8")
    except OSError:
        pass

    metrics = read_metrics_json(metrics_path)

    if isinstance(metrics, dict):
        metrics = dict(metrics)
        metrics["elapsed_sec"] = float(elapsed)
        try:
            metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
        except (OSError, TypeError):
            pass

    return {
        "config": name,
        "seed": int(seed),
        "text_prompt_mode": text_prompt_mode,
        "pretrain_epochs": pretrain_epochs,
        "best_val_acc": metrics.get("best_val_acc"),
        "test_acc": metrics.get("test_acc"),
        "best_val_clip": metrics.get("best_val_clip"),
        "best_epoch_pretrain": metrics.get("best_epoch_pretrain"),
        "best_epoch_finetune": metrics.get("best_epoch_finetune"),
        "elapsed_sec": float(elapsed),
        "return_code": int(proc.returncode),
        "source": "fresh_run",
        "metrics_path": str(metrics_path),
    }


def _build_configs(args: argparse.Namespace) -> List[Dict[str, object]]:
    return [
        {
            "name": "baseline_no_pretrain",
            "text_prompt_mode": "semantic",
            "pretrain_epochs": 0,
            "description": "project baseline without pretraining",
        },
        {
            "name": "semantic_text",
            "text_prompt_mode": "semantic",
            "pretrain_epochs": int(args.pretrain_epochs),
            "description": "full pipeline with semantic metadata text",
        },
        {
            "name": "gibberish_text",
            "text_prompt_mode": "gibberish",
            "pretrain_epochs": int(args.pretrain_epochs),
            "description": "full pipeline with meaningless gibberish text",
        },
    ]


def _safe_mean(df: pd.DataFrame, config: str, column: str) -> float:
    subset = df[df["config"] == config]
    if subset.empty:
        return float("nan")
    return float(pd.to_numeric(subset[column], errors="coerce").mean())


def _write_markdown_report(path: Path, runs_df: pd.DataFrame, summary_df: pd.DataFrame) -> None:
    sem_test = _safe_mean(runs_df, "semantic_text", "test_acc")
    gib_test = _safe_mean(runs_df, "gibberish_text", "test_acc")
    base_test = _safe_mean(runs_df, "baseline_no_pretrain", "test_acc")

    sem_vs_gib = sem_test - gib_test
    sem_vs_base = sem_test - base_test

    if pd.notna(sem_vs_gib) and pd.notna(sem_vs_base) and sem_vs_gib > 0 and sem_vs_base > 0:
        conclusion = "Under this setup, semantic text provides measurable gains over gibberish text and no-pretrain baseline."
    else:
        conclusion = "Under this setup, semantic gains are not consistently above both controls; further tuning or multi-seed runs are needed."

    lines: List[str] = []
    lines.append("# Semantic Validity Experiment Report")
    lines.append("")
    lines.append("## Setup")
    lines.append("- baseline_no_pretrain: pretrain disabled (project baseline)")
    lines.append("- semantic_text: normal semantic song metadata for text tower")
    lines.append("- gibberish_text: deterministic meaningless gibberish for text tower")
    lines.append("")
    lines.append("## Summary")
    lines.append(summary_df.to_csv(index=False))
    lines.append("")
    lines.append("## Mean test accuracy deltas")
    lines.append(f"- semantic_text - gibberish_text = {sem_vs_gib:.6f}")
    lines.append(f"- semantic_text - baseline_no_pretrain = {sem_vs_base:.6f}")
    lines.append("")
    lines.append("## Conclusion")
    lines.append(conclusion)
    lines.append("")
    lines.append("## Full runs")
    lines.append(runs_df.to_csv(index=False))

    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run semantic validity experiment: semantic text vs gibberish vs baseline")
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--processed-data-dir", type=Path, default=Path(__file__).resolve().parents[2] / "processed_data")
    parser.add_argument(
        "--image-root-base",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "artifacts" / "images_semantic_validity",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])

    parser.add_argument("--force-channels", type=int, default=128)
    parser.add_argument("--trigger-channel-index", type=int, default=-1)
    parser.add_argument("--no-drop-trigger-channel", action="store_true")
    parser.add_argument("--eeg-only-image", action="store_true")

    parser.add_argument("--pretrain-epochs", type=int, default=20)
    parser.add_argument("--finetune-epochs", type=int, default=40)
    parser.add_argument("--pretrain-patience", type=int, default=10)
    parser.add_argument("--finetune-patience", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--pretrain-lr", type=float, default=2e-4)
    parser.add_argument("--finetune-lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--image-backbone", type=str, default="resnet18", choices=["resnet18", "tinycnn"])
    parser.add_argument("--freeze-image-stages", type=int, default=0)

    parser.add_argument("--no-freeze-text-encoder", action="store_true")
    parser.add_argument("--no-image-pretrained", action="store_true")
    parser.add_argument("--use-weighted-sampler", action="store_true")
    parser.add_argument("--no-train-augment", action="store_true")

    parser.add_argument("--rerun", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    project_root = args.project_root.resolve()
    artifacts_dir = project_root / "clip_eeg_image_project" / "artifacts"
    report_dir = artifacts_dir / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)

    runs_csv = report_dir / "semantic_validity_runs.csv"
    summary_csv = report_dir / "semantic_validity_summary.csv"
    report_md = report_dir / "semantic_validity_report.md"

    rows: List[Dict[str, object]] = []
    configs = _build_configs(args)

    for seed in [int(s) for s in args.seeds]:
        for config in configs:
            print(f"running config={config['name']} seed={seed}")
            row = _run_single(config=config, seed=seed, args=args)
            rows.append(row)
            print(
                "done "
                f"config={row['config']} seed={row['seed']} "
                f"test_acc={row.get('test_acc')} return_code={row.get('return_code')} source={row.get('source')}"
            )

    runs_df = pd.DataFrame(rows)
    for col in ["best_val_acc", "test_acc", "best_val_clip", "elapsed_sec"]:
        if col in runs_df.columns:
            runs_df[col] = pd.to_numeric(runs_df[col], errors="coerce")

    runs_df = runs_df.sort_values(["config", "seed"]).reset_index(drop=True)
    runs_df.to_csv(runs_csv, index=False, encoding="utf-8-sig")

    summary_df = (
        runs_df.groupby("config", as_index=False)
        .agg(
            n_runs=("test_acc", "count"),
            test_acc_mean=("test_acc", "mean"),
            test_acc_std=("test_acc", "std"),
            best_val_acc_mean=("best_val_acc", "mean"),
            best_val_clip_mean=("best_val_clip", "mean"),
            elapsed_sec_mean=("elapsed_sec", "mean"),
        )
        .sort_values("config")
        .reset_index(drop=True)
    )
    summary_df.to_csv(summary_csv, index=False, encoding="utf-8-sig")

    _write_markdown_report(report_md, runs_df=runs_df, summary_df=summary_df)

    print(f"saved_runs_csv={runs_csv}")
    print(f"saved_summary_csv={summary_csv}")
    print(f"saved_report_md={report_md}")


if __name__ == "__main__":
    main()
