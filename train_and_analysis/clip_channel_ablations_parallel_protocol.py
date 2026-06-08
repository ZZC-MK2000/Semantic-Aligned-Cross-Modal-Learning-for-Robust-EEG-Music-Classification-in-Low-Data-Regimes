import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd


def _read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return {}


def _cfg_value_equal(a, b) -> bool:
    if isinstance(a, float) or isinstance(b, float):
        try:
            return abs(float(a) - float(b)) < 1e-12
        except (TypeError, ValueError):
            return False
    return a == b


def _cfg_matches(cached_cfg: dict, expected_cfg: dict) -> bool:
    if not cached_cfg:
        return False
    for k, v in expected_cfg.items():
        if k not in cached_cfg:
            return False
        if not _cfg_value_equal(cached_cfg.get(k), v):
            return False
    return True


def _build_run_config(task: dict) -> dict:
    return {
        "protocol": str(task["protocol"]),
        "processed_data_dir": str(task["processed_data_dir"]),
        "image_root": str(task["image_root"]),
        "force_channels": int(task["force_channels"]),
        "trigger_channel_index": int(task["trigger_channel_index"]),
        "pretrain_epochs": int(task["pretrain_epochs"]),
        "finetune_epochs": int(task["finetune_epochs"]),
        "pretrain_patience": int(task["pretrain_patience"]),
        "finetune_patience": int(task["finetune_patience"]),
        "batch_size": int(task["batch_size"]),
        "pretrain_lr": float(task["pretrain_lr"]),
        "finetune_lr": float(task["finetune_lr"]),
        "weight_decay": float(task["weight_decay"]),
        "image_backbone": str(task["image_backbone"]),
        "freeze_image_stages": int(task["freeze_image_stages"]),
        "seed": int(task["seed"]),
        "no_train_augment": bool(task["no_train_augment"]),
        "eeg_only_image": bool(task["eeg_only_image"]),
        "experiment": str(task["experiment"]),
        "tag": str(task["tag"]),
    }


def _build_cmd(task: dict) -> list[str]:
    cmd = [
        sys.executable,
        "-m",
        "clip_eeg_image_project.src.run_pipeline",
        "--processed-data-dir",
        str(task["processed_data_dir"]),
        "--image-root",
        str(task["image_root"]),
        "--train-output-dir",
        str(task["run_dir"]),
        "--force-channels",
        str(int(task["force_channels"])),
        "--trigger-channel-index",
        str(int(task["trigger_channel_index"])),
        "--pretrain-epochs",
        str(int(task["pretrain_epochs"])),
        "--finetune-epochs",
        str(int(task["finetune_epochs"])),
        "--pretrain-patience",
        str(int(task["pretrain_patience"])),
        "--finetune-patience",
        str(int(task["finetune_patience"])),
        "--batch-size",
        str(int(task["batch_size"])),
        "--pretrain-lr",
        str(task["pretrain_lr"]),
        "--finetune-lr",
        str(task["finetune_lr"]),
        "--weight-decay",
        str(task["weight_decay"]),
        "--image-backbone",
        str(task["image_backbone"]),
        "--freeze-image-stages",
        str(int(task["freeze_image_stages"])),
        "--seed",
        str(int(task["seed"])),
    ]
    if bool(task.get("eeg_only_image", True)):
        cmd.append("--eeg-only-image")
    if bool(task.get("no_train_augment", True)):
        cmd.append("--no-train-augment")
    return cmd


def _task_to_row(task: dict, source: str, metrics: dict, return_code: int, elapsed: float) -> dict:
    return {
        "experiment": str(task["experiment"]),
        "tag": str(task["tag"]),
        "seed": int(task["seed"]),
        "protocol": str(task["protocol"]),
        "run_dir": str(task["run_dir"]),
        "source": str(source),
        "return_code": int(return_code),
        "elapsed_sec": float(elapsed),
        "force_channels": int(task["force_channels"]),
        "trigger_channel_index": int(task["trigger_channel_index"]),
        "channels_kept": int(task["force_channels"] - 1),
        "best_val_acc": metrics.get("best_val_acc"),
        "test_acc": metrics.get("test_acc"),
        "best_val_clip": metrics.get("best_val_clip"),
        "best_epoch_pretrain": metrics.get("best_epoch_pretrain"),
        "best_epoch_finetune": metrics.get("best_epoch_finetune"),
        "pretrain_epochs": int(task["pretrain_epochs"]),
        "finetune_epochs": int(task["finetune_epochs"]),
        "pretrain_patience": int(task["pretrain_patience"]),
        "finetune_patience": int(task["finetune_patience"]),
        "batch_size": int(task["batch_size"]),
        "pretrain_lr": float(task["pretrain_lr"]),
        "finetune_lr": float(task["finetune_lr"]),
        "weight_decay": float(task["weight_decay"]),
        "image_backbone": str(task["image_backbone"]),
        "freeze_image_stages": int(task["freeze_image_stages"]),
        "image_root": Path(str(task["image_root"])).name,
        "mask_channel_idx": int(task["trigger_channel_index"]),
    }


def _run_task(task: dict) -> dict:
    run_dir = Path(task["run_dir"])
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "metrics.json"
    cfg_path = run_dir / "run_config_channel_ablations.json"

    expected_cfg = _build_run_config(task)
    cached_metrics = _read_json(metrics_path)
    cached_cfg = _read_json(cfg_path)

    if cached_metrics and _cfg_matches(cached_cfg.get("config", {}), expected_cfg):
        elapsed = cached_cfg.get("elapsed_sec", float("nan"))
        return_code = int(cached_cfg.get("return_code", 0))
        return _task_to_row(task, "cached", cached_metrics, return_code, float(elapsed))

    cmd = _build_cmd(task)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(task["project_root"])

    t0 = time.time()
    proc = subprocess.run(
        cmd,
        cwd=str(task["project_root"]),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    elapsed = time.time() - t0

    (run_dir / "stdout.log").write_text(proc.stdout or "", encoding="utf-8")
    (run_dir / "stderr.log").write_text(proc.stderr or "", encoding="utf-8")

    fresh_metrics = _read_json(metrics_path)
    cfg_path.write_text(
        json.dumps(
            {
                "config": expected_cfg,
                "elapsed_sec": float(elapsed),
                "return_code": int(proc.returncode),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    source = "fresh_run" if int(proc.returncode) == 0 else f"fresh_run_rc_{int(proc.returncode)}"
    return _task_to_row(task, source, fresh_metrics, int(proc.returncode), float(elapsed))


def _build_tasks(args: argparse.Namespace) -> list[dict]:
    tasks: list[dict] = []

    run_root = Path(args.run_root)
    for ch in range(int(args.force_channels)):
        tag = f"exp1_single_ch{int(ch):03d}"
        tasks.append(
            {
                "experiment": "exp1_single_channel",
                "tag": tag,
                "project_root": str(args.project_root),
                "protocol": str(args.protocol),
                "processed_data_dir": str(args.processed_data_dir),
                "image_root": str(args.image_root),
                "run_dir": str(run_root / f"train_{tag}_18_1_1"),
                "seed": int(args.seed),
                "force_channels": int(args.force_channels),
                "trigger_channel_index": int(ch),
                "pretrain_epochs": int(args.pretrain_epochs),
                "finetune_epochs": int(args.finetune_epochs),
                "pretrain_patience": int(args.pretrain_patience),
                "finetune_patience": int(args.finetune_patience),
                "batch_size": int(args.batch_size),
                "pretrain_lr": float(args.pretrain_lr),
                "finetune_lr": float(args.finetune_lr),
                "weight_decay": float(args.weight_decay),
                "image_backbone": str(args.image_backbone),
                "freeze_image_stages": int(args.freeze_image_stages),
                "no_train_augment": bool(args.no_train_augment),
                "eeg_only_image": bool(args.eeg_only_image),
            }
        )

    for fc in args.channels_kept:
        fc_int = int(fc)
        tag = f"exp2_keep_{fc_int}"
        tasks.append(
            {
                "experiment": "exp2_channels_kept",
                "tag": tag,
                "project_root": str(args.project_root),
                "protocol": str(args.protocol),
                "processed_data_dir": str(args.processed_data_dir),
                "image_root": str(args.image_root),
                "run_dir": str(run_root / f"train_{tag}_18_1_1"),
                "seed": int(args.seed),
                "force_channels": fc_int,
                "trigger_channel_index": -1,
                "pretrain_epochs": int(args.pretrain_epochs),
                "finetune_epochs": int(args.finetune_epochs),
                "pretrain_patience": int(args.pretrain_patience),
                "finetune_patience": int(args.finetune_patience),
                "batch_size": int(args.batch_size),
                "pretrain_lr": float(args.pretrain_lr),
                "finetune_lr": float(args.finetune_lr),
                "weight_decay": float(args.weight_decay),
                "image_backbone": str(args.image_backbone),
                "freeze_image_stages": int(args.freeze_image_stages),
                "no_train_augment": bool(args.no_train_augment),
                "eeg_only_image": bool(args.eeg_only_image),
            }
        )

    return tasks


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run channel ablations (exp1+exp2) in parallel under fixed protocol")
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--processed-data-dir", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--protocol", type=str, default="subject_protocol_18_1_1")

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force-channels", type=int, default=128)
    parser.add_argument("--channels-kept", nargs="+", type=int, default=[32, 64, 96, 128])

    parser.add_argument("--pretrain-epochs", type=int, default=20)
    parser.add_argument("--finetune-epochs", type=int, default=40)
    parser.add_argument("--pretrain-patience", type=int, default=10)
    parser.add_argument("--finetune-patience", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--pretrain-lr", type=float, default=2e-4)
    parser.add_argument("--finetune-lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--image-backbone", type=str, default="resnet18")
    parser.add_argument("--freeze-image-stages", type=int, default=0)

    parser.add_argument("--no-train-augment", action="store_true")
    parser.add_argument("--eeg-only-image", action="store_true")
    parser.add_argument("--max-workers", type=int, default=max(1, min(8, (os.cpu_count() or 8))))
    return parser.parse_args()


def main() -> None:
    args = _parse_args()

    args.project_root = args.project_root.resolve()
    args.processed_data_dir = args.processed_data_dir.resolve()
    args.image_root = args.image_root.resolve()
    args.run_root = args.run_root.resolve()
    args.report_dir = args.report_dir.resolve()

    args.run_root.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)

    tasks = _build_tasks(args)
    print(f"protocol={args.protocol}")
    print(f"processed_data_dir={args.processed_data_dir}")
    print(f"image_root={args.image_root}")
    print(f"tasks={len(tasks)} workers={int(args.max_workers)}")

    rows: list[dict] = []
    progress_interval = max(1, len(tasks) // 20)

    with ProcessPoolExecutor(max_workers=int(args.max_workers)) as pool:
        futures = {pool.submit(_run_task, task): task for task in tasks}
        completed = 0
        for fut in as_completed(futures):
            task = futures[fut]
            try:
                rows.append(fut.result())
            except (RuntimeError, OSError, ValueError, subprocess.SubprocessError) as ex:
                rows.append(
                    {
                        "experiment": str(task["experiment"]),
                        "tag": str(task["tag"]),
                        "seed": int(task["seed"]),
                        "protocol": str(task["protocol"]),
                        "run_dir": str(task["run_dir"]),
                        "source": f"executor_error:{type(ex).__name__}",
                        "return_code": -1,
                        "elapsed_sec": float("nan"),
                        "force_channels": int(task["force_channels"]),
                        "trigger_channel_index": int(task["trigger_channel_index"]),
                        "channels_kept": int(task["force_channels"] - 1),
                        "best_val_acc": float("nan"),
                        "test_acc": float("nan"),
                        "best_val_clip": float("nan"),
                        "best_epoch_pretrain": float("nan"),
                        "best_epoch_finetune": float("nan"),
                        "pretrain_epochs": int(task["pretrain_epochs"]),
                        "finetune_epochs": int(task["finetune_epochs"]),
                        "pretrain_patience": int(task["pretrain_patience"]),
                        "finetune_patience": int(task["finetune_patience"]),
                        "batch_size": int(task["batch_size"]),
                        "pretrain_lr": float(task["pretrain_lr"]),
                        "finetune_lr": float(task["finetune_lr"]),
                        "weight_decay": float(task["weight_decay"]),
                        "image_backbone": str(task["image_backbone"]),
                        "freeze_image_stages": int(task["freeze_image_stages"]),
                        "image_root": Path(str(task["image_root"])).name,
                        "mask_channel_idx": int(task["trigger_channel_index"]),
                    }
                )
            completed += 1
            if completed % progress_interval == 0 or completed == len(tasks):
                print(f"completed {completed}/{len(tasks)}")

    run_df = pd.DataFrame(rows)
    for col in [
        "best_val_acc",
        "test_acc",
        "best_val_clip",
        "elapsed_sec",
        "mask_channel_idx",
        "channels_kept",
        "return_code",
    ]:
        if col in run_df.columns:
            run_df[col] = pd.to_numeric(run_df[col], errors="coerce")

    exp1_df = run_df[run_df["experiment"] == "exp1_single_channel"].copy()
    exp2_df = run_df[run_df["experiment"] == "exp2_channels_kept"].copy()

    # exp1 summary: equivalent columns used by notebook plotting cells.
    single_full_df = (
        exp1_df.groupby("mask_channel_idx", as_index=False)
        .agg(
            n_runs=("test_acc", "count"),
            test_delta_mean=("test_acc", "mean"),
            test_delta_std=("test_acc", "std"),
            masked_test_acc_mean=("test_acc", "mean"),
            best_val_acc_mean=("best_val_acc", "mean"),
            best_val_clip_mean=("best_val_clip", "mean"),
            mean_elapsed_sec=("elapsed_sec", "mean"),
        )
        .sort_values("test_delta_mean", ascending=False)
        .reset_index(drop=True)
    )
    if not single_full_df.empty:
        single_full_df["channel"] = single_full_df["mask_channel_idx"].astype(int).apply(lambda x: f"ch_{x:03d}")

    single_top10_df = single_full_df.head(10).copy()

    # exp2 summary.
    exp2_run_df = exp2_df.copy()
    keep_summary_df = (
        exp2_run_df.groupby("channels_kept", as_index=False)
        .agg(
            n_runs=("test_acc", "count"),
            mean_test_acc=("test_acc", "mean"),
            std_test_acc=("test_acc", "std"),
            mean_best_val_acc=("best_val_acc", "mean"),
            mean_elapsed_sec=("elapsed_sec", "mean"),
            mean_finetune_epochs=("finetune_epochs", "mean"),
        )
        .sort_values("channels_kept")
        .reset_index(drop=True)
    )

    run_df.to_csv(args.report_dir / "clip_channel_ablation_parallel_runs.csv", index=False, encoding="utf-8-sig")
    single_full_df.to_csv(args.report_dir / "clip_channel_ablation_report.csv", index=False, encoding="utf-8-sig")
    single_top10_df.to_csv(args.report_dir / "clip_channel_ablation_top10.csv", index=False, encoding="utf-8-sig")
    exp2_run_df.to_csv(args.report_dir / "clip_channel_keep_ablation_runs.csv", index=False, encoding="utf-8-sig")
    keep_summary_df.to_csv(args.report_dir / "clip_channel_keep_ablation_summary.csv", index=False, encoding="utf-8-sig")

    print(f"saved: {args.report_dir / 'clip_channel_ablation_parallel_runs.csv'}")
    print(f"saved: {args.report_dir / 'clip_channel_ablation_report.csv'}")
    print(f"saved: {args.report_dir / 'clip_channel_ablation_top10.csv'}")
    print(f"saved: {args.report_dir / 'clip_channel_keep_ablation_runs.csv'}")
    print(f"saved: {args.report_dir / 'clip_channel_keep_ablation_summary.csv'}")


if __name__ == "__main__":
    main()
