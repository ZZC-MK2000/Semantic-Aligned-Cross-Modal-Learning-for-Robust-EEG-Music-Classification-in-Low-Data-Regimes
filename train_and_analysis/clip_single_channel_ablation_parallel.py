import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd


def read_metrics_json(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _has_valid_metrics(metrics_path: Path) -> bool:
    if not metrics_path.exists():
        return False
    m = read_metrics_json(metrics_path)
    return isinstance(m, dict) and (m.get("test_acc") is not None)


def _metrics_to_row(kind: str, seed: int, force_channels: int, metrics_path: Path, mask_channel_idx: int = -1) -> dict:
    m = read_metrics_json(metrics_path)
    if kind == "baseline":
        tag = f"channel_ablation_baseline_full_s{int(seed)}"
        channels_kept = int(force_channels)
    else:
        tag = f"channel_ablation_single_ch{int(mask_channel_idx):03d}_s{int(seed)}"
        channels_kept = int(force_channels - 1)

    return {
        "tag": tag,
        "seed": int(seed),
        "kind": kind,
        "mask_channel_idx": int(mask_channel_idx),
        "channels_kept": channels_kept,
        "best_val_acc": m.get("best_val_acc"),
        "test_acc": m.get("test_acc"),
        "best_val_clip": m.get("best_val_clip"),
        "elapsed_sec": float(m.get("elapsed_sec", float("nan"))),
        "return_code": 0,
        "source": "existing_metrics",
    }


def _build_task(
    kind: str,
    project_root: Path,
    image_root: Path,
    seed: int,
    force_channels: int,
    pretrain_epochs: int,
    finetune_epochs: int,
    image_backbone: str,
    freeze_stages: int,
    mask_channel_idx: int = -1,
) -> dict:
    task = {
        "kind": kind,
        "seed": int(seed),
        "project_root": str(project_root),
        "force_channels": int(force_channels),
        "pretrain_epochs": int(pretrain_epochs),
        "finetune_epochs": int(finetune_epochs),
        "image_backbone": str(image_backbone),
        "freeze_stages": int(freeze_stages),
        "image_root": str(image_root),
    }
    if kind != "baseline":
        task["mask_channel_idx"] = int(mask_channel_idx)
    return task


def scan_existing_results(clip_artifacts: Path, seeds: list[int], force_channels: int) -> tuple[list[dict], dict[int, set[int]], set[int]]:
    existing_rows: list[dict] = []
    done_channels: dict[int, set[int]] = {int(seed): set() for seed in seeds}
    done_baselines: set[int] = set()

    for seed in seeds:
        seed = int(seed)
        baseline_metrics = clip_artifacts / f"train_channel_ablation_baseline_full_s{seed}" / "metrics.json"
        if _has_valid_metrics(baseline_metrics):
            done_baselines.add(seed)
            existing_rows.append(_metrics_to_row("baseline", seed, force_channels, baseline_metrics, mask_channel_idx=-1))

        for ch in range(int(force_channels)):
            metrics_path = clip_artifacts / f"train_channel_ablation_single_ch{ch:03d}_s{seed}" / "metrics.json"
            if _has_valid_metrics(metrics_path):
                done_channels[seed].add(ch)
                existing_rows.append(_metrics_to_row("single_channel_mask", seed, force_channels, metrics_path, mask_channel_idx=ch))

    return existing_rows, done_channels, done_baselines


def run_single_task(task: dict) -> dict:
    project_root = Path(task["project_root"])
    clip_artifacts = project_root / "clip_eeg_image_project" / "artifacts"
    image_root = Path(task["image_root"])

    kind = task["kind"]
    seed = int(task["seed"])
    force_channels = int(task["force_channels"])
    pretrain_epochs = int(task["pretrain_epochs"])
    finetune_epochs = int(task["finetune_epochs"])
    image_backbone = str(task["image_backbone"])
    freeze_stages = int(task["freeze_stages"])

    if kind == "baseline":
        tag = f"channel_ablation_baseline_full_s{seed}"
        out_dir = clip_artifacts / f"train_{tag}"
        trigger_args = ["--no-drop-trigger-channel"]
        mask_channel_idx = -1
        channels_kept = force_channels
    else:
        mask_channel_idx = int(task["mask_channel_idx"])
        tag = f"channel_ablation_single_ch{mask_channel_idx:03d}_s{seed}"
        out_dir = clip_artifacts / f"train_{tag}"
        trigger_args = ["--trigger-channel-index", str(mask_channel_idx)]
        channels_kept = force_channels - 1

    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.json"
    stdout_log = out_dir / "train_stdout.log"
    stderr_log = out_dir / "train_stderr.log"

    if metrics_path.exists():
        m = read_metrics_json(metrics_path)
        return {
            "tag": tag,
            "seed": seed,
            "kind": kind,
            "mask_channel_idx": mask_channel_idx,
            "channels_kept": channels_kept,
            "best_val_acc": m.get("best_val_acc"),
            "test_acc": m.get("test_acc"),
            "best_val_clip": m.get("best_val_clip"),
            "elapsed_sec": float(m.get("elapsed_sec", float("nan"))),
            "return_code": 0,
            "source": "cached_metrics",
        }

    cmd = [
        sys.executable,
        "-m",
        "clip_eeg_image_project.src.run_pipeline",
        "--processed-data-dir",
        str(project_root / "processed_data"),
        "--image-root",
        str(image_root),
        "--train-output-dir",
        str(out_dir),
        "--force-channels",
        str(force_channels),
        *trigger_args,
        "--eeg-only-image",
        "--pretrain-epochs",
        str(pretrain_epochs),
        "--finetune-epochs",
        str(finetune_epochs),
        "--pretrain-patience",
        "2",
        "--finetune-patience",
        "3",
        "--batch-size",
        "64",
        "--pretrain-lr",
        "2e-4",
        "--finetune-lr",
        "2e-4",
        "--weight-decay",
        "1e-3",
        "--no-train-augment",
        "--finetune-clip-weight-start",
        "0.2",
        "--finetune-clip-weight-end",
        "0.0",
        "--image-backbone",
        image_backbone,
        "--freeze-image-stages",
        str(freeze_stages),
        "--seed",
        str(seed),
    ]

    env = os.environ.copy()
    env["PYTHONPATH"] = str(project_root)

    t0 = time.time()
    proc = subprocess.run(cmd, cwd=str(project_root), env=env, capture_output=True, text=True)
    elapsed = time.time() - t0

    try:
        stdout_log.write_text(proc.stdout or "", encoding="utf-8")
        stderr_log.write_text(proc.stderr or "", encoding="utf-8")
    except Exception:
        pass

    m = read_metrics_json(metrics_path)
    source = "fresh_run" if int(proc.returncode) == 0 else f"fresh_run_rc_{int(proc.returncode)}"
    return {
        "tag": tag,
        "seed": seed,
        "kind": kind,
        "mask_channel_idx": mask_channel_idx,
        "channels_kept": channels_kept,
        "best_val_acc": m.get("best_val_acc"),
        "test_acc": m.get("test_acc"),
        "best_val_clip": m.get("best_val_clip"),
        "elapsed_sec": float(elapsed),
        "return_code": int(proc.returncode),
        "source": source,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Parallel single-channel ablation with ProcessPoolExecutor")
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--force-channels", type=int, default=128)
    parser.add_argument("--pretrain-epochs", type=int, default=1)
    parser.add_argument("--finetune-epochs", type=int, default=20)
    parser.add_argument("--image-backbone", type=str, default="resnet18")
    parser.add_argument("--freeze-image-stages", type=int, default=2)
    parser.add_argument("--image-root", type=Path, default=None)
    parser.add_argument("--max-workers", type=int, default=max(1, min(4, (os.cpu_count() or 4))))
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    project_root = args.project_root.resolve()
    clip_artifacts = project_root / "clip_eeg_image_project" / "artifacts"
    report_dir = clip_artifacts / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)

    image_root = args.image_root.resolve() if args.image_root else (clip_artifacts / "images_time_resnet_short")

    run_csv = report_dir / "clip_single_channel_ablation_runs.csv"
    report_csv = report_dir / "clip_channel_ablation_report.csv"
    top10_csv = report_dir / "clip_channel_ablation_top10.csv"

    seeds = [int(s) for s in args.seeds]
    force_channels = int(args.force_channels)

    existing_rows, done_channels, done_baselines = scan_existing_results(clip_artifacts, seeds, force_channels)

    tasks = []
    for seed in seeds:
        if seed not in done_baselines:
            tasks.append(
                _build_task(
                    kind="baseline",
                    project_root=project_root,
                    image_root=image_root,
                    seed=seed,
                    force_channels=force_channels,
                    pretrain_epochs=int(args.pretrain_epochs),
                    finetune_epochs=int(args.finetune_epochs),
                    image_backbone=str(args.image_backbone),
                    freeze_stages=int(args.freeze_image_stages),
                )
            )

    for seed in seeds:
        missing = [ch for ch in range(force_channels) if ch not in done_channels.get(seed, set())]
        for ch in missing:
            tasks.append(
                _build_task(
                    kind="single_channel_mask",
                    project_root=project_root,
                    image_root=image_root,
                    seed=seed,
                    force_channels=force_channels,
                    pretrain_epochs=int(args.pretrain_epochs),
                    finetune_epochs=int(args.finetune_epochs),
                    image_backbone=str(args.image_backbone),
                    freeze_stages=int(args.freeze_image_stages),
                    mask_channel_idx=ch,
                )
            )

    print(f"project_root={project_root}")
    print(f"image_root={image_root}")
    print(f"existing_rows={len(existing_rows)}")
    for seed in seeds:
        done_count = len(done_channels.get(seed, set()))
        pending = [ch for ch in range(force_channels) if ch not in done_channels.get(seed, set())]
        if pending:
            print(f"seed={seed} completed_channels={done_count}/{force_channels} pending_from={min(pending)}")
        else:
            print(f"seed={seed} completed_channels={done_count}/{force_channels} pending_from=none")
    print(f"pending_tasks={len(tasks)} workers={args.max_workers}")

    rows = list(existing_rows)

    if not tasks:
        print("No pending tasks to run. All requested channels are already completed.")
    else:
        progress_interval = max(1, len(tasks) // 20)

        with ProcessPoolExecutor(max_workers=int(args.max_workers)) as pool:
            futures = {pool.submit(run_single_task, task): task for task in tasks}
            completed = 0
            for fut in as_completed(futures):
                task = futures[fut]
                try:
                    row = fut.result()
                except Exception as ex:
                    kind = task.get("kind", "single_channel_mask")
                    mask_idx = int(task.get("mask_channel_idx", -1 if kind == "baseline" else 0))
                    seed = int(task.get("seed", -1))
                    tag = (
                        f"channel_ablation_baseline_full_s{seed}"
                        if kind == "baseline"
                        else f"channel_ablation_single_ch{mask_idx:03d}_s{seed}"
                    )
                    row = {
                        "tag": tag,
                        "seed": seed,
                        "kind": kind,
                        "mask_channel_idx": mask_idx,
                        "channels_kept": int(force_channels if kind == "baseline" else force_channels - 1),
                        "best_val_acc": float("nan"),
                        "test_acc": float("nan"),
                        "best_val_clip": float("nan"),
                        "elapsed_sec": float("nan"),
                        "return_code": -1,
                        "source": f"executor_error:{type(ex).__name__}",
                    }
                rows.append(row)
                completed += 1
                if completed % progress_interval == 0 or completed == len(tasks):
                    print(f"completed {completed}/{len(tasks)}")

    run_df = pd.DataFrame(rows)
    for col in ["best_val_acc", "test_acc", "best_val_clip", "elapsed_sec"]:
        if col in run_df.columns:
            run_df[col] = pd.to_numeric(run_df[col], errors="coerce")
    run_df = run_df.sort_values(["kind", "mask_channel_idx", "seed"]).reset_index(drop=True)
    run_df.to_csv(run_csv, index=False, encoding="utf-8-sig")

    base = run_df[run_df["kind"] == "baseline"][["seed", "test_acc"]].rename(columns={"test_acc": "from_test_mean"})
    abl = run_df[run_df["kind"] == "single_channel_mask"].copy()
    rep = abl.merge(base, on="seed", how="left")
    rep["to_test_mean"] = rep["test_acc"]
    rep["test_delta"] = rep["from_test_mean"] - rep["to_test_mean"]
    rep["factor"] = "channel"
    rep["from"] = rep["mask_channel_idx"].apply(lambda x: f"ch_{int(x):03d}")
    rep["to"] = "masked"

    rep[["factor", "from", "to", "test_delta", "from_test_mean", "to_test_mean"]].to_csv(
        report_csv,
        index=False,
        encoding="utf-8-sig",
    )

    summary = (
        rep.groupby("mask_channel_idx", as_index=False)
        .agg(
            n_runs=("test_delta", "count"),
            test_delta_mean=("test_delta", "mean"),
            test_delta_std=("test_delta", "std"),
            masked_test_acc_mean=("to_test_mean", "mean"),
            baseline_test_acc_mean=("from_test_mean", "mean"),
        )
        .sort_values("test_delta_mean", ascending=False)
        .reset_index(drop=True)
    )
    summary["channel"] = summary["mask_channel_idx"].apply(lambda x: f"ch_{int(x):03d}")

    top10 = summary.head(10).copy()
    top10.to_csv(top10_csv, index=False, encoding="utf-8-sig")

    print(f"saved_run_csv={run_csv}")
    print(f"saved_report_csv={report_csv}")
    print(f"saved_top10_csv={top10_csv}")
    print("top10_channels:")
    print(top10[["channel", "test_delta_mean", "test_delta_std", "n_runs"]])


if __name__ == "__main__":
    main()
