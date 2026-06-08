import argparse
import importlib.util
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Callable, Dict, List

import numpy as np
import pandas as pd
from PIL import Image

GRID_14 = np.array(
    [
        [-1, 0, -1, 13, -1],
        [1, 2, 3, 11, 12],
        [4, 5, -1, 10, 9],
        [-1, 6, 7, 8, -1],
        [-1, -1, -1, -1, -1],
    ],
    dtype=np.int64,
)


def _load_music_prompt_from_song_idx() -> Callable[[int], str]:
    project_root = Path(__file__).resolve().parents[2]
    module_path = project_root / "clip_eeg_image_project" / "src" / "song_metadata.py"
    if not module_path.exists():
        raise FileNotFoundError(f"song_metadata.py not found: {module_path}")

    spec = importlib.util.spec_from_file_location("song_metadata", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load module spec from: {module_path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    fn = getattr(module, "music_prompt_from_song_idx", None)
    if fn is None:
        raise AttributeError("music_prompt_from_song_idx not found in song_metadata.py")
    return fn


def _parse_song_index(label_value: str) -> int:
    m = re.search(r"(\d+)", str(label_value))
    if not m:
        return -1
    return int(m.group(1))


def _build_grid_for_channels(channels: int) -> np.ndarray:
    if channels == 14:
        return GRID_14
    if channels == 128:
        grid = np.arange(128, dtype=np.int64).reshape(8, 16)
        grid[1::2] = grid[1::2, ::-1]
        return grid

    side = int(np.ceil(np.sqrt(channels)))
    grid = np.full((side, side), fill_value=-1, dtype=np.int64)
    grid.flat[:channels] = np.arange(channels, dtype=np.int64)
    return grid


def _normalize(arr: np.ndarray) -> np.ndarray:
    lo = float(np.min(arr))
    hi = float(np.max(arr))
    if hi - lo < 1e-8:
        return np.zeros_like(arr, dtype=np.float32)
    return ((arr - lo) / (hi - lo)).astype(np.float32)


def _map_channel_values_to_grid(values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    out = np.zeros(grid.shape, dtype=np.float32)
    for r in range(grid.shape[0]):
        for c in range(grid.shape[1]):
            ch = int(grid[r, c])
            if ch >= 0:
                out[r, c] = float(values[ch])
    return out


def _extract_local_matrix(
    row: pd.Series,
    feature_cols: List[str],
    force_channels: int,
    drop_trigger_channel: bool,
    trigger_channel_index: int,
) -> np.ndarray:
    feat = row[feature_cols].to_numpy(dtype=np.float32)
    feature_dim = len(feature_cols)
    local_dim = 15 * int(force_channels)

    if local_dim <= feature_dim:
        local_vec = feat[:local_dim]
    else:
        inferred_channels = feature_dim // 15
        if inferred_channels <= 0:
            raise ValueError(
                f"feature dim={feature_dim} is too small to form even one 15-step EEG channel"
            )
        source_local_dim = 15 * int(inferred_channels)
        local_vec = np.zeros(local_dim, dtype=np.float32)
        local_vec[:source_local_dim] = feat[:source_local_dim]

    local = local_vec.reshape(15, int(force_channels))
    if drop_trigger_channel:
        drop_idx = int(trigger_channel_index)
        if drop_idx < 0:
            drop_idx = int(force_channels) + drop_idx
        if drop_idx < 0 or drop_idx >= int(force_channels):
            raise ValueError(
                f"trigger_channel_index={trigger_channel_index} out of range for channels={force_channels}"
            )
        local = np.delete(local, drop_idx, axis=1)

    return local


def _render_topo2d(local: np.ndarray, image_size: int) -> Image.Image:
    channels = int(local.shape[1])
    grid = _build_grid_for_channels(channels)

    red_vals = np.mean(np.abs(local[[0, 1, 2], :]), axis=0)
    green_vals = np.mean(np.abs(local[[3, 4, 5, 6, 7, 8], :]), axis=0)
    blue_vals = np.mean(np.abs(local[[9, 10, 11, 12, 13, 14], :]), axis=0)

    red = _normalize(_map_channel_values_to_grid(red_vals, grid))
    green = _normalize(_map_channel_values_to_grid(green_vals, grid))
    blue = _normalize(_map_channel_values_to_grid(blue_vals, grid))

    rgb = (np.stack([red, green, blue], axis=-1) * 255.0).astype(np.uint8)
    return Image.fromarray(rgb, mode="RGB").resize((image_size, image_size), Image.Resampling.BILINEAR)


def _render_timeseries(local: np.ndarray, image_size: int) -> Image.Image:
    seq = local.T
    seq = _normalize(seq)
    gray = (seq * 255.0).astype(np.uint8)
    return (
        Image.fromarray(gray, mode="L")
        .resize((image_size, image_size), Image.Resampling.BILINEAR)
        .convert("RGB")
    )


def _render_spectrogram(local: np.ndarray, image_size: int) -> Image.Image:
    seq = local.T
    spec = np.abs(np.fft.rfft(seq, axis=1)).astype(np.float32)
    spec = np.log1p(spec)
    spec = _normalize(spec)

    r = spec
    g = np.sqrt(spec)
    b = 1.0 - spec
    rgb = (np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)
    return Image.fromarray(rgb, mode="RGB").resize((image_size, image_size), Image.Resampling.BILINEAR)


def _load_split_index(processed_data_dir: Path) -> Dict[str, pd.DataFrame]:
    out: Dict[str, pd.DataFrame] = {}
    for split in ["train", "val", "test"]:
        p = processed_data_dir / f"{split}_features.csv"
        if not p.exists():
            raise FileNotFoundError(p)
        df = pd.read_csv(p, usecols=["subject_id", "song_id", "window_id", "label"])
        df = df.copy()
        df["subject_id"] = df["subject_id"].astype(str)
        df["song_id"] = df["song_id"].astype(str)
        df["label"] = df["label"].astype(str)
        df["window_id"] = pd.to_numeric(df["window_id"], errors="coerce").fillna(-1).astype(int)
        out[split] = df.drop_duplicates(subset=["subject_id", "song_id", "window_id", "label"]).reset_index(drop=True)
    return out


def _generate_nmedt_features(nmedt_dir: Path) -> pd.DataFrame:
    project_root = Path(__file__).resolve().parents[2]
    module_path = project_root / "data_processing" / "nmedt_mat_to_features.py"
    if not module_path.exists():
        raise FileNotFoundError(f"nmedt_mat_to_features.py not found: {module_path}")

    with tempfile.TemporaryDirectory(prefix="nmedt_variants_") as td:
        tmp_csv = Path(td) / "nmedt_features.csv"
        cmd = [
            sys.executable,
            str(module_path),
            "--input-dir",
            str(nmedt_dir),
            "--output-csv",
            str(tmp_csv),
            "--sfreq-default",
            "125.0",
            "--window-sec",
            "2.0",
            "--step-sec",
            "1.0",
            "--eeg-key",
            "",
            "--min-samples",
            "1024",
            "--max-channels",
            "256",
        ]
        subprocess.run(cmd, cwd=str(project_root), check=True)
        df = pd.read_csv(tmp_csv)
    return df


def _save_variant_for_split(
    split_name: str,
    split_df: pd.DataFrame,
    output_root: Path,
    renderer: Callable[[np.ndarray, int], Image.Image],
    image_size: int,
    force_channels: int,
    drop_trigger_channel: bool,
    trigger_channel_index: int,
    build_music_prompt: Callable[[int], str],
) -> pd.DataFrame:
    feature_cols = [c for c in split_df.columns if c.startswith("f_")]
    if not feature_cols:
        raise ValueError("No f_ columns found in merged NMED-T features")

    split_dir = output_root / split_name
    split_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, str]] = []
    for i, row in split_df.reset_index(drop=True).iterrows():
        label_value = str(row["label"])
        song_idx = _parse_song_index(label_value)
        text_prompt = (
            build_music_prompt(song_idx)
            if song_idx > 0
            else "Unknown music piece with unavailable tempo and duration metadata."
        )

        local = _extract_local_matrix(
            row=row,
            feature_cols=feature_cols,
            force_channels=force_channels,
            drop_trigger_channel=drop_trigger_channel,
            trigger_channel_index=trigger_channel_index,
        )
        img = renderer(local, image_size)

        label_dir = split_dir / label_value
        label_dir.mkdir(parents=True, exist_ok=True)
        img_path = label_dir / f"sample_{i:06d}.png"
        img.save(img_path)

        rows.append(
            {
                "split": split_name,
                "image_path": str(img_path),
                "label": label_value,
                "text_prompt": text_prompt,
            }
        )

    return pd.DataFrame(rows)


def _build_variant_manifest(
    full_features: pd.DataFrame,
    split_index: Dict[str, pd.DataFrame],
    output_root: Path,
    renderer: Callable[[np.ndarray, int], Image.Image],
    image_size: int,
    force_channels: int,
    drop_trigger_channel: bool,
    trigger_channel_index: int,
    build_music_prompt: Callable[[int], str],
) -> Path:
    work = full_features.copy()
    work["subject_id"] = work["subject_id"].astype(str)
    work["song_id"] = work["song_id"].astype(str)
    work["label"] = work["label"].astype(str)
    work["window_id"] = pd.to_numeric(work["window_id"], errors="coerce").fillna(-1).astype(int)

    manifests: List[pd.DataFrame] = []
    for split in ["train", "val", "test"]:
        key_df = split_index[split]
        merged = work.merge(
            key_df,
            on=["subject_id", "song_id", "window_id", "label"],
            how="inner",
        )
        if merged.empty:
            raise RuntimeError(f"No rows matched for split={split}; check NMED-T and split mapping")
        manifests.append(
            _save_variant_for_split(
                split_name=split,
                split_df=merged,
                output_root=output_root,
                renderer=renderer,
                image_size=image_size,
                force_channels=force_channels,
                drop_trigger_channel=drop_trigger_channel,
                trigger_channel_index=trigger_channel_index,
                build_music_prompt=build_music_prompt,
            )
        )

    merged_manifest = pd.concat(manifests, ignore_index=True)
    output_root.mkdir(parents=True, exist_ok=True)
    manifest_path = output_root / "manifest.csv"
    merged_manifest.to_csv(manifest_path, index=False, encoding="utf-8-sig")
    return manifest_path


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[2]
    artifacts = project_root / "clip_eeg_image_project" / "artifacts"

    parser = argparse.ArgumentParser(
        description="Prepare multi-type image inputs for CLIP EEG experiments"
    )
    parser.add_argument("--nmedt-dir", type=Path, default=project_root / "NMED-T")
    parser.add_argument(
        "--processed-data-dir",
        type=Path,
        default=artifacts / "protocol_18_1_1_shared" / "seed_42",
    )
    parser.add_argument(
        "--raw-semantic-dir",
        type=Path,
        default=artifacts / "images_semantic_full_noleak_18_1_1",
        help="Already-existing raw semantic image directory; reused only, not regenerated.",
    )
    parser.add_argument(
        "--topo-output-root",
        type=Path,
        default=artifacts / "images_input_topo2d_18_1_1",
    )
    parser.add_argument(
        "--timeseries-output-root",
        type=Path,
        default=artifacts / "images_input_timeseries_18_1_1",
    )
    parser.add_argument(
        "--spectrogram-output-root",
        type=Path,
        default=artifacts / "images_input_spectrogram_18_1_1",
    )

    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--force-channels", type=int, default=128)
    parser.add_argument("--trigger-channel-index", type=int, default=-1)
    parser.add_argument("--no-drop-trigger-channel", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    nmedt_dir = args.nmedt_dir.resolve()
    processed_data_dir = args.processed_data_dir.resolve()
    raw_semantic_dir = args.raw_semantic_dir.resolve()
    topo_output_root = args.topo_output_root.resolve()
    timeseries_output_root = args.timeseries_output_root.resolve()
    spectrogram_output_root = args.spectrogram_output_root.resolve()

    raw_manifest = raw_semantic_dir / "manifest.csv"
    if not raw_manifest.exists():
        raise FileNotFoundError(f"Raw semantic manifest not found: {raw_manifest}")

    split_index = _load_split_index(processed_data_dir)
    nmedt_features = _generate_nmedt_features(nmedt_dir)
    build_music_prompt = _load_music_prompt_from_song_idx()

    drop_trigger_channel = not bool(args.no_drop_trigger_channel)

    topo_manifest = _build_variant_manifest(
        full_features=nmedt_features,
        split_index=split_index,
        output_root=topo_output_root,
        renderer=_render_topo2d,
        image_size=int(args.image_size),
        force_channels=int(args.force_channels),
        drop_trigger_channel=drop_trigger_channel,
        trigger_channel_index=int(args.trigger_channel_index),
        build_music_prompt=build_music_prompt,
    )

    timeseries_manifest = _build_variant_manifest(
        full_features=nmedt_features,
        split_index=split_index,
        output_root=timeseries_output_root,
        renderer=_render_timeseries,
        image_size=int(args.image_size),
        force_channels=int(args.force_channels),
        drop_trigger_channel=drop_trigger_channel,
        trigger_channel_index=int(args.trigger_channel_index),
        build_music_prompt=build_music_prompt,
    )

    spectrogram_manifest = _build_variant_manifest(
        full_features=nmedt_features,
        split_index=split_index,
        output_root=spectrogram_output_root,
        renderer=_render_spectrogram,
        image_size=int(args.image_size),
        force_channels=int(args.force_channels),
        drop_trigger_channel=drop_trigger_channel,
        trigger_channel_index=int(args.trigger_channel_index),
        build_music_prompt=build_music_prompt,
    )

    summary = {
        "raw_semantic": str(raw_semantic_dir),
        "topo2d": str(topo_output_root),
        "timeseries": str(timeseries_output_root),
        "spectrogram": str(spectrogram_output_root),
        "manifests": {
            "raw_semantic": str(raw_manifest),
            "topo2d": str(topo_manifest),
            "timeseries": str(timeseries_manifest),
            "spectrogram": str(spectrogram_manifest),
        },
        "text_prompt_mode": "semantic_metadata_default",
    }

    summary_path = raw_semantic_dir.parent / "input_image_variants_18_1_1.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"raw_semantic_manifest={raw_manifest}")
    print(f"topo2d_manifest={topo_manifest}")
    print(f"timeseries_manifest={timeseries_manifest}")
    print(f"spectrogram_manifest={spectrogram_manifest}")
    print(f"summary_json={summary_path}")


if __name__ == "__main__":
    main()
