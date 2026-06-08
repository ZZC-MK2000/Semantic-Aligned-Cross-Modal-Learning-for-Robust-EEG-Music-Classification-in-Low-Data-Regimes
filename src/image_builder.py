import argparse
import re
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from .song_metadata import music_prompt_from_song_idx

# 14-channel approximate spatial layout on a 5x5 map.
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


def _build_grid_for_channels(channels: int) -> np.ndarray:
    if channels == 14:
        return GRID_14
    if channels == 128:
        # 128-channel fallback layout as 8x16 serpentine scan.
        grid = np.arange(128, dtype=np.int64).reshape(8, 16)
        grid[1::2] = grid[1::2, ::-1]
        return grid

    side = int(np.ceil(np.sqrt(channels)))
    grid = np.full((side, side), fill_value=-1, dtype=np.int64)
    grid.flat[:channels] = np.arange(channels, dtype=np.int64)
    return grid


def infer_channel_count(feature_dim: int) -> Optional[int]:
    # NMED-T features: 15 * channels + 15 global terms.
    if feature_dim <= 15:
        return None
    remainder = feature_dim - 15
    if remainder % 15 != 0:
        return None
    channels = remainder // 15
    return channels if channels > 0 else None


def _parse_song_index(label_value: str) -> Optional[int]:
    text = str(label_value)
    m = re.search(r"(\d+)", text)
    if not m:
        return None
    idx = int(m.group(1))
    if 1 <= idx <= 10:
        return idx
    return None


def _norm_2d(arr: np.ndarray) -> np.ndarray:
    lo = float(arr.min())
    hi = float(arr.max())
    if hi - lo < 1e-8:
        return np.zeros_like(arr)
    return (arr - lo) / (hi - lo)


def _map_channel_values_to_grid(values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    out = np.zeros(grid.shape, dtype=np.float32)
    for r in range(grid.shape[0]):
        for c in range(grid.shape[1]):
            ch = int(grid[r, c])
            if ch >= 0:
                out[r, c] = float(values[ch])
    return out


def _render_heatmap(local_features: np.ndarray, channels: int, out_size: int) -> Image.Image:
    # local_features layout: [15, channels]
    grid = _build_grid_for_channels(channels)

    # Three semantically different channel maps -> RGB image.
    # R: time-domain strength (mean/std/rms)
    # G: nonlinear+dynamics (skew/kurt/zcr/hjorth)
    # B: spectral group (entropy + 5 bands)
    red_vals = np.mean(np.abs(local_features[[0, 1, 2], :]), axis=0)
    green_vals = np.mean(np.abs(local_features[[3, 4, 5, 6, 7, 8], :]), axis=0)
    blue_vals = np.mean(np.abs(local_features[[9, 10, 11, 12, 13, 14], :]), axis=0)

    red = _norm_2d(_map_channel_values_to_grid(red_vals, grid))
    green = _norm_2d(_map_channel_values_to_grid(green_vals, grid))
    blue = _norm_2d(_map_channel_values_to_grid(blue_vals, grid))

    color = (np.stack([red, green, blue], axis=-1) * 255.0).astype(np.uint8)
    pil = Image.fromarray(color, mode="RGB")
    return pil.resize((out_size, out_size), resample=Image.Resampling.BILINEAR)


def _render_meta_panel(song_idx: Optional[int], panel_w: int, panel_h: int) -> Image.Image:
    panel = Image.new("RGB", (panel_w, panel_h), color=(20, 20, 20))
    draw = ImageDraw.Draw(panel)

    if song_idx is None:
        prompt = "Song metadata unavailable"
    else:
        prompt = music_prompt_from_song_idx(song_idx)

    lines = [
        "NMED-T music metadata",
        prompt,
    ]

    y = 10
    for text in lines:
        draw.multiline_text((10, y), text, fill=(230, 230, 230), spacing=4)
        y += 44
    return panel


def _gibberish_prompt(label_value: str, song_idx: Optional[int], row_idx: int) -> str:
    # Strict null text condition: fixed meaningless tokens for every sample.
    _ = (label_value, song_idx, row_idx)
    return "zxqv zxqv zxqv zxqv zxqv zxqv"


def _build_text_prompt(text_prompt_mode: str, label_value: str, song_idx: Optional[int], row_idx: int) -> str:
    mode = str(text_prompt_mode).strip().lower()
    if mode == "semantic":
        if song_idx is None:
            return "Unknown music piece with unavailable tempo and duration metadata."
        return music_prompt_from_song_idx(song_idx)
    if mode == "gibberish":
        return _gibberish_prompt(label_value=label_value, song_idx=song_idx, row_idx=row_idx)
    raise ValueError(f"Unsupported text_prompt_mode={text_prompt_mode}. Expected one of: semantic, gibberish")


def _render_meta_panel_with_prompt(prompt: str, panel_w: int, panel_h: int) -> Image.Image:
    panel = Image.new("RGB", (panel_w, panel_h), color=(20, 20, 20))
    draw = ImageDraw.Draw(panel)

    lines = [
        "NMED-T music metadata",
        prompt,
    ]

    y = 10
    for text in lines:
        draw.multiline_text((10, y), text, fill=(230, 230, 230), spacing=4)
        y += 44
    return panel


def build_image_dataset(
    input_csv: Path,
    split_name: str,
    output_root: Path,
    image_size: int = 224,
    force_channels: Optional[int] = None,
    drop_trigger_channel: bool = True,
    trigger_channel_index: int = -1,
    include_metadata_panel: bool = True,
    text_prompt_mode: str = "semantic",
    strict_no_label_leakage: bool = True,
) -> pd.DataFrame:
    df = pd.read_csv(input_csv)

    if "stim_trigger" in df.columns:
        raise ValueError(
            f"Leakage risk: found forbidden column 'stim_trigger' in {input_csv}. Remove this column before training."
        )

    if include_metadata_panel and strict_no_label_leakage:
        raise ValueError(
            "Leakage guard: metadata panel rendering is disabled by default because text in image can leak labels. "
            "Use --eeg-only-image (recommended) or explicitly pass --allow-unsafe-metadata-panel to override."
        )

    feature_cols = [c for c in df.columns if c.startswith("f_")]
    if not feature_cols:
        raise ValueError(f"No f_ features found in {input_csv}")

    feature_dim = len(feature_cols)
    inferred_channels = infer_channel_count(feature_dim)
    channels = inferred_channels
    if force_channels is not None:
        channels = force_channels
    if channels is None:
        raise ValueError(f"Cannot infer EEG channels from feature_dim={feature_dim}")

    local_dim = 15 * channels
    source_local_dim = 15 * (inferred_channels or 0)
    if local_dim > feature_dim and inferred_channels is None:
        raise ValueError(
            f"Configured channels={channels} requires at least {local_dim} local features, but got {feature_dim}."
        )
    split_dir = output_root / split_name
    split_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, str]] = []
    for i, row in df.iterrows():
        label_value = str(row["label"])
        song_idx = _parse_song_index(label_value)
        text_prompt = _build_text_prompt(
            text_prompt_mode=text_prompt_mode,
            label_value=label_value,
            song_idx=song_idx,
            row_idx=int(i),
        )

        feat = row[feature_cols].to_numpy(dtype=np.float32)

        if local_dim <= feature_dim:
            local_vec = feat[:local_dim]
        else:
            # Force target channel count by padding missing channels with zeros.
            # Example: inferred 125-channel local features padded to 128-channel layout.
            local_vec = np.zeros(local_dim, dtype=np.float32)
            usable = min(source_local_dim, feature_dim)
            local_vec[:usable] = feat[:usable]

        local = local_vec.reshape(15, channels)

        if drop_trigger_channel:
            drop_idx = int(trigger_channel_index)
            if drop_idx < 0:
                drop_idx = channels + drop_idx
            if drop_idx < 0 or drop_idx >= channels:
                raise ValueError(
                    f"trigger_channel_index={trigger_channel_index} is out of range for channels={channels}"
                )
            local = np.delete(local, drop_idx, axis=1)
            render_channels = channels - 1
        else:
            render_channels = channels

        if render_channels <= 0:
            raise ValueError("Invalid EEG channel count after trigger removal")

        heatmap = _render_heatmap(local, channels=render_channels, out_size=image_size)
        if include_metadata_panel:
            panel = _render_meta_panel_with_prompt(
                prompt=text_prompt,
                panel_w=image_size,
                panel_h=image_size,
            )
            canvas = Image.new("RGB", (image_size * 2, image_size), color=(0, 0, 0))
            canvas.paste(heatmap, (0, 0))
            canvas.paste(panel, (image_size, 0))
        else:
            canvas = heatmap

        label_dir = split_dir / label_value
        label_dir.mkdir(parents=True, exist_ok=True)
        img_name = f"sample_{i:06d}.png"
        img_path = label_dir / img_name
        canvas.save(img_path)

        rows.append(
            {
                "split": split_name,
                "image_path": str(img_path),
                "label": label_value,
                "text_prompt": text_prompt,
            }
        )

    return pd.DataFrame(rows)


def build_all_splits(
    processed_data_dir: Path,
    output_root: Path,
    image_size: int = 224,
    force_channels: Optional[int] = None,
    drop_trigger_channel: bool = True,
    trigger_channel_index: int = -1,
    include_metadata_panel: bool = True,
    text_prompt_mode: str = "semantic",
    strict_no_label_leakage: bool = True,
) -> Path:
    manifests = []
    for split in ["train", "val", "test"]:
        csv_path = processed_data_dir / f"{split}_features.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"Missing split file: {csv_path}")
        manifests.append(
            build_image_dataset(
                csv_path,
                split_name=split,
                output_root=output_root,
                image_size=image_size,
                force_channels=force_channels,
                drop_trigger_channel=drop_trigger_channel,
                trigger_channel_index=trigger_channel_index,
                include_metadata_panel=include_metadata_panel,
                text_prompt_mode=text_prompt_mode,
                strict_no_label_leakage=strict_no_label_leakage,
            )
        )

    merged = pd.concat(manifests, ignore_index=True)
    manifest_path = output_root / "manifest.csv"
    output_root.mkdir(parents=True, exist_ok=True)
    merged.to_csv(manifest_path, index=False, encoding="utf-8-sig")
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build EEG+music-metadata image dataset from NMED-T processed features")
    parser.add_argument("--processed-data-dir", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--force-channels", type=int, default=None)
    parser.add_argument("--drop-trigger-channel", action="store_true")
    parser.add_argument("--no-drop-trigger-channel", action="store_true")
    parser.add_argument("--trigger-channel-index", type=int, default=-1)
    parser.add_argument("--eeg-only-image", action="store_true")
    parser.add_argument("--allow-unsafe-metadata-panel", action="store_true")
    parser.add_argument("--text-prompt-mode", type=str, default="semantic", choices=["semantic", "gibberish"])
    args = parser.parse_args()

    if args.no_drop_trigger_channel:
        drop_trigger_channel = False
    elif args.drop_trigger_channel:
        drop_trigger_channel = True
    else:
        # Safe default: remove trigger/status channel because it can leak labels.
        drop_trigger_channel = True

    manifest_path = build_all_splits(
        processed_data_dir=args.processed_data_dir,
        output_root=args.output_root,
        image_size=args.image_size,
        force_channels=args.force_channels,
        drop_trigger_channel=drop_trigger_channel,
        trigger_channel_index=args.trigger_channel_index,
        include_metadata_panel=(not args.eeg_only_image),
        text_prompt_mode=args.text_prompt_mode,
        strict_no_label_leakage=(not args.allow_unsafe_metadata_panel),
    )
    print(f"Image dataset built: {manifest_path}")


if __name__ == "__main__":
    main()
