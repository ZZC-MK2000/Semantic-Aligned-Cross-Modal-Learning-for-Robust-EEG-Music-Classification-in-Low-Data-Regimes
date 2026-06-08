import argparse
from pathlib import Path

from .image_builder import build_all_splits
from .train_clip_eeg import train


def parse_args():
    parser = argparse.ArgumentParser(description="Build EEG+music images and train CLIP-like model")
    parser.add_argument(
        "--processed-data-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "processed_data",
    )
    parser.add_argument(
        "--image-root",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "artifacts" / "images",
    )
    parser.add_argument(
        "--train-output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "artifacts" / "train",
    )
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--force-channels", type=int, default=128)
    parser.add_argument("--drop-trigger-channel", action="store_true")
    parser.add_argument("--no-drop-trigger-channel", action="store_true")
    parser.add_argument("--trigger-channel-index", type=int, default=-1)
    parser.add_argument("--eeg-only-image", action="store_true")
    parser.add_argument("--allow-unsafe-metadata-panel", action="store_true")
    parser.add_argument("--text-prompt-mode", type=str, default="semantic", choices=["semantic", "gibberish"])
    parser.add_argument("--pretrain-epochs", type=int, default=30)
    parser.add_argument("--finetune-epochs", type=int, default=100)
    parser.add_argument("--pretrain-patience", type=int, default=10)
    parser.add_argument("--finetune-patience", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--pretrain-lr", type=float, default=2e-4)
    parser.add_argument("--finetune-lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--image-backbone", type=str, default="resnet18", choices=["resnet18", "tinycnn"])
    parser.add_argument("--freeze-image-stages", type=int, default=0)
    parser.add_argument("--proj-dim", type=int, default=256)
    parser.add_argument("--finetune-clip-weight", type=float, default=None)
    parser.add_argument("--finetune-clip-weight-start", type=float, default=0.2)
    parser.add_argument("--finetune-clip-weight-end", type=float, default=0.05)
    parser.add_argument("--no-freeze-text-encoder", action="store_true")
    parser.add_argument("--no-image-pretrained", action="store_true")
    parser.add_argument("--use-weighted-sampler", action="store_true")
    parser.add_argument("--no-train-augment", action="store_true")
    parser.add_argument("--augment-noise-std", type=float, default=0.03)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--force-rebuild-images",
        action="store_true",
        help="Rebuild images even when image_root/manifest.csv already exists.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.no_drop_trigger_channel:
        drop_trigger_channel = False
    elif args.drop_trigger_channel:
        drop_trigger_channel = True
    else:
        # Safe default for EEG: trigger/status channel is removed to avoid leakage.
        drop_trigger_channel = True

    manifest_path = args.image_root / "manifest.csv"
    if manifest_path.exists() and (not args.force_rebuild_images):
        print(f"manifest={manifest_path} (reused)")
    else:
        manifest_path = build_all_splits(
            processed_data_dir=args.processed_data_dir,
            output_root=args.image_root,
            image_size=args.image_size,
            force_channels=args.force_channels,
            drop_trigger_channel=drop_trigger_channel,
            trigger_channel_index=args.trigger_channel_index,
            include_metadata_panel=(not args.eeg_only_image),
            text_prompt_mode=args.text_prompt_mode,
            strict_no_label_leakage=(not args.allow_unsafe_metadata_panel),
        )
        print(f"manifest={manifest_path}")

    train_args = argparse.Namespace(
        manifest_path=str(manifest_path),
        output_dir=str(args.train_output_dir),
        pretrain_epochs=args.pretrain_epochs,
        finetune_epochs=args.finetune_epochs,
        pretrain_patience=args.pretrain_patience,
        finetune_patience=args.finetune_patience,
        batch_size=args.batch_size,
        pretrain_lr=args.pretrain_lr,
        finetune_lr=args.finetune_lr,
        lr=args.finetune_lr,
        weight_decay=args.weight_decay,
        image_backbone=args.image_backbone,
        freeze_image_stages=args.freeze_image_stages,
        proj_dim=args.proj_dim,
        finetune_clip_weight=args.finetune_clip_weight,
        finetune_clip_weight_start=args.finetune_clip_weight_start,
        finetune_clip_weight_end=args.finetune_clip_weight_end,
        freeze_text_encoder=(not args.no_freeze_text_encoder),
        no_image_pretrained=args.no_image_pretrained,
        use_weighted_sampler=args.use_weighted_sampler,
        no_train_augment=args.no_train_augment,
        augment_noise_std=args.augment_noise_std,
        image_size=args.image_size,
        seed=args.seed,
    )
    train(train_args)


if __name__ == "__main__":
    main()
