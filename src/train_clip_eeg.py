import argparse
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

try:
    from .dataset import EEGMusicImageDataset, Vocab, pad_collate
    from .model import EEGMusicClip, symmetric_clip_loss
except ImportError:
    # Support direct execution: python path/to/train_clip_eeg.py
    import sys

    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    from clip_eeg_image_project.src.dataset import EEGMusicImageDataset, Vocab, pad_collate
    from clip_eeg_image_project.src.model import EEGMusicClip, symmetric_clip_loss


def build_splits(manifest_path: Path) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(manifest_path)
    train_df = df[df["split"] == "train"].copy()
    val_df = df[df["split"] == "val"].copy()
    test_df = df[df["split"] == "test"].copy()
    if train_df.empty or val_df.empty or test_df.empty:
        raise ValueError("Manifest must contain train/val/test rows")
    return train_df, val_df, test_df


def evaluate_classifier(model: EEGMusicClip, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, token_ids, y in loader:
            images = images.to(device)
            token_ids = token_ids.to(device)
            y = y.to(device)
            _, _, logits = model(images, token_ids)
            pred = logits.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.size(0)
    return correct / max(total, 1)


def evaluate_clip_loss(model: EEGMusicClip, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    loss_sum, n = 0.0, 0
    with torch.no_grad():
        for images, token_ids, y in loader:
            images = images.to(device)
            token_ids = token_ids.to(device)
            y = y.to(device)
            image_emb, text_emb, _ = model(images, token_ids)
            loss = symmetric_clip_loss(image_emb, text_emb, model.logit_scale, group_ids=y)
            bs = images.size(0)
            loss_sum += float(loss.item()) * bs
            n += bs
    return loss_sum / max(n, 1)


def _build_loaders(args, train_df, val_df, test_df, vocab, label_to_idx):
    train_augment = bool(getattr(args, "train_augment", not bool(getattr(args, "no_train_augment", False))))
    augment_noise_std = float(getattr(args, "augment_noise_std", 0.03))

    train_ds = EEGMusicImageDataset(
        train_df,
        vocab=vocab,
        label_to_idx=label_to_idx,
        image_size=args.image_size,
        train_augment=train_augment,
        augment_noise_std=augment_noise_std,
    )
    val_ds = EEGMusicImageDataset(val_df, vocab=vocab, label_to_idx=label_to_idx, image_size=args.image_size)
    test_ds = EEGMusicImageDataset(test_df, vocab=vocab, label_to_idx=label_to_idx, image_size=args.image_size)

    train_sampler = None
    train_shuffle = True
    if bool(getattr(args, "use_weighted_sampler", False)):
        label_counts = train_df["label"].value_counts().to_dict()
        sample_weights = [1.0 / float(label_counts[str(lbl)]) for lbl in train_df["label"].astype(str).tolist()]
        train_sampler = WeightedRandomSampler(
            weights=torch.as_tensor(sample_weights, dtype=torch.double),
            num_samples=len(sample_weights),
            replacement=True,
        )
        train_shuffle = False

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=train_shuffle,
        sampler=train_sampler,
        num_workers=0,
        pin_memory=True,
        collate_fn=pad_collate,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
        collate_fn=pad_collate,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
        collate_fn=pad_collate,
    )
    return train_loader, val_loader, test_loader, len(train_ds)


def _make_optimizer(model: EEGMusicClip, lr: float, weight_decay: float):
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    return torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)


def _run_pretrain_stage(model, train_loader, val_loader, train_size, device, args):
    if int(args.pretrain_epochs) <= 0:
        print("[pretrain] skipped (pretrain_epochs<=0)")
        return float("nan"), 0

    model.freeze_text_encoder(False)
    model.freeze_image_backbone(False)

    optimizer = _make_optimizer(model, lr=args.pretrain_lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(args.pretrain_epochs, 5),
        eta_min=1e-6,
    )

    best_state = None
    best_val_clip = float("inf")
    best_epoch = 0
    wait = 0

    for epoch in range(1, args.pretrain_epochs + 1):
        model.train()
        running_loss = 0.0
        for images, token_ids, y in train_loader:
            images = images.to(device)
            token_ids = token_ids.to(device)
            y = y.to(device)

            optimizer.zero_grad(set_to_none=True)
            image_emb, text_emb, _ = model(images, token_ids)
            loss = symmetric_clip_loss(image_emb, text_emb, model.logit_scale, group_ids=y)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * images.size(0)

        scheduler.step()
        train_clip_loss = running_loss / max(train_size, 1)
        val_clip_loss = evaluate_clip_loss(model, val_loader, device=device)
        print(f"[pretrain] epoch={epoch:03d} train_clip={train_clip_loss:.4f} val_clip={val_clip_loss:.4f}")

        if val_clip_loss < best_val_clip:
            best_val_clip = val_clip_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= args.pretrain_patience:
                print(f"[pretrain] early stop at epoch={epoch}")
                break

    if best_state is None:
        raise RuntimeError("Pretraining failed: no valid checkpoint")

    model.load_state_dict(best_state)
    return best_val_clip, best_epoch


def _run_finetune_stage(model, train_loader, val_loader, test_loader, train_size, device, args):
    model.freeze_text_encoder(args.freeze_text_encoder)
    model.freeze_image_backbone(False)
    model.freeze_image_stages(getattr(args, "freeze_image_stages", 0))

    optimizer = _make_optimizer(model, lr=args.finetune_lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(args.finetune_epochs, 10),
        eta_min=1e-6,
    )

    best_state = None
    best_val_acc = -1.0
    best_epoch = 0
    wait = 0

    for epoch in range(1, args.finetune_epochs + 1):
        if args.finetune_epochs <= 1:
            clip_weight = float(args.finetune_clip_weight_start)
        else:
            progress = float(epoch - 1) / float(args.finetune_epochs - 1)
            clip_weight = float(args.finetune_clip_weight_start) + (
                float(args.finetune_clip_weight_end) - float(args.finetune_clip_weight_start)
            ) * progress

        model.train()
        running_loss = 0.0
        for images, token_ids, y in train_loader:
            images = images.to(device)
            token_ids = token_ids.to(device)
            y = y.to(device)

            optimizer.zero_grad(set_to_none=True)
            image_emb, text_emb, class_logits = model(images, token_ids)
            loss_cls = torch.nn.functional.cross_entropy(class_logits, y)
            loss_clip = symmetric_clip_loss(image_emb, text_emb, model.logit_scale, group_ids=y)
            loss = loss_cls + clip_weight * loss_clip
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * y.size(0)

        scheduler.step()

        train_loss = running_loss / max(train_size, 1)
        val_acc = evaluate_classifier(model, val_loader, device=device)
        print(f"[finetune] epoch={epoch:03d} train_loss={train_loss:.4f} val_acc={val_acc:.4f} clip_w={clip_weight:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= args.finetune_patience:
                print(f"[finetune] early stop at epoch={epoch}")
                break

    if best_state is None:
        raise RuntimeError("Fine-tuning failed: no valid checkpoint")

    model.load_state_dict(best_state)
    test_acc = evaluate_classifier(model, test_loader, device=device)
    return best_val_acc, test_acc, best_epoch


def train(args) -> Dict[str, float]:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    train_df, val_df, test_df = build_splits(Path(args.manifest_path))
    label_values = sorted(train_df["label"].astype(str).unique().tolist())
    label_to_idx = {k: i for i, k in enumerate(label_values)}

    vocab = Vocab.from_texts(train_df["text_prompt"].astype(str).tolist(), min_freq=1)

    image_pretrained = bool(getattr(args, "image_pretrained", not bool(getattr(args, "no_image_pretrained", False))))
    use_weighted_sampler = bool(getattr(args, "use_weighted_sampler", False))
    train_augment = bool(getattr(args, "train_augment", not bool(getattr(args, "no_train_augment", False))))

    train_loader, val_loader, test_loader, train_size = _build_loaders(
        args,
        train_df,
        val_df,
        test_df,
        vocab,
        label_to_idx,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = EEGMusicClip(
        vocab_size=vocab.size,
        n_classes=len(label_to_idx),
        proj_dim=args.proj_dim,
        image_pretrained=image_pretrained,
        image_backbone=args.image_backbone,
    ).to(device)

    best_val_clip, best_epoch_pretrain = _run_pretrain_stage(model, train_loader, val_loader, train_size, device, args)
    best_val_acc, test_acc, best_epoch_finetune = _run_finetune_stage(
        model,
        train_loader,
        val_loader,
        test_loader,
        train_size,
        device,
        args,
    )

    print(f"best_val_clip={best_val_clip:.4f}")
    print(f"best_val_acc={best_val_acc:.4f}")
    print(f"test_acc={test_acc:.4f}")
    print(f"best_epoch_pretrain={best_epoch_pretrain}")
    print(f"best_epoch_finetune={best_epoch_finetune}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "best_clip_eeg.pt"
    torch.save(
        {
            "model": model.state_dict(),
            "label_to_idx": label_to_idx,
            "vocab": vocab.token_to_id,
            "best_val_clip": best_val_clip,
            "best_val_acc": best_val_acc,
            "test_acc": test_acc,
            "best_epoch_pretrain": best_epoch_pretrain,
            "best_epoch_finetune": best_epoch_finetune,
        },
        ckpt_path,
    )

    metrics_path = out_dir / "metrics.json"
    pd.Series(
        {
            "best_val_clip": best_val_clip,
            "best_val_acc": best_val_acc,
            "test_acc": test_acc,
            "pretrain_epochs": args.pretrain_epochs,
            "finetune_epochs": args.finetune_epochs,
            "best_epoch_pretrain": int(best_epoch_pretrain),
            "best_epoch_finetune": int(best_epoch_finetune),
            "freeze_text_encoder": bool(args.freeze_text_encoder),
            "image_pretrained": image_pretrained,
            "image_backbone": str(args.image_backbone),
            "freeze_image_stages": int(args.freeze_image_stages),
            "use_weighted_sampler": use_weighted_sampler,
            "train_augment": train_augment,
            "finetune_clip_weight_start": float(args.finetune_clip_weight_start),
            "finetune_clip_weight_end": float(args.finetune_clip_weight_end),
        }
    ).to_json(metrics_path, force_ascii=False, indent=2)
    print(f"saved_checkpoint={ckpt_path}")
    print(f"saved_metrics={metrics_path}")

    return {"best_val_clip": best_val_clip, "best_val_acc": best_val_acc, "test_acc": test_acc}


def parse_args():
    parser = argparse.ArgumentParser(description="Train CLIP-like EEG-music model on image dataset")
    parser.add_argument("--manifest-path", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=None, help="Compatibility alias: set finetune_epochs")
    parser.add_argument("--pretrain-epochs", type=int, default=30)
    parser.add_argument("--finetune-epochs", type=int, default=100)
    parser.add_argument("--pretrain-patience", type=int, default=10)
    parser.add_argument("--finetune-patience", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4, help="Compatibility alias for finetune_lr")
    parser.add_argument("--pretrain-lr", type=float, default=2e-4)
    parser.add_argument("--finetune-lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--image-backbone", type=str, default="resnet18", choices=["resnet18", "tinycnn"])
    parser.add_argument("--freeze-image-stages", type=int, default=0)
    parser.add_argument("--proj-dim", type=int, default=256)
    parser.add_argument("--finetune-clip-weight", type=float, default=None, help="Deprecated static weight; if set, overrides start/end to this constant")
    parser.add_argument("--finetune-clip-weight-start", type=float, default=0.2)
    parser.add_argument("--finetune-clip-weight-end", type=float, default=0.05)
    parser.add_argument("--freeze-text-encoder", action="store_true")
    parser.add_argument("--no-freeze-text-encoder", action="store_true")
    parser.add_argument("--no-image-pretrained", action="store_true")
    parser.add_argument("--use-weighted-sampler", action="store_true")
    parser.add_argument("--no-train-augment", action="store_true")
    parser.add_argument("--augment-noise-std", type=float, default=0.03)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.epochs is not None:
        args.finetune_epochs = args.epochs
    if args.lr is not None:
        args.finetune_lr = args.lr
    if args.no_freeze_text_encoder:
        args.freeze_text_encoder = False
    elif not args.freeze_text_encoder:
        args.freeze_text_encoder = True

    args.image_pretrained = not args.no_image_pretrained
    args.train_augment = not args.no_train_augment
    if args.finetune_clip_weight is not None:
        args.finetune_clip_weight_start = float(args.finetune_clip_weight)
        args.finetune_clip_weight_end = float(args.finetune_clip_weight)
    return args


if __name__ == "__main__":
    train(parse_args())
