import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as T


_TOKEN_RE = re.compile(r"[a-z0-9\.]+")


def tokenize_text(text: str) -> List[str]:
    return _TOKEN_RE.findall(text.lower())


@dataclass
class Vocab:
    token_to_id: Dict[str, int]

    @classmethod
    def from_texts(cls, texts: List[str], min_freq: int = 1) -> "Vocab":
        counts: Dict[str, int] = {}
        for t in texts:
            for tok in tokenize_text(t):
                counts[tok] = counts.get(tok, 0) + 1

        token_to_id = {"<pad>": 0, "<unk>": 1}
        for token, c in sorted(counts.items()):
            if c >= min_freq:
                token_to_id[token] = len(token_to_id)
        return cls(token_to_id=token_to_id)

    def encode(self, text: str, max_len: int = 48) -> List[int]:
        out = []
        for tok in tokenize_text(text)[:max_len]:
            out.append(self.token_to_id.get(tok, 1))
        if not out:
            out = [1]
        return out

    @property
    def size(self) -> int:
        return len(self.token_to_id)


class EEGMusicImageDataset(Dataset):
    def __init__(
        self,
        manifest_df: pd.DataFrame,
        vocab: Vocab,
        label_to_idx: Dict[str, int],
        image_size: int = 224,
        max_text_len: int = 48,
        train_augment: bool = False,
        augment_noise_std: float = 0.03,
    ):
        self.df = manifest_df.reset_index(drop=True)
        self.vocab = vocab
        self.label_to_idx = label_to_idx
        self.max_text_len = max_text_len
        if train_augment:
            self.transform = T.Compose(
                [
                    T.Resize((image_size, image_size)),
                    T.RandomAffine(degrees=8, translate=(0.03, 0.03), scale=(0.95, 1.05)),
                    T.ColorJitter(brightness=0.12, contrast=0.12),
                    T.ToTensor(),
                    T.Lambda(lambda x: x + torch.randn_like(x) * float(augment_noise_std)),
                    T.RandomErasing(p=0.15, scale=(0.01, 0.05), ratio=(0.3, 3.3), value="random"),
                    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ]
            )
        else:
            self.transform = T.Compose(
                [
                    T.Resize((image_size, image_size)),
                    T.ToTensor(),
                    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ]
            )

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int):
        row = self.df.iloc[index]
        image = Image.open(Path(row["image_path"])).convert("RGB")
        image_t = self.transform(image)

        token_ids = self.vocab.encode(str(row["text_prompt"]), max_len=self.max_text_len)
        token_t = torch.tensor(token_ids, dtype=torch.long)

        label = str(row["label"])
        y = torch.tensor(self.label_to_idx[label], dtype=torch.long)
        return image_t, token_t, y


def pad_collate(batch: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    images, tokens, labels = zip(*batch)
    images_t = torch.stack(images, dim=0)

    max_len = max(t.size(0) for t in tokens)
    token_batch = torch.zeros((len(tokens), max_len), dtype=torch.long)
    for i, t in enumerate(tokens):
        token_batch[i, : t.size(0)] = t

    labels_t = torch.stack(labels, dim=0)
    return images_t, token_batch, labels_t
