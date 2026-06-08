import torch
import torch.nn as nn
import torchvision


class TextEncoder(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int, proj_dim: int):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.gru = nn.GRU(embed_dim, embed_dim, num_layers=1, batch_first=True)
        self.proj = nn.Linear(embed_dim, proj_dim)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        x = self.embedding(token_ids)
        _, h = self.gru(x)
        h_last = h[-1]
        return self.proj(h_last)


class TinyEEGBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.out_features = 128

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.pool(x)
        return torch.flatten(x, 1)

    def freeze_stages(self, n_stages: int) -> None:
        stages = [self.block1, self.block2, self.block3]
        n = max(0, min(int(n_stages), len(stages)))
        for module in stages[:n]:
            for p in module.parameters():
                p.requires_grad = False


class EEGMusicClip(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        n_classes: int,
        proj_dim: int = 256,
        image_pretrained: bool = True,
        image_backbone: str = "resnet18",
    ):
        super().__init__()
        self.image_backbone_type = image_backbone

        if image_backbone == "resnet18":
            if image_pretrained:
                try:
                    resnet_weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1
                except AttributeError:
                    resnet_weights = "IMAGENET1K_V1"
            else:
                resnet_weights = None

            backbone = torchvision.models.resnet18(weights=resnet_weights)
            in_features = backbone.fc.in_features
            backbone.fc = nn.Identity()
            self.image_backbone = backbone
        elif image_backbone == "tinycnn":
            self.image_backbone = TinyEEGBackbone()
            in_features = self.image_backbone.out_features
        else:
            raise ValueError(f"Unsupported image_backbone: {image_backbone}")

        self.image_proj = nn.Linear(in_features, proj_dim)
        self.text_encoder = TextEncoder(vocab_size=vocab_size, embed_dim=192, proj_dim=proj_dim)
        self.classifier = nn.Linear(proj_dim, n_classes)
        self.logit_scale = nn.Parameter(torch.tensor(2.6593))  # ~ log(1/0.07)

    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        feat = self.image_backbone(images)
        emb = self.image_proj(feat)
        return nn.functional.normalize(emb, dim=-1)

    def encode_text(self, token_ids: torch.Tensor) -> torch.Tensor:
        emb = self.text_encoder(token_ids)
        return nn.functional.normalize(emb, dim=-1)

    def forward(self, images: torch.Tensor, token_ids: torch.Tensor):
        image_emb = self.encode_image(images)
        text_emb = self.encode_text(token_ids)
        class_logits = self.classifier(image_emb)
        return image_emb, text_emb, class_logits

    def freeze_text_encoder(self, freeze: bool = True) -> None:
        modules = [self.text_encoder]
        for module in modules:
            for p in module.parameters():
                p.requires_grad = not freeze

    def freeze_image_backbone(self, freeze: bool = True) -> None:
        for p in self.image_backbone.parameters():
            p.requires_grad = not freeze

    def freeze_image_stages(self, n_stages: int) -> None:
        n = int(max(0, n_stages))
        if n == 0:
            return

        if self.image_backbone_type == "resnet18":
            stage_modules = [
                nn.Sequential(self.image_backbone.conv1, self.image_backbone.bn1),
                self.image_backbone.layer1,
                self.image_backbone.layer2,
                self.image_backbone.layer3,
                self.image_backbone.layer4,
            ]
            n = min(n, len(stage_modules))
            for module in stage_modules[:n]:
                for p in module.parameters():
                    p.requires_grad = False
        elif self.image_backbone_type == "tinycnn":
            self.image_backbone.freeze_stages(n)


def symmetric_clip_loss(
    image_emb: torch.Tensor,
    text_emb: torch.Tensor,
    logit_scale: torch.Tensor,
    group_ids: torch.Tensor = None,
) -> torch.Tensor:
    scale = logit_scale.exp().clamp(1e-3, 100.0)
    logits_i = scale * image_emb @ text_emb.t()
    logits_t = logits_i.t()

    if group_ids is None:
        target = torch.arange(image_emb.size(0), device=image_emb.device)
        loss_i = nn.functional.cross_entropy(logits_i, target)
        loss_t = nn.functional.cross_entropy(logits_t, target)
        return 0.5 * (loss_i + loss_t)

    # Multi-positive CLIP loss: samples with the same class id are treated as positives.
    # This avoids penalizing duplicated prompts/classes in a batch as false negatives.
    group_ids = group_ids.view(-1)
    if group_ids.numel() != image_emb.size(0):
        raise ValueError("group_ids size must match batch size")

    pos_mask = (group_ids[:, None] == group_ids[None, :]).to(dtype=logits_i.dtype)
    pos_count = pos_mask.sum(dim=1, keepdim=True).clamp_min(1.0)
    soft_targets = pos_mask / pos_count

    log_prob_i = nn.functional.log_softmax(logits_i, dim=1)
    log_prob_t = nn.functional.log_softmax(logits_t, dim=1)
    loss_i = -(soft_targets * log_prob_i).sum(dim=1).mean()
    loss_t = -(soft_targets * log_prob_t).sum(dim=1).mean()
    return 0.5 * (loss_i + loss_t)
