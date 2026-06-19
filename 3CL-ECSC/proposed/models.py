from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import random
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as F_vision
from torchvision import transforms
import numpy as np


# ============================================================
# Data augmentation
# ============================================================

class DataAugmentation(nn.Module):
    """
    Data augmentation module for contrastive learning.

    Input:
        videos: [B, T, 3, H, W], values in [0, 1]

    Output:
        augmented videos: [B, T, 3, H, W], normalized by ImageNet statistics
    """

    def __init__(
        self,
        spatial_size: int = 224,
        temporal_size: int = 16,
        cutout_size: Tuple[int, int] = (30, 60),
        min_ops: int = 1,
        max_ops: int = 2,
    ):
        super().__init__()

        self.spatial_size = spatial_size
        self.temporal_size = temporal_size
        self.cutout_size = cutout_size

        self.min_ops = min_ops
        self.max_ops = max_ops

        self.brightness_range = (0.2, 1.8)
        self.contrast_range = (0.2, 1.8)
        self.rotation_range = (-180, 180)
        self.translation_range = (-0.3, 0.3)
        self.crop_scale_range = (0.3, 0.5)

        self.normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        )

        self.augmentation_operations = [
            self.adjust_brightness_contrast,
            self.horizontal_flip,
            self.random_rotation,
            self.color_jitter,
        ]

    def adjust_brightness_contrast(self, frame: torch.Tensor) -> torch.Tensor:
        brightness_factor = np.random.uniform(*self.brightness_range)
        contrast_factor = np.random.uniform(*self.contrast_range)

        frame = F_vision.adjust_brightness(frame, brightness_factor)
        frame = F_vision.adjust_contrast(frame, contrast_factor)

        return frame.clamp(0.0, 1.0)

    def horizontal_flip(self, frame: torch.Tensor) -> torch.Tensor:
        return F_vision.hflip(frame)

    def random_rotation(self, frame: torch.Tensor, h: int, w: int) -> torch.Tensor:
        angle = np.random.uniform(*self.rotation_range)
        fill_value = float(frame.mean().item())

        return F_vision.rotate(frame, angle, fill=fill_value)

    def random_translation(self, frame: torch.Tensor, h: int, w: int) -> torch.Tensor:
        tx = int(np.random.uniform(*self.translation_range) * w)
        ty = int(np.random.uniform(*self.translation_range) * h)
        fill_value = float(frame.mean().item())

        return F_vision.affine(
            frame,
            angle=0,
            translate=(tx, ty),
            scale=1.0,
            shear=0,
            fill=fill_value,
        )

    def random_crop(self, frame: torch.Tensor, h: int, w: int) -> torch.Tensor:
        crop_scale = np.random.uniform(*self.crop_scale_range)
        crop_size = int(crop_scale * min(h, w))
        crop_size = max(crop_size, int(0.7 * min(h, w)))

        crop_x = np.random.randint(0, w - crop_size + 1) if w > crop_size else 0
        crop_y = np.random.randint(0, h - crop_size + 1) if h > crop_size else 0

        frame = F_vision.crop(frame, crop_y, crop_x, crop_size, crop_size)

        return F_vision.resize(frame, (h, w))

    def mild_cutout(self, frame: torch.Tensor, h: int, w: int) -> torch.Tensor:
        cutout_h = np.random.randint(self.cutout_size[0], self.cutout_size[1] + 1)
        cutout_w = np.random.randint(self.cutout_size[0], self.cutout_size[1] + 1)

        cutout_h = min(cutout_h, h)
        cutout_w = min(cutout_w, w)

        edge_margin = int(0.2 * min(h, w))

        if np.random.random() < 0.6:
            cx = np.random.randint(0, max(1, edge_margin))
        else:
            cx = np.random.randint(max(0, w - edge_margin - cutout_w), max(1, w - cutout_w + 1))

        if np.random.random() < 0.6:
            cy = np.random.randint(0, max(1, edge_margin))
        else:
            cy = np.random.randint(max(0, h - edge_margin - cutout_h), max(1, h - cutout_h + 1))

        cx = min(cx, w - cutout_w)
        cy = min(cy, h - cutout_h)

        noise = torch.randn_like(frame[:, cy:cy + cutout_h, cx:cx + cutout_w]) * 0.05
        frame[:, cy:cy + cutout_h, cx:cx + cutout_w] = noise

        return frame

    def color_jitter(self, frame: torch.Tensor) -> torch.Tensor:
        saturation_factor = np.random.uniform(0.7, 1.3)
        hue_factor = np.random.uniform(-0.1, 0.1)

        frame = F_vision.adjust_saturation(frame, saturation_factor)
        frame = F_vision.adjust_hue(frame, hue_factor)

        return frame.clamp(0.0, 1.0)

    def forward(self, videos: torch.Tensor) -> torch.Tensor:
        if videos.dim() != 5:
            raise ValueError(f"Expected videos with shape [B, T, C, H, W], got {tuple(videos.shape)}")

        b, t, c, h, w = videos.shape

        outputs = []

        for i in range(b):
            video = videos[i]
            frames = []

            for j in range(t):
                frame = video[j].clone()

                num_ops = random.randint(self.min_ops, self.max_ops)
                selected_ops = random.sample(self.augmentation_operations, k=num_ops)

                for op in selected_ops:
                    if op in {
                        self.random_rotation,
                        self.random_translation,
                        self.random_crop,
                        self.mild_cutout,
                    }:
                        frame = op(frame, h, w)
                    else:
                        frame = op(frame)

                frame = self.normalize(frame)
                frames.append(frame)

            outputs.append(torch.stack(frames, dim=0))

        return torch.stack(outputs, dim=0)


# ============================================================
# CSN encoder
# ============================================================

class CSNBlock(nn.Module):
    """
    CSN bottleneck block.

    Output channels = out_channels * expansion.
    """

    expansion = 4

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int,
        downsample: Optional[nn.ModuleDict] = None,
    ):
        super().__init__()

        self.conv1 = nn.ModuleDict(
            {
                "conv": nn.Conv3d(in_channels, out_channels, kernel_size=1, bias=False),
                "bn": nn.BatchNorm3d(out_channels),
            }
        )

        self.conv2 = nn.Sequential(
            nn.ModuleDict(
                {
                    "conv": nn.Conv3d(
                        out_channels,
                        out_channels,
                        kernel_size=(3, 3, 3),
                        stride=(1, stride, stride),
                        padding=(1, 1, 1),
                        groups=out_channels,
                        bias=False,
                    ),
                    "bn": nn.BatchNorm3d(out_channels),
                }
            )
        )

        self.conv3 = nn.ModuleDict(
            {
                "conv": nn.Conv3d(
                    out_channels,
                    out_channels * self.expansion,
                    kernel_size=1,
                    bias=False,
                ),
                "bn": nn.BatchNorm3d(out_channels * self.expansion),
            }
        )

        self.downsample = downsample
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x

        out = self.conv1["conv"](x)
        out = self.conv1["bn"](out)
        out = self.relu(out)

        out = self.conv2[0]["conv"](out)
        out = self.conv2[0]["bn"](out)
        out = self.relu(out)

        out = self.conv3["conv"](out)
        out = self.conv3["bn"](out)

        if self.downsample is not None:
            identity = self.downsample["conv"](identity)
            identity = self.downsample["bn"](identity)

        out = out + identity
        out = self.relu(out)

        return out


class CSN3DEncoder_R50(nn.Module):
    """
    IR-CSN ResNet-50 style 3D encoder.

    Input:
        x: [B, 3, T, H, W]

    Output:
        feature maps: [B, 2048, T', H', W']
    """

    def __init__(self):
        super().__init__()

        self.block_counts = [3, 4, 6, 3]

        self.conv1 = nn.ModuleDict(
            {
                "conv": nn.Conv3d(
                    3,
                    64,
                    kernel_size=(3, 7, 7),
                    stride=(1, 2, 2),
                    padding=(1, 3, 3),
                    bias=False,
                ),
                "bn": nn.BatchNorm3d(64),
            }
        )

        self.layer1 = self._make_layer(64, 64, self.block_counts[0], stride=1)
        self.layer2 = self._make_layer(256, 128, self.block_counts[1], stride=2)
        self.layer3 = self._make_layer(512, 256, self.block_counts[2], stride=2)
        self.layer4 = self._make_layer(1024, 512, self.block_counts[3], stride=2)

    def _make_layer(
        self,
        in_channels: int,
        out_channels: int,
        num_blocks: int,
        stride: int,
    ) -> nn.Sequential:
        layers = [
            CSNBlock(
                in_channels=in_channels,
                out_channels=out_channels,
                stride=stride,
                downsample=self._downsample(
                    in_channels,
                    out_channels * CSNBlock.expansion,
                    stride,
                ),
            )
        ]

        for _ in range(1, num_blocks):
            layers.append(
                CSNBlock(
                    in_channels=out_channels * CSNBlock.expansion,
                    out_channels=out_channels,
                    stride=1,
                    downsample=None,
                )
            )

        return nn.Sequential(*layers)

    @staticmethod
    def _downsample(
        in_channels: int,
        out_channels: int,
        stride: int,
    ) -> nn.ModuleDict:
        return nn.ModuleDict(
            {
                "conv": nn.Conv3d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=(1, stride, stride),
                    bias=False,
                ),
                "bn": nn.BatchNorm3d(out_channels),
            }
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1["conv"](x)
        x = self.conv1["bn"](x)
        x = F.relu(x, inplace=True)

        x = F.max_pool3d(
            x,
            kernel_size=(1, 3, 3),
            stride=(1, 2, 2),
            padding=(0, 1, 1),
        )

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        return x


def load_pretrained_csn(
    encoder: nn.Module,
    pretrained_path: str,
    device: str | torch.device = "cuda",
) -> nn.Module:
    """
    Load pretrained weights for CSN3DEncoder_R50.
    Only keys with the same name and shape will be loaded.
    """
    checkpoint = torch.load(pretrained_path, map_location=device)

    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]

    model_state = encoder.state_dict()
    filtered_state = {}

    for key, value in checkpoint.items():
        new_key = key

        if new_key.startswith("module."):
            new_key = new_key[len("module."):]

        if new_key.startswith("backbone."):
            new_key = new_key[len("backbone."):]

        if new_key in model_state and model_state[new_key].shape == value.shape:
            filtered_state[new_key] = value

    model_state.update(filtered_state)
    encoder.load_state_dict(model_state, strict=False)

    print(f"Loaded CSN pretrained weights: {len(filtered_state)}/{len(model_state)}")

    return encoder


def load_pretrained_pt(
    model: nn.Module,
    pretrained_path: str,
    device: str | torch.device = "cuda",
) -> nn.Module:
    """
    Load a checkpoint into a model with flexible prefix handling.

    Supported checkpoint formats:
        - state_dict directly
        - dict containing "state_dict"
    """
    checkpoint = torch.load(pretrained_path, map_location=device)

    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]

    model_state = model.state_dict()

    def strip_prefix(key: str) -> str:
        if key.startswith("module."):
            key = key[len("module."):]
        return key

    model_has_backbone = any(k.startswith("backbone.") for k in model_state.keys())

    filtered_state = {}

    for key, value in checkpoint.items():
        new_key = strip_prefix(key)

        if model_has_backbone and not new_key.startswith("backbone."):
            new_key = "backbone." + new_key

        if not model_has_backbone and new_key.startswith("backbone."):
            new_key = new_key[len("backbone."):]

        if new_key in model_state and model_state[new_key].shape == value.shape:
            filtered_state[new_key] = value

    missing, unexpected = model.load_state_dict(filtered_state, strict=False)

    print(f"Loaded pretrained weights: {len(filtered_state)}/{len(model_state)}")

    if len(filtered_state) == 0:
        print("Warning: no weights were loaded. Please check checkpoint key prefixes.")

    return model


# ============================================================
# Heads and losses
# ============================================================

class DiversificationBlock(nn.Module):
    """
    Feature diversification block.

    Input:
        feature_maps: [B, C, T, H, W]

    Output:
        processed feature maps with the same shape.
    """

    def __init__(
        self,
        pk: float = 0.5,
        ph: float = 0.5,
        r: int = 3,
        c: int = 4,
        alpha: float = 0.5,
    ):
        super().__init__()

        self.pk = pk
        self.ph = ph
        self.r = r
        self.c = c
        self.alpha = alpha

    def forward(self, feature_maps: torch.Tensor) -> torch.Tensor:
        b, c, t, h, w = feature_maps.shape

        max_vals = torch.amax(feature_maps, dim=(-2, -1), keepdim=True)
        peak_mask = (feature_maps == max_vals).float()

        channel_mask = torch.bernoulli(
            torch.full(
                (b, c, t, 1, 1),
                self.pk,
                device=feature_maps.device,
                dtype=feature_maps.dtype,
            )
        )

        peak_mask = channel_mask * peak_mask

        block_h = h // self.r
        block_w = w // self.c

        if block_h == 0 or block_w == 0:
            return feature_maps

        bernoulli_mask = torch.bernoulli(
            torch.full(
                (b, c, t, self.r, self.c),
                self.ph,
                device=feature_maps.device,
                dtype=feature_maps.dtype,
            )
        ).bool()

        block_mask = bernoulli_mask.unsqueeze(-1).unsqueeze(-1)
        block_mask = block_mask.repeat(1, 1, 1, 1, 1, block_h, block_w)
        block_mask = block_mask.permute(0, 1, 2, 3, 5, 4, 6).contiguous()
        block_mask = block_mask.reshape(b, c, t, self.r * block_h, self.c * block_w)

        if block_mask.shape[-2:] != (h, w):
            pad_h = h - block_mask.shape[-2]
            pad_w = w - block_mask.shape[-1]
            block_mask = F.pad(block_mask, (0, pad_w, 0, pad_h), value=0)

        block_mask = block_mask.float()

        mask = torch.clamp(peak_mask + block_mask, 0, 1)

        processed = feature_maps * (mask * self.alpha + (1.0 - mask))

        return processed


class ProjectionHead(nn.Module):
    """
    Projection head for supervised contrastive learning.

    Input:
        x: [B, 2048, T, H, W]

    Output:
        z: [B, T, 128], L2-normalized.
    """

    def __init__(self, in_features: int = 2048, out_features: int = 128):
        super().__init__()

        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.adaptive_avg_pool3d(x, (None, 1, 1))
        x = x.squeeze(-1).squeeze(-1)
        x = x.permute(0, 2, 1)

        z = self.linear(x)
        z = F.normalize(z, p=2, dim=-1)

        return z


class ClassificationHead(nn.Module):
    """
    Frame-wise classification head.

    Input:
        x: [B, 2048, T, H, W]

    Output:
        logits: [B, T, num_classes]
    """

    def __init__(
        self,
        in_features: int = 2048,
        num_classes: int = 8,
        dropout: float = 0.2,
        pk: float = 0.5,
        ph: float = 0.5,
        r: int = 7,
        c: int = 7,
        alpha: float = 0.1,
    ):
        super().__init__()

        self.conv3d = nn.Conv3d(
            in_features,
            num_classes,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=False,
        )

        self.dropout3d = nn.Dropout3d(p=dropout)
        self.avg_pool = nn.AdaptiveAvgPool3d((None, 1, 1))

        self.diversification_block = DiversificationBlock(
            pk=pk,
            ph=ph,
            r=r,
            c=c,
            alpha=alpha,
        )

    def forward(self, x: torch.Tensor, use_diversification: bool = False) -> torch.Tensor:
        x = self.conv3d(x)
        x = self.dropout3d(x)

        if use_diversification:
            x = self.diversification_block(x)

        logits = self.avg_pool(x)
        logits = logits.squeeze(-1).squeeze(-1)
        logits = logits.permute(0, 2, 1)

        return logits


def supervised_contrastive_loss(
    proj_features: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 0.5,
    eps: float = 1e-12,
) -> torch.Tensor:
    """
    Supervised contrastive loss for temporal features.

    Args:
        proj_features: [B, T, D]
        labels:        [B, T]

    Returns:
        scalar loss.
    """
    if proj_features.dim() != 3:
        raise ValueError(f"Expected proj_features [B, T, D], got {tuple(proj_features.shape)}")

    if labels.dim() != 2:
        raise ValueError(f"Expected labels [B, T], got {tuple(labels.shape)}")

    b, t, d = proj_features.shape

    features = proj_features.reshape(b * t, d)
    labels = labels.reshape(b * t)

    valid_mask = labels >= 0

    features = features[valid_mask]
    labels = labels[valid_mask]

    n = features.shape[0]

    if n <= 1:
        return features.new_zeros(())

    sim = torch.matmul(features, features.t()) / temperature
    sim = sim - sim.max(dim=1, keepdim=True).values.detach()

    self_mask = torch.eye(n, dtype=torch.bool, device=features.device)
    positive_mask = (labels.unsqueeze(1) == labels.unsqueeze(0)) & (~self_mask)
    denominator_mask = ~self_mask

    exp_sim = torch.exp(sim) * denominator_mask.float()

    positive_sum = (exp_sim * positive_mask.float()).sum(dim=1)
    denominator_sum = exp_sim.sum(dim=1).clamp_min(eps)

    valid_anchor = positive_sum > 0

    if valid_anchor.sum() == 0:
        return features.new_zeros(())

    loss = -torch.log((positive_sum[valid_anchor] + eps) / denominator_sum[valid_anchor])

    return loss.mean()


class FocalLoss(nn.Module):
    """
    Focal loss for frame-wise classification.

    Input:
        logits:  [B, T, C]
        targets: [B, T]
    """

    def __init__(
        self,
        gamma: float = 3.0,
        class_weights: Optional[torch.Tensor] = None,
        ignore_index: int = -100,
        reduction: str = "mean",
    ):
        super().__init__()

        self.gamma = gamma
        self.ignore_index = ignore_index
        self.reduction = reduction

        if class_weights is not None:
            self.register_buffer("class_weights", class_weights.float())
        else:
            self.class_weights = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if logits.dim() != 3:
            raise ValueError(f"Expected logits [B, T, C], got {tuple(logits.shape)}")

        if targets.dim() != 2:
            raise ValueError(f"Expected targets [B, T], got {tuple(targets.shape)}")

        b, t, c = logits.shape
        raw_targets = targets.long()

        valid_mask = (raw_targets != self.ignore_index) & (raw_targets >= 0) & (raw_targets < c)

        if valid_mask.sum() == 0:
            return logits.new_zeros(())

        safe_targets = raw_targets.clamp(0, c - 1)

        log_probs = F.log_softmax(logits, dim=-1)
        probs = log_probs.exp()

        batch_idx = torch.arange(b, device=logits.device).view(b, 1).expand(-1, t)
        time_idx = torch.arange(t, device=logits.device).view(1, t).expand(b, -1)

        log_pt = log_probs[batch_idx, time_idx, safe_targets]
        pt = probs[batch_idx, time_idx, safe_targets]

        loss = -((1.0 - pt).pow(self.gamma)) * log_pt

        if self.class_weights is not None:
            weights = self.class_weights.to(device=logits.device, dtype=logits.dtype)
            loss = loss * weights[safe_targets]

        loss = loss * valid_mask.float()

        if self.reduction == "mean":
            return loss.sum() / valid_mask.sum().clamp_min(1)

        if self.reduction == "sum":
            return loss.sum()

        return loss

    @classmethod
    def from_class_counts(
        cls,
        class_weights: Optional[torch.Tensor],
        gamma: float = 3.0,
        ignore_index: int = -100,
        reduction: str = "mean",
    ) -> "FocalLoss":
        return cls(
            gamma=gamma,
            class_weights=class_weights,
            ignore_index=ignore_index,
            reduction=reduction,
        )


# ============================================================
# Pairwise ResNet18 binary model
# ============================================================

class PairwiseResNet18Binary(nn.Module):
    """
    ResNet18 binary classifier for pairwise stage-change prediction.

    Input:
        x: [B, 6, H, W]

    Label convention:
        class 0: stay / same stage
        class 1: change / division

    Output:
        logits: [B, 2]
    """

    def __init__(
        self,
        pretrained: bool = True,
        apply_softmax: bool = False,
    ):
        super().__init__()

        self.apply_softmax = bool(apply_softmax)

        try:
            from torchvision.models import ResNet18_Weights, resnet18

            weights = ResNet18_Weights.DEFAULT if pretrained else None
            backbone = resnet18(weights=weights)
        except Exception:
            from torchvision.models import resnet18

            backbone = resnet18(pretrained=pretrained)

        old_conv = backbone.conv1

        new_conv = nn.Conv2d(
            in_channels=6,
            out_channels=old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=(old_conv.bias is not None),
        )

        with torch.no_grad():
            if pretrained and old_conv.weight is not None and old_conv.weight.shape[1] == 3:
                weight = old_conv.weight.data

                new_conv.weight[:, 0:3, :, :].copy_(weight * 0.5)
                new_conv.weight[:, 3:6, :, :].copy_(weight * 0.5)
            else:
                nn.init.kaiming_normal_(
                    new_conv.weight,
                    mode="fan_out",
                    nonlinearity="relu",
                )

            if new_conv.bias is not None:
                nn.init.zeros_(new_conv.bias)

        backbone.conv1 = new_conv

        in_features = backbone.fc.in_features
        backbone.fc = nn.Linear(in_features, 2)

        self.backbone = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.backbone(x)

        if self.apply_softmax:
            return F.softmax(logits, dim=1)

        return logits


# ============================================================
# Main model
# ============================================================

class CLEmbryoModel(nn.Module):
    """
    Contrastive-learning embryo stage classification model.

    Stage classification:
        Input  videos: [B, T, 3, H, W]
        Output logits: [B, T, num_classes]

    Pairwise division module:
        Pairwise label 0: stay / same stage
        Pairwise label 1: change / division
    """

    def __init__(
        self,
        num_classes: int = 8,
        class_weights: Optional[torch.Tensor] = None,
        device: str | torch.device = "cuda",
        pretrained_encoder_path: Optional[str] = None,
        division_pretrain_pt: Optional[str] = None,
        img_size: int = 224,
        topk: int = 3,
        pk: float = 0.5,
        ph: float = 0.5,
        r: int = 7,
        c: int = 7,
        alpha: float = 0.1,
        crf_w: float = 0.18,
        pairwise_stay_index: int = 0,
        transmat: Optional[torch.Tensor] = None,
        priors: Optional[torch.Tensor] = None,
        freeze_pairwise: bool = False,
    ):
        super().__init__()

        self.num_classes = num_classes
        self.topk = topk

        self.pk = pk
        self.ph = ph
        self.r = r
        self.c = c
        self.alpha = alpha

        self.crf_w = crf_w
        self.pairwise_stay_index = int(pairwise_stay_index)

        if self.pairwise_stay_index not in (0, 1):
            raise ValueError(f"pairwise_stay_index must be 0 or 1, got {self.pairwise_stay_index}")

        self.transmat = transmat
        self.priors = priors

        self.augmentation = DataAugmentation(spatial_size=img_size)

        self.encoder = CSN3DEncoder_R50()

        if pretrained_encoder_path is not None:
            self.encoder = load_pretrained_csn(
                self.encoder,
                pretrained_encoder_path,
                device=device,
            )

        self.projection_head = ProjectionHead(in_features=2048)

        self.classification_head = ClassificationHead(
            in_features=2048,
            num_classes=num_classes,
            pk=pk,
            ph=ph,
            r=r,
            c=c,
            alpha=alpha,
        )

        self.pairwise_model = PairwiseResNet18Binary(
            pretrained=True,
            apply_softmax=False,
        )

        if division_pretrain_pt is not None:
            self.pairwise_model = load_pretrained_pt(
                self.pairwise_model,
                division_pretrain_pt,
                device=device,
            )

        if freeze_pairwise:
            for param in self.pairwise_model.parameters():
                param.requires_grad = False

        self.supervised_contrastive_loss = supervised_contrastive_loss

        self.focal_loss = FocalLoss.from_class_counts(
            class_weights=class_weights,
            gamma=2.0,
            ignore_index=-100,
        )

        mean3 = torch.tensor(
            [0.485, 0.456, 0.406],
            dtype=torch.float32,
        ).view(1, 1, 3, 1, 1)

        std3 = torch.tensor(
            [0.229, 0.224, 0.225],
            dtype=torch.float32,
        ).view(1, 1, 3, 1, 1)

        mean6 = torch.tensor(
            [0.485, 0.456, 0.406, 0.485, 0.456, 0.406],
            dtype=torch.float32,
        ).view(1, 1, 6, 1, 1)

        std6 = torch.tensor(
            [0.229, 0.224, 0.225, 0.229, 0.224, 0.225],
            dtype=torch.float32,
        ).view(1, 1, 6, 1, 1)

        self.register_buffer("_norm_mean3", mean3, persistent=False)
        self.register_buffer("_norm_std3", std3, persistent=False)
        self.register_buffer("_norm_mean6", mean6, persistent=False)
        self.register_buffer("_norm_std6", std6, persistent=False)

    # --------------------------------------------------------
    # Normalization
    # --------------------------------------------------------

    def _normalize_stage(self, x: torch.Tensor) -> torch.Tensor:
        """
        Normalize 3-channel stage input.

        Input:
            x: [B, T, 3, H, W], values in [0, 1]
        """
        return (x - self._norm_mean3) / self._norm_std3

    def _normalize_pair(self, x: torch.Tensor) -> torch.Tensor:
        """
        Normalize 6-channel pairwise input.

        Input:
            x: [B, T, 6, H, W], values in [0, 1]
        """
        return (x - self._norm_mean6) / self._norm_std6

    # --------------------------------------------------------
    # Temporal helper functions
    # --------------------------------------------------------

    @staticmethod
    def _shift_time_any(x: torch.Tensor, delta: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Shift tensor along the temporal dimension.

        Input:
            x: [B, T, ...]

        Returns:
            shifted_x: [B, T, ...]
            valid:     [B, T]
        """
        b, t = x.shape[:2]

        shifted_x = x.new_zeros(x.shape)
        valid = torch.zeros((b, t), device=x.device, dtype=torch.bool)

        if delta == 0:
            return x, torch.ones((b, t), device=x.device, dtype=torch.bool)

        if delta > 0:
            shifted_x[:, :t - delta] = x[:, delta:]
            valid[:, :t - delta] = True
        else:
            d = -delta
            shifted_x[:, d:] = x[:, :t - d]
            valid[:, d:] = True

        return shifted_x, valid

    def _make_pair6_from_stage(
        self,
        frames_stage_norm: torch.Tensor,
        delta: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Build 6-channel pair images using temporal neighbors.

        Input:
            frames_stage_norm: [B, T, 3, H, W]

        Output:
            pair6: [B, T, 6, H, W]
            valid: [B, T]

        Chronological convention:
            delta < 0: pair = [neighbor, current]
            delta > 0: pair = [current, neighbor]
        """
        neighbor, valid = self._shift_time_any(frames_stage_norm, delta)

        if delta < 0:
            prev_frame = neighbor
            curr_frame = frames_stage_norm
        else:
            prev_frame = frames_stage_norm
            curr_frame = neighbor

        pair6 = torch.cat([prev_frame, curr_frame], dim=2)

        return pair6, valid

    # --------------------------------------------------------
    # Pairwise correction
    # --------------------------------------------------------

    def _correct_logits_with_pairwise_resnet(
        self,
        logits: torch.Tensor,
        alpha_vec: Optional[torch.Tensor],
        frames_stage_norm: torch.Tensor,
        labels_stage: torch.Tensor,
        deltas: Sequence[int] = (-2, -1, 1, 2),
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, int]]:
        """
        Correct stage logits with pairwise division predictions.

        Pairwise label convention:
            0: stay
            1: change

        Args:
            logits:            [B, T, C]
            alpha_vec:         [2], optional focal alpha for pairwise loss
            frames_stage_norm: [B, T, 3, H, W]
            labels_stage:      [B, T]
            deltas:            temporal offsets

        Returns:
            logits_corr:    [B, T, C]
            loss_div:       scalar
            rho_logits_adj: [B, T, 2]
            div_stats:      dict
        """

        def focal_loss_binary(
            logits_2: torch.Tensor,
            target_01: torch.Tensor,
            alpha: Optional[torch.Tensor] = None,
            gamma: float = 2.0,
            eps: float = 1e-12,
        ) -> torch.Tensor:
            log_probs = F.log_softmax(logits_2, dim=-1)
            probs = log_probs.exp()

            target_01 = target_01.long()

            log_pt = log_probs.gather(1, target_01.view(-1, 1)).squeeze(1)
            pt = probs.gather(1, target_01.view(-1, 1)).squeeze(1).clamp_min(eps)

            if alpha is None:
                alpha_t = 1.0
            else:
                alpha_t = alpha.to(
                    device=logits_2.device,
                    dtype=logits_2.dtype,
                ).gather(0, target_01)

            loss = -alpha_t * (1.0 - pt).pow(gamma) * log_pt

            return loss.sum()

        b, t, c = logits.shape
        dtype = logits.dtype

        contrib_sum = logits.new_zeros((b, t, c))
        count = logits.new_zeros((b, t, 1))

        loss_sum = logits.new_zeros(())
        n_valid_total = 0

        stay_idx = self.pairwise_stay_index

        div_total = 0
        div_correct = 0
        div_c0_total = 0
        div_c0_correct = 0
        div_c1_total = 0
        div_c1_correct = 0

        rho_logits_adj = None

        gamma = float(getattr(self, "div_focal_gamma", 2.0))

        for delta in deltas:
            neighbor_logits, valid = self._shift_time_any(logits, delta)

            if not valid.any():
                continue

            pair6, valid_pair = self._make_pair6_from_stage(frames_stage_norm, delta)

            if not torch.equal(valid, valid_pair):
                raise RuntimeError("valid mask mismatch between shifted logits and pairwise images.")

            bp, tp, c6, h, w = pair6.shape

            div_logits = self.pairwise_model(pair6.view(bp * tp, c6, h, w))
            div_logits = div_logits.view(b, t, 2)

            neighbor_label, _ = self._shift_time_any(labels_stage, delta)
            target = (labels_stage != neighbor_label).long()

            target_valid = target[valid]
            logits_valid = div_logits[valid]

            if target_valid.numel() > 0:
                loss_sum = loss_sum + focal_loss_binary(
                    logits_valid,
                    target_valid,
                    alpha=alpha_vec,
                    gamma=gamma,
                )

                n_valid_total += int(target_valid.numel())

                pred_valid = logits_valid.argmax(dim=-1)
                correct_mask = pred_valid == target_valid

                div_total += int(target_valid.numel())
                div_correct += int(correct_mask.sum().item())

                c0_mask = target_valid == 0
                c1_mask = target_valid == 1

                div_c0_total += int(c0_mask.sum().item())
                div_c1_total += int(c1_mask.sum().item())

                div_c0_correct += int((correct_mask & c0_mask).sum().item())
                div_c1_correct += int((correct_mask & c1_mask).sum().item())

            stay_prob = F.softmax(div_logits, dim=-1)[..., stay_idx]
            sign = (2.0 * stay_prob - 1.0).to(dtype).unsqueeze(-1)
            mask = valid.to(dtype).unsqueeze(-1)

            contrib_sum = contrib_sum + sign * neighbor_logits * mask
            count = count + mask

            if delta == -1:
                rho0 = div_logits.new_full((b, 1, 2), -30.0)
                rho0[:, :, stay_idx] = 0.0
                rho_logits_adj = torch.cat([rho0, div_logits[:, 1:, :]], dim=1)

        loss_div = loss_sum / max(1, n_valid_total)

        logits_corr = logits + contrib_sum / count.clamp_min(1.0)

        if rho_logits_adj is None:
            rho_logits_adj = logits.new_full((b, t, 2), -30.0)
            rho_logits_adj[:, :, stay_idx] = 0.0

        div_stats = {
            "total": div_total,
            "correct": div_correct,
            "class0_total": div_c0_total,
            "class0_correct": div_c0_correct,
            "class1_total": div_c1_total,
            "class1_correct": div_c1_correct,
        }

        return logits_corr, loss_div, rho_logits_adj, div_stats

    # --------------------------------------------------------
    # CRF and Viterbi
    # --------------------------------------------------------

    @staticmethod
    def _smooth_unary_on_class_dim(
        unary_log: torch.Tensor,
        normalize_valid: bool = True,
    ) -> torch.Tensor:
        b, t, c = unary_log.shape

        probs = unary_log.exp()
        x = probs.contiguous().view(b * t, 1, c)

        kernel = torch.tensor(
            [1, 3, 5, 3, 1],
            device=probs.device,
            dtype=probs.dtype,
        )

        weight = kernel.view(1, 1, 5)

        x_pad = F.pad(x, (2, 2), mode="constant", value=0.0)
        numerator = F.conv1d(x_pad, weight)

        if normalize_valid:
            ones = torch.ones_like(x)
            ones_pad = F.pad(ones, (2, 2), mode="constant", value=0.0)
            denominator = F.conv1d(ones_pad, weight).clamp_min(1e-12)
            probs_smooth = numerator / denominator
        else:
            probs_smooth = numerator / 13.0

        probs_smooth = probs_smooth.view(b, t, c)

        return probs_smooth.clamp_min(1e-12).log()

    @staticmethod
    def _build_time_varying_transition(
        rho_log: torch.Tensor,
        num_classes: int,
        stay_index: int = 0,
    ) -> torch.Tensor:
        """
        Build time-varying monotonic transition scores.

        Args:
            rho_log: [B, T, 2], log probabilities.
                     channel stay_index is stay probability.
                     the other channel is change probability.
        """
        b, t, _ = rho_log.shape
        c = num_classes

        neg_inf = -1e9

        if stay_index not in (0, 1):
            raise ValueError(f"stay_index must be 0 or 1, got {stay_index}")

        change_index = 1 - stay_index

        i = torch.arange(c, device=rho_log.device).view(c, 1)
        j = torch.arange(c, device=rho_log.device).view(1, c)

        eq_mask = j == i
        gt_mask = j > i

        rho_stay = rho_log[..., stay_index].view(b, t, 1, 1)
        rho_change = rho_log[..., change_index].view(b, t, 1, 1)

        transitions = torch.full(
            (b, t, c, c),
            neg_inf,
            device=rho_log.device,
            dtype=rho_log.dtype,
        )

        transitions[:, :, eq_mask] = rho_stay.expand(b, t, c, c)[:, :, eq_mask]
        transitions[:, :, gt_mask] = rho_change.expand(b, t, c, c)[:, :, gt_mask]

        return transitions

    @staticmethod
    def _crf_viterbi(
        unary: torch.Tensor,
        transitions: torch.Tensor,
    ) -> torch.Tensor:
        """
        Viterbi decoding for time-varying CRF.

        Args:
            unary:       [B, T, C]
            transitions: [B, T, C, C]

        Returns:
            y_hat: [B, T]
        """
        b, t, c = unary.shape

        dp = unary[:, 0, :]
        backpointers = []

        for step in range(1, t):
            scores = dp.unsqueeze(2) + transitions[:, step, :, :]
            best_prev = scores.argmax(dim=1)

            dp = unary[:, step, :] + scores.max(dim=1).values
            backpointers.append(best_prev)

        y_t = dp.argmax(dim=1)

        y_hat = [y_t]

        for step in reversed(range(t - 1)):
            y_t = backpointers[step].gather(1, y_t.view(b, 1)).squeeze(1)
            y_hat.append(y_t)

        y_hat = torch.stack(list(reversed(y_hat)), dim=1)

        return y_hat

    def crf_loss(
        self,
        unary: torch.Tensor,
        stage_labels: torch.Tensor,
        logits_pair: Optional[torch.Tensor] = None,
        rho_log: Optional[torch.Tensor] = None,
        stay_index: int = 0,
        enforce_log_unary: bool = True,
        enforce_log_rho: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Negative log-likelihood for monotonic CRF.

        Args:
            unary:        [B, T, C]
            stage_labels: [B, T]
            logits_pair:  optional pairwise logits
            rho_log:      optional pairwise log probabilities
        """
        unary = unary.float()

        b, t, c = unary.shape

        y = stage_labels.long()

        if y.shape != (b, t):
            raise ValueError(f"stage_labels must be [B,T]={b,t}, got {tuple(y.shape)}")

        if enforce_log_unary:
            unary = F.log_softmax(unary, dim=-1)

        if rho_log is None:
            if logits_pair is None:
                raise ValueError("Either logits_pair or rho_log must be provided.")
            rho_in = logits_pair
        else:
            rho_in = rho_log

        if rho_in.dim() == 2:
            n = rho_in.shape[0]

            if n == b * t:
                rho_bt = rho_in.view(b, t, 2)
            elif n == b * (t - 1):
                rho_bt = rho_in.view(b, t - 1, 2)
            else:
                raise ValueError(
                    f"rho/logits_pair has N={n}, expected {b*t} or {b*(t-1)}."
                )
        elif rho_in.dim() == 3:
            if rho_in.shape[0] != b or rho_in.shape[-1] != 2:
                raise ValueError(f"rho/logits_pair must be [B,T,2], got {tuple(rho_in.shape)}")
            rho_bt = rho_in
        else:
            raise ValueError(f"rho/logits_pair dim must be 2 or 3, got {rho_in.dim()}")

        rho_bt = rho_bt.float()

        tp = rho_bt.shape[1]

        if tp == t - 1:
            rho0 = rho_bt.new_full((b, 1, 2), -30.0)
            rho0[:, :, stay_index] = 0.0
            rho_bt = torch.cat([rho0, rho_bt], dim=1)
        elif tp != t:
            raise ValueError(f"rho/logits_pair temporal length {tp} is incompatible with T={t}.")

        if enforce_log_rho:
            rho_bt = F.log_softmax(rho_bt, dim=-1)

        transitions = self._build_time_varying_transition(
            rho_bt,
            num_classes=c,
            stay_index=stay_index,
        ).float()

        unary_gold = unary.gather(2, y.unsqueeze(-1)).squeeze(-1)
        score_gold = unary_gold.sum(dim=1)

        if t > 1:
            y_prev = y[:, :-1]
            y_curr = y[:, 1:]

            transitions_use = transitions[:, 1:, :, :]

            index = (y_prev * c + y_curr).view(b, t - 1, 1)
            transitions_flat = transitions_use.view(b, t - 1, c * c)

            trans_gold = transitions_flat.gather(2, index).squeeze(-1)
            score_gold = score_gold + trans_gold.sum(dim=1)

        alpha = unary[:, 0, :]

        for step in range(1, t):
            scores = alpha.unsqueeze(2) + transitions[:, step, :, :]
            alpha = unary[:, step, :] + torch.logsumexp(scores, dim=1)

        log_z = torch.logsumexp(alpha, dim=1)

        loss = ((log_z - score_gold) / t).mean()
        prob_gold = torch.exp(score_gold - log_z).detach()

        return loss, prob_gold

    def viterbi_decode(
        self,
        tag_sequence: torch.Tensor,
        transition_matrix: torch.Tensor,
        top_k: int = 1,
    ):
        """
        Standard Viterbi decoding with a fixed transition matrix.

        Args:
            tag_sequence:      [T, C]
            transition_matrix: [C, C]
        """
        transition_matrix = transition_matrix.to(tag_sequence.device)

        sequence_length, num_tags = tag_sequence.size()

        path_scores = [tag_sequence[0, :].unsqueeze(0)]
        path_indices = []

        for timestep in range(1, sequence_length):
            summed_potentials = path_scores[timestep - 1].unsqueeze(2) + transition_matrix
            summed_potentials = summed_potentials.view(-1, num_tags)

            max_k = min(summed_potentials.size(0), top_k)

            scores, paths = torch.topk(summed_potentials, k=max_k, dim=0)
            scores = tag_sequence[timestep, :] + scores

            path_scores.append(scores)
            path_indices.append(paths.squeeze())

        final_scores = path_scores[-1].view(-1)
        max_k = min(final_scores.size(0), top_k)

        viterbi_scores, best_paths = torch.topk(final_scores, k=max_k, dim=0)

        viterbi_paths = []

        for i in range(max_k):
            path = [best_paths[i]]

            for backward_timestep in reversed(path_indices):
                path.append(int(backward_timestep.view(-1)[path[-1]]))

            path.reverse()
            path = [p % num_tags for p in path]

            viterbi_paths.append(path)

        return viterbi_paths, viterbi_scores

    def viterbi(
        self,
        output: torch.Tensor,
        target: torch.Tensor,
        transition_matrix: torch.Tensor,
    ) -> torch.Tensor:
        pred = []

        for out_seq in output:
            probs = F.softmax(out_seq, dim=-1)
            pred_seqs, _ = self.viterbi_decode(
                torch.log(probs.clamp_min(1e-12)),
                torch.log(transition_matrix.to(output.device).clamp_min(1e-12)),
                top_k=1,
            )

            pred.append(torch.tensor(pred_seqs[0], device=target.device).unsqueeze(0))

        pred = torch.cat(pred, dim=0)

        return pred

    # --------------------------------------------------------
    # Forward
    # --------------------------------------------------------

    def forward(
        self,
        videos: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        epoch: int = 0,
        train: bool = True,
    ):
        """
        Args:
            videos: [B, T, 3, H, W], values in [0, 1]
            labels: [B, T]

        Training return:
            loss_main, logits, merged_labels, focal_loss, contrastive_loss

        Inference return:
            loss_main, pred_labels, labels, focal_loss
        """
        frames_stage = videos.float()
        labels_stage = labels

        if train:
            if labels_stage is None:
                raise ValueError("labels must be provided in training mode.")

            frames_stage_aug = self.augmentation(frames_stage)

            frames_stage_norm = self._normalize_stage(frames_stage)
            frames_stage_aug_norm = frames_stage_aug

            frames_stage_3d = frames_stage_norm.permute(0, 2, 1, 3, 4)
            frames_stage_aug_3d = frames_stage_aug_norm.permute(0, 2, 1, 3, 4)

            merged_x = torch.cat([frames_stage_3d, frames_stage_aug_3d], dim=0)
            merged_labels = torch.cat([labels_stage, labels_stage], dim=0)

            features = self.encoder(merged_x)

            logits = self.classification_head(
                features,
                use_diversification=True,
            )

            projections = self.projection_head(features)

            contrastive_loss = self.supervised_contrastive_loss(
                projections,
                merged_labels,
            )

            focal_loss = self.focal_loss(
                logits,
                merged_labels,
            )

            loss_main = 0.5 * (contrastive_loss + focal_loss)

            return loss_main, logits, merged_labels, focal_loss, contrastive_loss

        else:
            frames_stage_norm = self._normalize_stage(frames_stage)

            x = frames_stage_norm.permute(0, 2, 1, 3, 4)

            features = self.encoder(x)

            logits = self.classification_head(
                features,
                use_diversification=False,
            )

            if self.transmat is not None and labels_stage is not None:
                pred_labels = self.viterbi(logits, labels_stage, self.transmat)
            else:
                pred_labels = logits.argmax(dim=-1)

            if labels_stage is not None:
                focal_loss = self.focal_loss(logits, labels_stage)
            else:
                focal_loss = logits.new_zeros(())

            loss_main = focal_loss

            return loss_main, pred_labels, labels_stage, focal_loss