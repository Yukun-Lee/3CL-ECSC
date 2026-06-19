"""
Pairwise ResNet18 binary classifier for cell-division / stage-change detection.

Core idea:
    - Concatenate two RGB frames along the channel dimension.
    - Input shape: [B, 6, H, W]
    - Feed the 6-channel image into ResNet18.
    - Output binary logits for pairwise stage-change classification.

Label convention:
    - class 1: stay   / same stage
    - class 0: change / stage changed / division occurred

Note:
    During training, use raw logits with nn.CrossEntropyLoss.
    Do not apply softmax before CrossEntropyLoss.
"""

from __future__ import annotations

from typing import Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F


class PairwiseResNet18Binary(nn.Module):
    """
    ResNet18-based binary classifier for pairwise embryo frame classification.

    Parameters
    ----------
    pretrained : bool
        Whether to initialize ResNet18 with ImageNet pretrained weights.
    apply_softmax : bool
        If True, return probabilities instead of logits.
        Usually set to False during training.

    Input
    -----
    x : torch.Tensor
        Tensor with shape [B, 6, H, W], where the 6 channels are obtained by:
            x = torch.cat([frame_prev, frame_curr], dim=1)

    Output
    ------
    torch.Tensor
        If apply_softmax=False:
            logits with shape [B, 2]
        If apply_softmax=True:
            probabilities with shape [B, 2]
    """

    def __init__(self, pretrained: bool = True, apply_softmax: bool = False):
        super().__init__()

        self.apply_softmax = apply_softmax

        backbone = self._build_resnet18(pretrained=pretrained)
        self._modify_first_conv(backbone, pretrained=pretrained)
        self._replace_classifier(backbone)

        self.backbone = backbone

    @staticmethod
    def _build_resnet18(pretrained: bool) -> nn.Module:
        """
        Build ResNet18 with compatibility for different torchvision versions.
        """
        try:
            from torchvision.models import ResNet18_Weights, resnet18

            weights = ResNet18_Weights.DEFAULT if pretrained else None
            backbone = resnet18(weights=weights)
        except Exception:
            from torchvision.models import resnet18

            backbone = resnet18(pretrained=pretrained)

        return backbone

    @staticmethod
    def _modify_first_conv(backbone: nn.Module, pretrained: bool) -> None:
        """
        Modify the first convolution layer from 3 input channels to 6 input channels.

        Original:
            Conv2d(3, 64, kernel_size=7, stride=2, padding=3)

        Modified:
            Conv2d(6, 64, kernel_size=7, stride=2, padding=3)

        If pretrained=True, the original RGB weights are copied to both frame groups:
            channels 0-2: previous frame
            channels 3-5: current frame

        Each group is scaled by 0.5 to keep the activation magnitude stable.
        """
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
                old_weight = old_conv.weight.data

                new_conv.weight[:, 0:3, :, :].copy_(old_weight * 0.5)
                new_conv.weight[:, 3:6, :, :].copy_(old_weight * 0.5)
            else:
                nn.init.kaiming_normal_(
                    new_conv.weight,
                    mode="fan_out",
                    nonlinearity="relu",
                )

            if new_conv.bias is not None:
                nn.init.zeros_(new_conv.bias)

        backbone.conv1 = new_conv

    @staticmethod
    def _replace_classifier(backbone: nn.Module) -> None:
        """
        Replace the original ImageNet classifier with a binary classification head.
        """
        in_features = backbone.fc.in_features
        backbone.fc = nn.Linear(in_features, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.backbone(x)

        if self.apply_softmax:
            return F.softmax(logits, dim=1)

        return logits


def load_checkpoint(
    model: nn.Module,
    ckpt_path: str,
    device: str | torch.device = "cpu",
    strict: bool = True,
) -> nn.Module:
    """
    Load model weights from a checkpoint.

    The checkpoint can be:
        1. A pure state_dict.
        2. A dict containing one of:
            - "state_dict"
            - "model_state_dict"
            - "model"
            - "net"

    This function also removes the possible "module." prefix caused by
    DistributedDataParallel or DataParallel.

    Parameters
    ----------
    model : nn.Module
        Model to load weights into.
    ckpt_path : str
        Path to the checkpoint file.
    device : str or torch.device
        Device used for loading the checkpoint.
    strict : bool
        Whether to strictly enforce that the keys match.

    Returns
    -------
    nn.Module
        Model with loaded weights.
    """
    checkpoint = torch.load(ckpt_path, map_location=device)

    if isinstance(checkpoint, Mapping):
        state_dict = None

        for key in ["state_dict", "model_state_dict", "model", "net"]:
            if key in checkpoint and isinstance(checkpoint[key], Mapping):
                state_dict = checkpoint[key]
                break

        if state_dict is None:
            state_dict = checkpoint
    else:
        raise TypeError("Checkpoint should be a state_dict or a dict containing a state_dict.")

    state_dict = {
        key[7:] if key.startswith("module.") else key: value
        for key, value in state_dict.items()
    }

    model.load_state_dict(state_dict, strict=strict)

    return model