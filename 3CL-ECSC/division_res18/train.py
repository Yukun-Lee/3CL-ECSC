"""
Single-GPU training script for ResNet18 pairwise division prediction.

Task
----
Train a 6-channel ResNet18 binary classifier to determine whether two embryo
frames belong to the same cleavage stage or whether a stage change / division
has occurred between them.

Input
-----
Two RGB frames are concatenated along the channel dimension:

    pair = torch.cat([frame_ref, frame_curr], dim=0)  # [6, H, W]

Label convention
----------------
    class 0: stay / same stage
    class 1: change / division

Dataset format
--------------
Video frames:
    <video_root>/<video_dir>/*.jpeg

Stage annotations:
    <csv_root>/<video_dir>_phases.csv

Each CSV row:
    stage_name,start_frame,end_frame

Frame indices in CSV are 1-based and will be converted to 0-based indices.

Run example
-----------
python train_pairwise_resnet18.py \
    --video_root /path/to/frames_root \
    --csv_root /path/to/csv_root \
    --out_dir ./runs/pairwise_r18 \
    --device cuda:2 \
    --epochs 20 \
    --batch_size 64 \
    --lr 1e-5 \
    --weight_decay 1e-4 \
    --pretrained \
    --amp
"""

from __future__ import annotations

import argparse
import csv
import logging
import os
import random
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageFile
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

try:
    from tqdm import tqdm
except Exception:
    def tqdm(x, **kwargs):
        return x

from model import PairwiseResNet18Binary


ImageFile.LOAD_TRUNCATED_IMAGES = True


STAGE_MAPPING = {
    "t2": 0,
    "t3": 1,
    "t4": 2,
    "t5": 3,
    "t6": 4,
    "t7": 5,
    "t8": 6,
    "t9+": 7,
}


# =========================
# Basic utilities
# =========================

def seed_everything(seed: int) -> None:
    """
    Set random seeds for reproducibility.

    Note:
        cudnn.benchmark=True improves speed but does not guarantee strict
        deterministic behavior.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def fmt_pct(x: float) -> str:
    """
    Format a ratio as percentage.
    """
    return f"{x * 100.0:.2f}%"


def setup_logger(out_dir: Path, log_name: str = "train.log") -> logging.Logger:
    """
    Create a logger that writes both to console and to a log file.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / log_name

    logger = logging.getLogger("pairwise_r18")
    logger.setLevel(logging.INFO)
    logger.propagate = False

    logger.handlers.clear()

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = logging.FileHandler(str(log_path), mode="a", encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)

    stream_handler = logging.StreamHandler(stream=sys.stderr)
    stream_handler.setLevel(logging.INFO)
    stream_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)

    logger.info("Logging to %s", str(log_path))

    return logger


def read_video_list(list_path: Optional[str]) -> Optional[List[str]]:
    """
    Read video directory names from a split list file.

    Each line should contain one video directory name.
    """
    if not list_path:
        return None

    path = Path(list_path)

    if not path.exists():
        raise FileNotFoundError(f"Split list not found: {path}")

    video_dirs: List[str] = []

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            name = line.strip()
            if name:
                video_dirs.append(name)

    return video_dirs


def auto_split_video_dirs(
    video_root: str,
    seed: int = 42,
    train_size: float = 0.8,
    val_size: float = 0.1,
) -> Tuple[List[str], List[str], List[str]]:
    """
    Automatically split video directories into train / val / test sets.

    The split is performed at the video level to avoid data leakage.
    """
    all_video_dirs = sorted(
        d for d in os.listdir(video_root)
        if os.path.isdir(os.path.join(video_root, d))
    )

    if len(all_video_dirs) == 0:
        raise RuntimeError(f"No video directories found under: {video_root}")

    if len(all_video_dirs) < 3:
        raise RuntimeError(
            f"At least 3 video directories are required for auto split, "
            f"but got {len(all_video_dirs)}."
        )

    rng = random.Random(seed)
    rng.shuffle(all_video_dirs)

    n = len(all_video_dirs)

    n_train = int(round(n * train_size))
    n_val = int(round(n * val_size))

    n_train = max(1, min(n_train, n - 2))
    n_val = max(1, min(n_val, n - n_train - 1))

    train_dirs = all_video_dirs[:n_train]
    val_dirs = all_video_dirs[n_train:n_train + n_val]
    test_dirs = all_video_dirs[n_train + n_val:]

    return train_dirs, val_dirs, test_dirs


# =========================
# Dataset
# =========================

class EmbryoPairFrameDataset(Dataset):
    """
    Pairwise embryo frame dataset for training PairwiseResNet18Binary.

    Each sample contains:
        frames_pair : Tensor [6, H, W]
        labels_pair : LongTensor scalar

    Label convention:
        0: stay / same stage
        1: change / division

    Pair construction:
        Stay sample, label=0:
            (t-1, t), only when frame t-1 and frame t belong to the same stage.

        Change sample, label=1:
            One frame from previous stage y-1 paired with current frame t.

        Optional change sample, label=1:
            One frame from stage y-2 paired with current frame t.
    """

    def __init__(
        self,
        video_dirs: List[str],
        video_root: str,
        csv_root: str,
        transform=None,
        ignore_index: int = -100,
        hard_prob: float = 0.5,
        hard_window: int = 8,
        use_y2: bool = True,
        y2_prob: float = 0.5,
    ):
        self.video_dirs = list(video_dirs)
        self.video_root = str(video_root)
        self.csv_root = str(csv_root)
        self.transform = transform
        self.ignore_index = int(ignore_index)

        self.hard_prob = float(hard_prob)
        self.hard_window = int(hard_window)
        self.use_y2 = bool(use_y2)
        self.y2_prob = float(y2_prob)

        self.videos: List[Dict] = []
        self.pairs_index: List[Tuple[int, int, int, int]] = []

        self.stay_count = 0
        self.change_count = 0

        import bisect
        self._bisect = bisect

        self._build_index()

    def _build_index(self) -> None:
        logger = logging.getLogger("pairwise_r18")

        for video_dir in self.video_dirs:
            frame_files = self.get_sorted_frames(
                image_root=self.video_root,
                video_dir=video_dir,
                ext="*.jpeg",
            )

            if not frame_files:
                logger.warning("No frames found for video %s", video_dir)
                continue

            csv_file = os.path.join(self.csv_root, f"{video_dir}_phases.csv")

            if not os.path.exists(csv_file):
                logger.warning("CSV file not found for video %s: %s", video_dir, csv_file)
                continue

            labels, start_idx, end_idx = self.parse_stage_csv(csv_file, len(frame_files))

            start_idx = max(0, int(start_idx))
            end_idx = min(len(frame_files) - 1, int(end_idx))

            frame_files = frame_files[start_idx:end_idx + 1]
            labels = labels[start_idx:end_idx + 1]

            stage_to_indices: Dict[int, List[int]] = {}

            for t, y in enumerate(labels):
                y = int(y)

                if y < 0 or y == self.ignore_index:
                    continue

                stage_to_indices.setdefault(y, []).append(t)

            if len(stage_to_indices) == 0:
                logger.warning("No valid stage labels found for video %s", video_dir)
                continue

            video_index = len(self.videos)

            self.videos.append(
                {
                    "video_dir": video_dir,
                    "frame_files": frame_files,
                    "labels": labels,
                    "stage_to_indices": stage_to_indices,
                }
            )

            for t, y in enumerate(labels):
                y = int(y)

                if y < 0 or y == self.ignore_index:
                    continue

                # Stay pair: same stage, label=0.
                if t > 0:
                    y_prev = int(labels[t - 1])

                    if y_prev == y and y_prev >= 0 and y_prev != self.ignore_index:
                        self.pairs_index.append((video_index, t, t - 1, 0))
                        self.stay_count += 1

                # Change pair from stage y-1, label=1.
                prev_stage_indices = stage_to_indices.get(y - 1, [])

                if len(prev_stage_indices) > 0:
                    t_other = self._pick_negative_index(prev_stage_indices, t)
                    self.pairs_index.append((video_index, t, t_other, 1))
                    self.change_count += 1

                # Optional change pair from stage y-2, label=1.
                if self.use_y2 and random.random() < self.y2_prob:
                    prev_prev_stage_indices = stage_to_indices.get(y - 2, [])

                    if len(prev_prev_stage_indices) > 0:
                        k = min(10, len(prev_prev_stage_indices))
                        boundary_pool = prev_prev_stage_indices[-k:]

                        t_other = self._pick_negative_index(boundary_pool, t)
                        self.pairs_index.append((video_index, t, t_other, 1))
                        self.change_count += 1

        logger.info(
            "Built dataset | videos=%d | pairs=%d | stay=%d | change=%d",
            len(self.videos),
            len(self.pairs_index),
            self.stay_count,
            self.change_count,
        )

    def __len__(self) -> int:
        return len(self.pairs_index)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        video_index, t_curr, t_other, label = self.pairs_index[idx]

        video = self.videos[video_index]
        frame_files = video["frame_files"]

        x_other = self._load_frame(frame_files[t_other])
        x_curr = self._load_frame(frame_files[t_curr])

        frames_pair = torch.cat([x_other, x_curr], dim=0)

        return {
            "frames_pair": frames_pair,
            "labels_pair": torch.tensor(label, dtype=torch.long),
        }

    def _pick_negative_index(self, stage_indices: List[int], t: int) -> int:
        """
        Select one frame index from a previous stage.

        With probability hard_prob, sample from indices close to the current frame.
        Otherwise, sample randomly from the whole candidate list.
        """
        if random.random() >= self.hard_prob:
            return random.choice(stage_indices)

        pos = self._bisect.bisect_left(stage_indices, t)

        candidates = []

        for offset in range(-self.hard_window, self.hard_window + 1):
            j = pos + offset

            if 0 <= j < len(stage_indices):
                candidates.append(stage_indices[j])

        if len(candidates) == 0:
            return random.choice(stage_indices)

        return random.choice(candidates)

    def _load_frame(self, frame_path: str) -> torch.Tensor:
        image = Image.open(frame_path).convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        return image

    @staticmethod
    def get_frame_number(filename: str) -> int:
        match = re.search(r"RUN(\d+)", filename)

        return int(match.group(1)) if match else 0

    def get_sorted_frames(
        self,
        image_root: str,
        video_dir: str,
        ext: str = "*.jpeg",
    ) -> List[str]:
        import glob

        pattern = os.path.join(image_root, video_dir, ext)
        frame_files = glob.glob(pattern)

        return sorted(
            frame_files,
            key=lambda x: self.get_frame_number(os.path.basename(x)),
        )

    @staticmethod
    def parse_stage_csv(csv_path: str, total_frames: int):
        """
        Parse stage annotation CSV.

        Returns:
            stage_labels : np.ndarray, shape [total_frames]
            start        : first valid annotated frame index
            end          : last valid annotated frame index
        """
        stage_labels = -1 * np.ones(total_frames, dtype=np.int64)

        start = float("inf")
        end = float("-inf")

        with open(csv_path, "r", newline="") as f:
            reader = csv.reader(f)

            for row in reader:
                if len(row) < 3:
                    continue

                stage_name = row[0].strip()

                if stage_name not in STAGE_MAPPING:
                    continue

                start_frame = int(row[1]) - 1
                end_frame = int(row[2]) - 1

                start = min(start, start_frame)
                end = max(end, end_frame)

                start_frame = max(0, min(start_frame, total_frames - 1))
                end_frame = max(0, min(end_frame, total_frames - 1))

                stage_id = STAGE_MAPPING[stage_name]
                stage_labels[start_frame:end_frame + 1] = stage_id

        if start == float("inf"):
            start = 0

        if end == float("-inf"):
            end = total_frames - 1

        return stage_labels, int(start), int(end)


# =========================
# Metrics
# =========================

@dataclass
class RunningStats:
    loss_sum: float = 0.0
    n: int = 0
    correct: int = 0

    n_stay: int = 0
    n_change: int = 0
    c_stay: int = 0
    c_change: int = 0

    tp_stay: int = 0
    fp_stay: int = 0
    fn_stay: int = 0

    tp_change: int = 0
    fp_change: int = 0
    fn_change: int = 0

    def update(self, loss: float, logits: torch.Tensor, y: torch.Tensor) -> None:
        batch_size = int(y.numel())

        self.loss_sum += float(loss) * batch_size
        self.n += batch_size

        pred = logits.argmax(dim=1)
        correct_mask = pred == y

        self.correct += int(correct_mask.sum().item())

        y_stay = y == 0
        y_change = y == 1

        pred_stay = pred == 0
        pred_change = pred == 1

        self.n_stay += int(y_stay.sum().item())
        self.n_change += int(y_change.sum().item())

        self.c_stay += int((correct_mask & y_stay).sum().item())
        self.c_change += int((correct_mask & y_change).sum().item())

        self.tp_stay += int((pred_stay & y_stay).sum().item())
        self.fp_stay += int((pred_stay & y_change).sum().item())
        self.fn_stay += int((pred_change & y_stay).sum().item())

        self.tp_change += int((pred_change & y_change).sum().item())
        self.fp_change += int((pred_change & y_stay).sum().item())
        self.fn_change += int((pred_stay & y_change).sum().item())

    @staticmethod
    def _prf(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
        precision = tp / max(1, tp + fp)
        recall = tp / max(1, tp + fn)
        f1 = 2 * precision * recall / max(1e-12, precision + recall)

        return precision, recall, f1

    def results(self) -> Dict[str, float]:
        if self.n == 0:
            return {
                "loss": 0.0,
                "acc": 0.0,
                "acc_stay": 0.0,
                "acc_change": 0.0,
                "precision_stay": 0.0,
                "recall_stay": 0.0,
                "f1_stay": 0.0,
                "precision_change": 0.0,
                "recall_change": 0.0,
                "f1_change": 0.0,
                "macro_f1": 0.0,
                "n": 0.0,
                "n_stay": 0.0,
                "n_change": 0.0,
            }

        acc = self.correct / max(1, self.n)

        acc_stay = self.c_stay / max(1, self.n_stay)
        acc_change = self.c_change / max(1, self.n_change)

        p_stay, r_stay, f1_stay = self._prf(
            self.tp_stay,
            self.fp_stay,
            self.fn_stay,
        )

        p_change, r_change, f1_change = self._prf(
            self.tp_change,
            self.fp_change,
            self.fn_change,
        )

        macro_f1 = 0.5 * (f1_stay + f1_change)

        return {
            "loss": self.loss_sum / max(1, self.n),
            "acc": acc,
            "acc_stay": acc_stay,
            "acc_change": acc_change,
            "precision_stay": p_stay,
            "recall_stay": r_stay,
            "f1_stay": f1_stay,
            "precision_change": p_change,
            "recall_change": r_change,
            "f1_change": f1_change,
            "macro_f1": macro_f1,
            "n": float(self.n),
            "n_stay": float(self.n_stay),
            "n_change": float(self.n_change),
        }


def make_progress_postfix(results: Dict[str, float]) -> Dict[str, str]:
    return {
        "loss": f"{results['loss']:.4f}",
        "acc": fmt_pct(results["acc"]),
        "stay": fmt_pct(results["acc_stay"]),
        "change": fmt_pct(results["acc_change"]),
        "mf1": f"{results['macro_f1']:.4f}",
    }


# =========================
# Data transforms
# =========================

def make_transforms(img_size: int, is_train: bool):
    """
    Build image transforms.

    Normalization follows the ImageNet statistics used by torchvision pretrained
    ResNet models.
    """
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    )

    if is_train:
        return transforms.Compose(
            [
                transforms.Resize((img_size, img_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(
                    brightness=0.2,
                    contrast=0.2,
                    saturation=0.1,
                    hue=0.02,
                ),
                transforms.ToTensor(),
                normalize,
            ]
        )

    return transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            normalize,
        ]
    )


# =========================
# Train / evaluate
# =========================

@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    criterion: nn.Module,
    amp: bool,
    desc: str = "Val",
    leave: bool = False,
    logger: Optional[logging.Logger] = None,
    log_interval: int = 0,
) -> Dict[str, float]:
    model.eval()

    stats = RunningStats()

    pbar = tqdm(
        loader,
        desc=desc,
        total=len(loader),
        dynamic_ncols=True,
        leave=leave,
    )

    for step, batch in enumerate(pbar, start=1):
        x = batch["frames_pair"].to(device, non_blocking=True)
        y = batch["labels_pair"].to(device, non_blocking=True).long()

        with autocast(enabled=amp):
            logits = model(x)
            loss = criterion(logits, y)

        stats.update(loss.item(), logits, y)

        results = stats.results()
        pbar.set_postfix(**make_progress_postfix(results))

        if logger is not None and log_interval > 0 and step % log_interval == 0:
            log_running_metrics(logger, desc, step, len(loader), results)

    return stats.results()


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    scaler: GradScaler,
    amp: bool,
    grad_clip: float,
    desc: str = "Train",
    logger: Optional[logging.Logger] = None,
    log_interval: int = 0,
) -> Dict[str, float]:
    model.train()

    stats = RunningStats()

    pbar = tqdm(
        loader,
        desc=desc,
        total=len(loader),
        dynamic_ncols=True,
        leave=False,
    )

    for step, batch in enumerate(pbar, start=1):
        x = batch["frames_pair"].to(device, non_blocking=True)
        y = batch["labels_pair"].to(device, non_blocking=True).long()

        optimizer.zero_grad(set_to_none=True)

        with autocast(enabled=amp):
            logits = model(x)
            loss = criterion(logits, y)

        scaler.scale(loss).backward()

        if grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

        scaler.step(optimizer)
        scaler.update()

        stats.update(loss.item(), logits.detach(), y)

        results = stats.results()
        pbar.set_postfix(**make_progress_postfix(results))

        if logger is not None and log_interval > 0 and step % log_interval == 0:
            log_running_metrics(logger, desc, step, len(loader), results)

    return stats.results()


def log_running_metrics(
    logger: logging.Logger,
    desc: str,
    step: int,
    total_steps: int,
    results: Dict[str, float],
) -> None:
    logger.info(
        "%s step %d/%d | loss=%.4f acc=%s acc_stay=%s acc_change=%s macro_f1=%.4f",
        desc,
        step,
        total_steps,
        results["loss"],
        fmt_pct(results["acc"]),
        fmt_pct(results["acc_stay"]),
        fmt_pct(results["acc_change"]),
        results["macro_f1"],
    )


# =========================
# Checkpoint
# =========================

def save_ckpt(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: GradScaler,
    epoch: int,
    best_metric: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "epoch": epoch,
            "best_metric": best_metric,
            "state_dict": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
        },
        str(path),
    )


def load_ckpt(
    path: Path,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    scaler: Optional[GradScaler],
    device: torch.device,
) -> Tuple[int, float]:
    checkpoint = torch.load(str(path), map_location=device)

    model.load_state_dict(checkpoint["state_dict"], strict=True)

    if optimizer is not None and "optimizer" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])

    if scaler is not None and "scaler" in checkpoint:
        scaler.load_state_dict(checkpoint["scaler"])

    epoch = int(checkpoint.get("epoch", 0))
    best_metric = float(checkpoint.get("best_metric", 0.0))

    return epoch, best_metric


# =========================
# Argument parser
# =========================

def parse_args():
    parser = argparse.ArgumentParser()

    # Paths
    parser.add_argument("--video_root", type=str, required=True)
    parser.add_argument("--csv_root", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)

    # Split files
    parser.add_argument("--train_list", type=str, default="")
    parser.add_argument("--val_list", type=str, default="")
    parser.add_argument("--test_list", type=str, default="")

    # Logging
    parser.add_argument("--log_name", type=str, default="train.log")
    parser.add_argument("--log_interval", type=int, default=0)

    # Basic settings
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--img_size", type=int, default=224)

    # Training settings
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--resume", type=str, default="")

    # Pair sampling settings
    parser.add_argument("--hard_prob", type=float, default=0.5)
    parser.add_argument("--hard_window", type=int, default=8)
    parser.add_argument("--use_y2", action="store_true", default=True)
    parser.add_argument("--no_y2", dest="use_y2", action="store_false")
    parser.add_argument("--y2_prob", type=float, default=0.5)

    # Best model selection
    parser.add_argument(
        "--eval_metric",
        type=str,
        default="macro_f1",
        choices=["macro_f1", "acc", "f1_stay", "f1_change"],
    )

    return parser.parse_args()


# =========================
# DataLoader / model helpers
# =========================

def build_dataloaders(args, logger: logging.Logger):
    train_dirs = read_video_list(args.train_list)
    val_dirs = read_video_list(args.val_list)
    test_dirs = read_video_list(args.test_list)

    if train_dirs is None or val_dirs is None:
        train_dirs, val_dirs, auto_test_dirs = auto_split_video_dirs(
            args.video_root,
            seed=args.seed,
        )

        if test_dirs is None:
            test_dirs = auto_test_dirs

    logger.info(
        "Split sizes | train=%d val=%d test=%d",
        len(train_dirs),
        len(val_dirs),
        len(test_dirs) if test_dirs else 0,
    )

    train_transform = make_transforms(args.img_size, is_train=True)
    eval_transform = make_transforms(args.img_size, is_train=False)

    train_dataset = EmbryoPairFrameDataset(
        train_dirs,
        video_root=args.video_root,
        csv_root=args.csv_root,
        transform=train_transform,
        hard_prob=args.hard_prob,
        hard_window=args.hard_window,
        use_y2=args.use_y2,
        y2_prob=args.y2_prob,
    )

    val_dataset = EmbryoPairFrameDataset(
        val_dirs,
        video_root=args.video_root,
        csv_root=args.csv_root,
        transform=eval_transform,
        hard_prob=args.hard_prob,
        hard_window=args.hard_window,
        use_y2=args.use_y2,
        y2_prob=args.y2_prob,
    )

    if len(train_dataset) == 0:
        raise RuntimeError("Training dataset is empty. Please check video_root, csv_root, and stage annotations.")

    if len(val_dataset) == 0:
        raise RuntimeError("Validation dataset is empty. Please check video_root, csv_root, and stage annotations.")

    pin_memory = torch.cuda.is_available()

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        drop_last=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )

    test_loader = None

    if test_dirs and len(test_dirs) > 0:
        test_dataset = EmbryoPairFrameDataset(
            test_dirs,
            video_root=args.video_root,
            csv_root=args.csv_root,
            transform=eval_transform,
            hard_prob=args.hard_prob,
            hard_window=args.hard_window,
            use_y2=args.use_y2,
            y2_prob=args.y2_prob,
        )

        if len(test_dataset) > 0:
            test_loader = DataLoader(
                test_dataset,
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=args.num_workers,
                pin_memory=pin_memory,
                drop_last=False,
            )
        else:
            logger.warning("Test dataset is empty. Test evaluation will be skipped.")

    return train_loader, val_loader, test_loader, train_dataset


def build_class_weights(
    train_dataset: EmbryoPairFrameDataset,
    device: torch.device,
    logger: logging.Logger,
) -> Optional[torch.Tensor]:
    """
    Build inverse-frequency class weights.

    Label convention:
        class 0: stay
        class 1: change

    Therefore, the weight order must be:
        [weight_stay, weight_change]
    """
    counts = torch.tensor(
        [train_dataset.stay_count, train_dataset.change_count],
        dtype=torch.float32,
    )

    if counts.sum().item() == 0:
        logger.warning("No valid training samples found. Class weights are disabled.")
        return None

    freq = counts / counts.sum()
    inv = 1.0 / torch.sqrt(freq.clamp_min(1e-6))
    weights = inv / inv.mean()

    logger.info(
        "Train label counts | stay=%d change=%d | weights=%s",
        int(counts[0].item()),
        int(counts[1].item()),
        weights.tolist(),
    )

    return weights.to(device)


# =========================
# Logging helpers
# =========================

def log_epoch_summary(
    logger: logging.Logger,
    epoch: int,
    train_results: Dict[str, float],
    val_results: Dict[str, float],
    eval_metric: str,
    best_metric: float,
    improved: bool,
) -> None:
    logger.info(
        "Epoch %03d | "
        "train loss=%.4f acc=%s stay=%s change=%s macro_f1=%.4f | "
        "val loss=%.4f acc=%s stay=%s change=%s macro_f1=%.4f | "
        "best_%s=%.6f %s",
        epoch,
        train_results["loss"],
        fmt_pct(train_results["acc"]),
        fmt_pct(train_results["acc_stay"]),
        fmt_pct(train_results["acc_change"]),
        train_results["macro_f1"],
        val_results["loss"],
        fmt_pct(val_results["acc"]),
        fmt_pct(val_results["acc_stay"]),
        fmt_pct(val_results["acc_change"]),
        val_results["macro_f1"],
        eval_metric,
        best_metric,
        "*" if improved else "",
    )


def log_test_summary(
    logger: logging.Logger,
    title: str,
    results: Dict[str, float],
) -> None:
    logger.info(
        "%s | loss=%.4f acc=%s acc_stay=%s acc_change=%s "
        "macro_f1=%.4f f1_stay=%.4f f1_change=%.4f "
        "(n_stay=%d, n_change=%d)",
        title,
        results["loss"],
        fmt_pct(results["acc"]),
        fmt_pct(results["acc_stay"]),
        fmt_pct(results["acc_change"]),
        results["macro_f1"],
        results["f1_stay"],
        results["f1_change"],
        int(results["n_stay"]),
        int(results["n_change"]),
    )


# =========================
# Main
# =========================

def main() -> None:
    args = parse_args()

    out_dir = Path(args.out_dir)
    logger = setup_logger(out_dir, args.log_name)

    logger.info("Run args: %s", vars(args))

    seed_everything(args.seed)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this training script.")

    device = torch.device(args.device)

    train_loader, val_loader, test_loader, train_dataset = build_dataloaders(
        args,
        logger,
    )

    model = PairwiseResNet18Binary(
        pretrained=args.pretrained,
        apply_softmax=False,
    ).to(device)

    class_weights = build_class_weights(train_dataset, device, logger)

    criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    scaler = GradScaler(enabled=args.amp)

    start_epoch = 0
    best_metric = -1.0
    best_test_results = None

    if args.resume:
        ckpt_path = Path(args.resume)

        if ckpt_path.exists():
            start_epoch, best_metric = load_ckpt(
                ckpt_path,
                model,
                optimizer,
                scaler,
                device,
            )

            start_epoch += 1

            logger.info(
                "Resumed from %s | start_epoch=%d | best_metric=%.6f",
                str(ckpt_path),
                start_epoch,
                best_metric,
            )
        else:
            logger.warning("Resume checkpoint not found: %s", str(ckpt_path))

    for epoch in range(start_epoch, args.epochs):
        train_results = train_one_epoch(
            model=model,
            loader=train_loader,
            device=device,
            optimizer=optimizer,
            criterion=criterion,
            scaler=scaler,
            amp=args.amp,
            grad_clip=args.grad_clip,
            desc=f"Train {epoch + 1}/{args.epochs}",
            logger=logger,
            log_interval=args.log_interval,
        )

        val_results = evaluate(
            model=model,
            loader=val_loader,
            device=device,
            criterion=criterion,
            amp=args.amp,
            desc=f"Val   {epoch + 1}/{args.epochs}",
            leave=False,
            logger=logger,
            log_interval=args.log_interval,
        )

        current_metric = val_results[args.eval_metric]
        improved = current_metric > best_metric

        if improved:
            best_metric = current_metric

            save_ckpt(
                out_dir / "best.pt",
                model,
                optimizer,
                scaler,
                epoch,
                best_metric,
            )

            if test_loader is not None:
                load_ckpt(
                    out_dir / "best.pt",
                    model,
                    optimizer=None,
                    scaler=None,
                    device=device,
                )

                test_results = evaluate(
                    model=model,
                    loader=test_loader,
                    device=device,
                    criterion=criterion,
                    amp=args.amp,
                    desc=f"Test(best@{epoch:03d})",
                    leave=False,
                    logger=logger,
                    log_interval=args.log_interval,
                )

                best_test_results = test_results
                log_test_summary(logger, "Test(best)", test_results)

        save_ckpt(
            out_dir / "last.pt",
            model,
            optimizer,
            scaler,
            epoch,
            best_metric,
        )

        log_epoch_summary(
            logger=logger,
            epoch=epoch,
            train_results=train_results,
            val_results=val_results,
            eval_metric=args.eval_metric,
            best_metric=best_metric,
            improved=improved,
        )

    logger.info(
        "Training done | best_%s=%.6f | checkpoints saved in %s",
        args.eval_metric,
        best_metric,
        str(out_dir),
    )

    if best_test_results is not None:
        log_test_summary(logger, "Best-val test summary", best_test_results)

    if test_loader is not None:
        best_path = out_dir / "best.pt"

        if best_path.exists():
            load_ckpt(
                best_path,
                model,
                optimizer=None,
                scaler=None,
                device=device,
            )

            final_test_results = evaluate(
                model=model,
                loader=test_loader,
                device=device,
                criterion=criterion,
                amp=args.amp,
                desc="Test(final_best)",
                leave=False,
                logger=logger,
                log_interval=args.log_interval,
            )

            log_test_summary(logger, "Test(final)", final_test_results)


if __name__ == "__main__":
    main()