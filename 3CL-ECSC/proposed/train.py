from __future__ import annotations

import argparse
import csv
import datetime
import glob
import os
import random
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from PIL import Image, ImageFile
from sklearn.model_selection import train_test_split
from torch.amp import autocast
from torch.cuda.amp import GradScaler
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim.swa_utils import AveragedModel, SWALR
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
from torchvision import transforms
from tqdm import tqdm

import models


ImageFile.LOAD_TRUNCATED_IMAGES = True


# ============================================================
# Constants
# ============================================================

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

CLASS_NAMES = ["t2", "t3", "t4", "t5", "t6", "t7", "t8", "t9+"]


# ============================================================
# DDP utilities
# ============================================================

def ddp_setup() -> int:
    """
    Initialize DDP under torchrun.

    Returns:
        local_rank: GPU index used by current process.
    """
    local_rank = int(os.environ["LOCAL_RANK"])

    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")

    return local_rank


def ddp_cleanup() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def is_dist_avail_and_initialized() -> bool:
    return dist.is_available() and dist.is_initialized()


def get_rank() -> int:
    return dist.get_rank() if is_dist_avail_and_initialized() else 0


def get_world_size() -> int:
    return dist.get_world_size() if is_dist_avail_and_initialized() else 1


def is_main_process() -> bool:
    return get_rank() == 0


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = True


def reduce_tensor_sum(x: torch.Tensor) -> torch.Tensor:
    """
    All-reduce tensor by sum under DDP.
    """
    if is_dist_avail_and_initialized():
        dist.all_reduce(x, op=dist.ReduceOp.SUM)
    return x


# ============================================================
# Dataset
# ============================================================

class EmbryoVideoDataset(Dataset):
    """
    Dataset for embryo video sequence classification.

    Each sample:
        frames: [T, 3, H, W]
        labels: [T]

    Sampling:
        - Training: variable stride near stage boundaries.
        - Validation/Test: fixed stride.
    """

    def __init__(
        self,
        video_dirs: List[str],
        video_root: str,
        csv_root: str,
        num_frames: int = 10,
        transform=None,
        is_train: bool = True,
        stride1: int = 4,
        stride2: int = 0,
    ):
        self.video_dirs = list(video_dirs)
        self.video_root = str(video_root)
        self.csv_root = str(csv_root)

        self.num_frames = int(num_frames)
        self.transform = transform
        self.is_train = bool(is_train)

        self.stride1 = int(stride1)
        self.stride2 = int(stride2)

        self.video_data: List[Dict] = []
        self.class_counts = np.zeros(len(STAGE_MAPPING), dtype=np.int64)

        self._build_index()

    def _build_index(self) -> None:
        for video_dir in self.video_dirs:
            frame_files = self.get_sorted_frames(
                image_root=self.video_root,
                video_dir=video_dir,
                ext="*.jpeg",
            )

            if not frame_files:
                continue

            csv_file = os.path.join(self.csv_root, f"{video_dir}_phases.csv")

            if not os.path.exists(csv_file):
                print(f"Warning: CSV file not found for video {video_dir}: {csv_file}")
                continue

            stage_labels, start_idx, end_idx, boundaries = self.parse_stage_csv(
                csv_file,
                total_frames=len(frame_files),
            )

            start_idx = max(0, int(start_idx))
            end_idx = min(len(frame_files), int(end_idx) + 1)

            frame_files = frame_files[start_idx:end_idx]
            stage_labels = stage_labels[start_idx:end_idx]

            # convert absolute boundaries to local indices after cropping
            boundaries = [b - start_idx for b in boundaries if start_idx <= b < end_idx]
            boundaries = sorted(boundaries)

            self._sample_video_sequences(
                frame_files=frame_files,
                stage_labels=stage_labels,
                boundaries=boundaries,
            )

            for label in stage_labels:
                if 0 <= label < len(STAGE_MAPPING):
                    self.class_counts[label] += 1

    def _sample_video_sequences(
        self,
        frame_files: List[str],
        stage_labels: np.ndarray,
        boundaries: List[int],
    ) -> None:
        total_frames = len(frame_files)

        if total_frames < self.num_frames:
            return

        start = 0
        boundary_idx = 0
        num_boundaries = len(boundaries)

        while start + self.num_frames <= total_frames:
            end = start + self.num_frames

            self.video_data.append(
                {
                    "frame_files": frame_files[start:end],
                    "labels": stage_labels[start:end],
                }
            )

            if (
                self.stride2 > 0
                and num_boundaries > 0
                and boundary_idx < num_boundaries
            ):
                current_boundary = boundaries[boundary_idx]

                if start > current_boundary and boundary_idx < num_boundaries - 1:
                    boundary_idx += 1
                    current_boundary = boundaries[boundary_idx]

                if current_boundary - 10 <= start <= current_boundary:
                    start += self.stride2
                else:
                    start += self.stride1
            else:
                start += self.stride1

        # Add the final window to cover the video tail.
        final_start = total_frames - self.num_frames
        final_end = total_frames

        if final_start >= 0:
            last_frame_files = frame_files[final_start:final_end]
            last_labels = stage_labels[final_start:final_end]

            if len(last_frame_files) == self.num_frames:
                self.video_data.append(
                    {
                        "frame_files": last_frame_files,
                        "labels": last_labels,
                    }
                )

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
        frame_pattern = os.path.join(image_root, video_dir, ext)
        frame_files = glob.glob(frame_pattern)

        if not frame_files:
            print(f"Warning: no {ext} files found under {os.path.join(image_root, video_dir)}")
            return []

        return sorted(
            frame_files,
            key=lambda x: self.get_frame_number(os.path.basename(x)),
        )

    @staticmethod
    def parse_stage_csv(
        csv_path: str,
        total_frames: int,
    ) -> Tuple[np.ndarray, int, int, List[int]]:
        """
        Parse stage CSV and return frame-level labels.

        Returns:
            stage_labels: [total_frames]
            start: first valid annotated frame
            end: last valid annotated frame
            boundaries: start frame of each stage except the first one
        """
        stage_labels = -1 * np.ones(total_frames, dtype=np.int64)

        start = float("inf")
        end = float("-inf")

        boundaries = []
        first_stage = True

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

                if first_stage:
                    first_stage = False
                else:
                    boundaries.append(start_frame)

        if start == float("inf"):
            start = 0

        if end == float("-inf"):
            end = total_frames - 1

        return stage_labels, int(start), int(end), boundaries

    def __len__(self) -> int:
        return len(self.video_data)

    def __getitem__(self, idx: int):
        sample = self.video_data[idx]

        frame_files = sample["frame_files"]
        labels = sample["labels"]

        frames = []

        for file_path in frame_files:
            image = Image.open(file_path).convert("RGB")

            if self.transform is not None:
                image = self.transform(image)

            frames.append(image)

        frames = torch.stack(frames, dim=0)
        labels = torch.tensor(labels, dtype=torch.long)

        return frames, labels

    def get_class_weights(
        self,
        smooth_eps: float = 1e-6,
        weak_class_indices=(1, 3, 4, 5),
        weak_boost: float = 1.25,
        min_w: float = 0.7,
        max_w: float = 2.0,
        power: float = 1.0,
    ) -> torch.Tensor:
        class_counts = torch.as_tensor(self.class_counts, dtype=torch.float32)
        safe_counts = torch.clamp(class_counts, min=1.0)

        freq = safe_counts / safe_counts.sum()

        weights = (1.0 / torch.sqrt(freq + smooth_eps)) ** power
        weights = weights / weights.mean()

        if weak_class_indices is not None and weak_boost is not None:
            for idx in weak_class_indices:
                if 0 <= idx < weights.numel():
                    weights[idx] *= weak_boost

        weights = weights.clamp(min=min_w, max=max_w)
        weights = weights / weights.mean()

        return weights


# ============================================================
# Transition matrix
# ============================================================

def get_label_mapping() -> Dict[str, int]:
    return STAGE_MAPPING.copy()


def get_frame_level_gt(csv_root: str, video_name: str) -> np.ndarray:
    """
    Read or generate frame-level ground truth labels for one video.
    """
    target_path = os.path.join(csv_root, f"{video_name}_targ.csv")
    csv_path = os.path.join(csv_root, f"{video_name}_phases.csv")

    if os.path.exists(target_path):
        gt = np.genfromtxt(target_path)
        return gt.astype(int)

    phases = np.genfromtxt(csv_path, dtype=str, delimiter=",")

    if phases.ndim == 1:
        phases = phases[None, :]

    last_frame = int(phases[-1, -1])
    gt = np.zeros(last_frame + 1, dtype=np.int64) - 1

    for phase in phases:
        label_name = phase[0]

        if label_name not in STAGE_MAPPING:
            continue

        start = int(phase[1])
        end = int(phase[2])

        gt[start:end + 1] = STAGE_MAPPING[label_name]

    np.savetxt(target_path, gt)

    return gt.astype(int)


def compute_transition_matrix(
    video_dirs: List[str],
    csv_root: str,
    num_classes: int,
    ignore_index: int = -1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute transition matrix and class priors from frame-level labels.
    """
    trans_mat = torch.zeros((num_classes, num_classes), dtype=torch.float32)
    priors = torch.zeros((num_classes,), dtype=torch.float32)

    for video_dir in video_dirs:
        video_name = os.path.basename(video_dir)
        target = get_frame_level_gt(csv_root, video_name)

        for y in target:
            if y == ignore_index:
                continue

            if 0 <= y < num_classes:
                priors[y] += 1

        for i in range(len(target) - 1):
            a = int(target[i])
            b = int(target[i + 1])

            if a == ignore_index or b == ignore_index:
                continue

            if 0 <= a < num_classes and 0 <= b < num_classes:
                trans_mat[a, b] += 1

    trans_prob = trans_mat / trans_mat.sum(dim=1, keepdim=True).clamp_min(1e-12)
    prior_prob = priors / priors.sum().clamp_min(1e-12)

    return trans_prob, prior_prob


# ============================================================
# DataLoader
# ============================================================

def create_data_loaders(
    video_root: str,
    csv_root: str,
    num_frames: int = 10,
    batch_size: int = 8,
    train_size: float = 0.8,
    val_size: float = 0.1,
    test_size: float = 0.1,
    random_state: int = 42,
    num_workers: int = 8,
    pin_memory: bool = True,
    distributed: bool = False,
    rank: int = 0,
    world_size: int = 1,
    drop_last: bool = True,
    val_on_rank0_only: bool = True,
    timeout_sec: int = 0,
    prefetch_factor: int = 2,
):
    all_video_dirs = sorted(
        d for d in os.listdir(video_root)
        if os.path.isdir(os.path.join(video_root, d))
    )

    if len(all_video_dirs) == 0:
        raise RuntimeError(f"No video directories found under {video_root}")

    temp_size = val_size + test_size

    train_dirs, temp_dirs = train_test_split(
        all_video_dirs,
        test_size=temp_size,
        random_state=random_state,
    )

    test_ratio_in_temp = test_size / temp_size

    val_dirs, test_dirs = train_test_split(
        temp_dirs,
        test_size=test_ratio_in_temp,
        random_state=random_state,
    )

    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
        ]
    )

    train_dataset = EmbryoVideoDataset(
        train_dirs,
        video_root=video_root,
        csv_root=csv_root,
        num_frames=num_frames,
        transform=transform,
        is_train=True,
        stride1=4,
        stride2=1,
    )

    val_dataset = EmbryoVideoDataset(
        val_dirs,
        video_root=video_root,
        csv_root=csv_root,
        num_frames=num_frames,
        transform=transform,
        is_train=False,
        stride1=4,
        stride2=0,
    )

    test_dataset = EmbryoVideoDataset(
        test_dirs,
        video_root=video_root,
        csv_root=csv_root,
        num_frames=num_frames,
        transform=transform,
        is_train=False,
        stride1=4,
        stride2=0,
    )

    if len(train_dataset) == 0:
        raise RuntimeError("Training dataset is empty.")

    if len(val_dataset) == 0:
        raise RuntimeError("Validation dataset is empty.")

    class_weights = train_dataset.get_class_weights()

    loader_kwargs = {
        "num_workers": num_workers,
        "pin_memory": pin_memory,
    }

    if num_workers > 0:
        loader_kwargs.update(
            {
                "persistent_workers": True,
                "prefetch_factor": prefetch_factor,
                "timeout": timeout_sec,
            }
        )
    else:
        loader_kwargs.update(
            {
                "persistent_workers": False,
                "timeout": 0,
            }
        )

    train_sampler = None
    val_sampler = None
    test_sampler = None

    if distributed:
        train_sampler = DistributedSampler(
            train_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            drop_last=drop_last,
        )

        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            sampler=train_sampler,
            shuffle=False,
            drop_last=drop_last,
            **loader_kwargs,
        )

        if val_on_rank0_only:
            val_loader = DataLoader(
                val_dataset,
                batch_size=batch_size,
                shuffle=False,
                drop_last=False,
                **loader_kwargs,
            )

            test_loader = DataLoader(
                test_dataset,
                batch_size=batch_size,
                shuffle=False,
                drop_last=False,
                **loader_kwargs,
            )
        else:
            val_sampler = DistributedSampler(
                val_dataset,
                num_replicas=world_size,
                rank=rank,
                shuffle=False,
                drop_last=False,
            )

            test_sampler = DistributedSampler(
                test_dataset,
                num_replicas=world_size,
                rank=rank,
                shuffle=False,
                drop_last=False,
            )

            val_loader = DataLoader(
                val_dataset,
                batch_size=batch_size,
                sampler=val_sampler,
                shuffle=False,
                drop_last=False,
                **loader_kwargs,
            )

            test_loader = DataLoader(
                test_dataset,
                batch_size=batch_size,
                sampler=test_sampler,
                shuffle=False,
                drop_last=False,
                **loader_kwargs,
            )

    else:
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            drop_last=drop_last,
            **loader_kwargs,
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            drop_last=False,
            **loader_kwargs,
        )

        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            drop_last=False,
            **loader_kwargs,
        )

    return (
        train_loader,
        val_loader,
        test_loader,
        class_weights,
        train_sampler,
        val_sampler,
        test_sampler,
        train_dirs,
        val_dirs,
        test_dirs,
    )


# ============================================================
# Metrics
# ============================================================

def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def transition_accuracy_counts(
    labels_2d: torch.Tensor,
    preds_2d: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Count correct transition-frame predictions.

    A transition frame is position t where label[t] != label[t-1].
    """
    if labels_2d.ndim != 2 or preds_2d.ndim != 2:
        zero = torch.tensor(0.0, device=labels_2d.device)
        return zero, zero

    trans_mask = labels_2d[:, 1:] != labels_2d[:, :-1]
    trans_correct = (preds_2d[:, 1:] == labels_2d[:, 1:]) & trans_mask

    return trans_correct.sum().float(), trans_mask.sum().float()


def update_stage_metrics(
    preds: torch.Tensor,
    labels: torch.Tensor,
    num_classes: int,
    stats: Dict[str, torch.Tensor],
) -> None:
    preds_flat = preds.reshape(-1).long()
    labels_flat = labels.reshape(-1).long()

    valid_mask = labels_flat >= 0
    preds_flat = preds_flat[valid_mask]
    labels_flat = labels_flat[valid_mask]

    stats["total"] += labels_flat.numel()
    stats["correct"] += (preds_flat == labels_flat).sum().float()

    for c in range(num_classes):
        pred_is_c = preds_flat == c
        label_is_c = labels_flat == c

        stats["tp"][c] += (pred_is_c & label_is_c).sum().float()
        stats["fp"][c] += (pred_is_c & (~label_is_c)).sum().float()
        stats["fn"][c] += ((~pred_is_c) & label_is_c).sum().float()
        stats["support"][c] += label_is_c.sum().float()


def build_empty_stats(device: torch.device, num_classes: int) -> Dict[str, torch.Tensor]:
    return {
        "loss_sum": torch.tensor(0.0, device=device),
        "focal_loss_sum": torch.tensor(0.0, device=device),
        "con_loss_sum": torch.tensor(0.0, device=device),
        "sample_count": torch.tensor(0.0, device=device),

        "correct": torch.tensor(0.0, device=device),
        "total": torch.tensor(0.0, device=device),

        "tp": torch.zeros(num_classes, device=device),
        "fp": torch.zeros(num_classes, device=device),
        "fn": torch.zeros(num_classes, device=device),
        "support": torch.zeros(num_classes, device=device),

        "trans_correct": torch.tensor(0.0, device=device),
        "trans_total": torch.tensor(0.0, device=device),
    }


def reduce_stats(stats: Dict[str, torch.Tensor]) -> None:
    if not is_dist_avail_and_initialized():
        return

    for value in stats.values():
        reduce_tensor_sum(value)


def finalize_metrics(stats: Dict[str, torch.Tensor]) -> Dict:
    eps = 1e-12

    total_loss = (stats["loss_sum"] / (stats["sample_count"] + eps)).item()
    focal_loss = (stats["focal_loss_sum"] / (stats["sample_count"] + eps)).item()
    con_loss = (stats["con_loss_sum"] / (stats["sample_count"] + eps)).item()

    accuracy = (stats["correct"] / (stats["total"] + eps)).item()

    tp = stats["tp"]
    fp = stats["fp"]
    fn = stats["fn"]
    support = stats["support"]

    f1_per_class = (2 * tp) / (2 * tp + fp + fn + eps)
    weighted_f1 = ((f1_per_class * support).sum() / (support.sum() + eps)).item()

    transition_accuracy = (
        stats["trans_correct"] / (stats["trans_total"] + eps)
    ).item() if stats["trans_total"].item() > 0 else 0.0

    class_acc = {}
    for idx, name in enumerate(CLASS_NAMES):
        class_acc[name] = (tp[idx] / (support[idx] + eps)).item()

    return {
        "total_loss": total_loss,
        "loss": total_loss,
        "focal_loss": focal_loss,
        "con_loss": con_loss,
        "division_loss": 0.0,
        "crf_loss": 0.0,

        "accuracy": accuracy,
        "weighted_f1": weighted_f1,
        "transition_accuracy": transition_accuracy,
        "f1_per_class": f1_per_class.detach().cpu().numpy(),
        "class_acc": class_acc,

        "predictions": None,
        "labels": None,
        "misclassified_samples": [],
        "total_errors": 0,
    }


# ============================================================
# Train / evaluate
# ============================================================

def train_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: GradScaler,
    device: torch.device,
    epoch: int,
    num_epochs: int,
) -> Dict:
    model.train()

    rank0 = is_main_process()
    num_classes = len(CLASS_NAMES)

    stats = build_empty_stats(device, num_classes)

    iterable = train_loader

    if rank0:
        iterable = tqdm(
            train_loader,
            desc=f"Train Epoch {epoch + 1}/{num_epochs}",
            unit="batch",
        )

    for videos, labels in iterable:
        videos = videos.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with autocast(device_type="cuda", dtype=torch.float16):
            loss_main, logits, labels_2d, focal_loss, con_loss = model(
                videos,
                labels,
                epoch=epoch,
                train=True,
            )

        scaler.scale(loss_main).backward()
        scaler.step(optimizer)
        scaler.update()

        with torch.no_grad():
            preds = logits.argmax(dim=-1)

            batch_count = torch.tensor(
                float(labels_2d.numel()),
                device=device,
                dtype=torch.float32,
            )

            stats["loss_sum"] += loss_main.detach().float() * batch_count

            if focal_loss is not None:
                stats["focal_loss_sum"] += focal_loss.detach().float() * batch_count

            if con_loss is not None:
                stats["con_loss_sum"] += con_loss.detach().float() * batch_count

            stats["sample_count"] += batch_count

            update_stage_metrics(
                preds=preds,
                labels=labels_2d,
                num_classes=num_classes,
                stats=stats,
            )

            trans_correct, trans_total = transition_accuracy_counts(
                labels_2d.long(),
                preds.long(),
            )

            stats["trans_correct"] += trans_correct
            stats["trans_total"] += trans_total

        if rank0 and hasattr(iterable, "set_postfix"):
            cur_loss = (stats["loss_sum"] / (stats["sample_count"] + 1e-12)).item()
            cur_acc = (stats["correct"] / (stats["total"] + 1e-12)).item()

            iterable.set_postfix(
                loss=f"{cur_loss:.4f}",
                acc=f"{cur_acc * 100:.2f}%",
            )

    reduce_stats(stats)

    return finalize_metrics(stats)


@torch.no_grad()
def evaluate_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    epoch: int,
    num_epochs: int,
    split_name: str = "Val",
) -> Optional[Dict]:
    model.eval()

    # In the current training strategy, only rank 0 evaluates.
    if is_dist_avail_and_initialized() and not is_main_process():
        return None

    infer_model = model.module if hasattr(model, "module") else model
    num_classes = len(CLASS_NAMES)

    stats = build_empty_stats(device, num_classes)

    all_preds = []
    all_labels = []

    progress_bar = tqdm(
        loader,
        desc=f"{split_name} Epoch {epoch + 1}/{num_epochs}",
        unit="batch",
    )

    for videos, labels in progress_bar:
        videos = videos.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with autocast(device_type="cuda", dtype=torch.float16):
            loss_main, preds, labels_2d, focal_loss = infer_model(
                videos,
                labels,
                epoch=epoch,
                train=False,
            )

        batch_count = torch.tensor(
            float(labels_2d.numel()),
            device=device,
            dtype=torch.float32,
        )

        stats["loss_sum"] += loss_main.detach().float() * batch_count

        if focal_loss is not None:
            stats["focal_loss_sum"] += focal_loss.detach().float() * batch_count

        stats["sample_count"] += batch_count

        update_stage_metrics(
            preds=preds,
            labels=labels_2d,
            num_classes=num_classes,
            stats=stats,
        )

        trans_correct, trans_total = transition_accuracy_counts(
            labels_2d.long(),
            preds.long(),
        )

        stats["trans_correct"] += trans_correct
        stats["trans_total"] += trans_total

        all_preds.append(preds.reshape(-1).detach().cpu().numpy())
        all_labels.append(labels_2d.reshape(-1).detach().cpu().numpy())

        cur_loss = (stats["loss_sum"] / (stats["sample_count"] + 1e-12)).item()
        cur_acc = (stats["correct"] / (stats["total"] + 1e-12)).item()

        progress_bar.set_postfix(
            loss=f"{cur_loss:.4f}",
            acc=f"{cur_acc * 100:.2f}%",
        )

    metrics = finalize_metrics(stats)

    metrics["predictions"] = np.concatenate(all_preds).flatten() if all_preds else np.array([])
    metrics["labels"] = np.concatenate(all_labels).flatten() if all_labels else np.array([])

    return metrics


# ============================================================
# Logging and plotting
# ============================================================

def to_percent(x) -> float:
    x = float(x)
    return x * 100.0 if x <= 1.0 else x


def log_metrics(
    epoch,
    metrics: Dict,
    is_train: bool = True,
    is_test: bool = False,
    file=None,
    max_test_acc: Optional[float] = None,
) -> None:
    if is_train:
        prefix = "Train"
    elif is_test:
        prefix = "Test"
    else:
        prefix = "Val"

    epoch_str = f"Epoch {epoch + 1}" if isinstance(epoch, int) else str(epoch)

    total_loss = float(metrics.get("total_loss", metrics.get("loss", 0.0)))
    focal_loss = metrics.get("focal_loss", None)
    con_loss = metrics.get("con_loss", None)

    log_lines = [
        f"{prefix} {epoch_str}",
        f"total_loss: {total_loss:.4f}",
        f"focal_loss: {float(focal_loss):.4f}" if focal_loss is not None else "focal_loss: NA",
    ]

    if is_train:
        log_lines.append(
            f"con_loss: {float(con_loss):.4f}" if con_loss is not None else "con_loss: NA"
        )

    log_lines.extend(
        [
            f"Accuracy: {to_percent(metrics.get('accuracy', 0.0)):.2f}%",
            f"Transition Accuracy: {to_percent(metrics.get('transition_accuracy', 0.0)):.2f}%",
            f"Weighted F1: {to_percent(metrics.get('weighted_f1', 0.0)):.2f}%",
            "F1 per class:",
        ]
    )

    for idx, score in enumerate(metrics.get("f1_per_class", [])):
        class_name = CLASS_NAMES[idx] if idx < len(CLASS_NAMES) else f"class_{idx}"
        log_lines.append(f"  {class_name}: {to_percent(score):.2f}%")

    if "class_acc" in metrics:
        log_lines.append("Class Acc Rates:")

        for class_name, acc in metrics["class_acc"].items():
            log_lines.append(f"  {class_name}: {to_percent(acc):.2f}%")

    if max_test_acc is not None:
        log_lines.append(f"Max Test Accuracy: {to_percent(max_test_acc):.2f}%")

    log_lines.append("-" * 50)

    text = "\n".join(log_lines)

    if file is not None:
        file.write(text + "\n\n")
        file.flush()

    print(text, flush=True)


def plot_training_history(history: Dict, output_dir: str) -> None:
    os.makedirs(output_dir, exist_ok=True)

    current_time = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    metric_specs = [
        ("loss", "Loss", False),
        ("accuracy", "Accuracy", True),
        ("weighted_f1", "Weighted F1", True),
        ("transition_accuracy", "Transition Accuracy", True),
    ]

    for key, title, as_percent in metric_specs:
        if key not in history:
            continue

        plt.figure(figsize=(10, 6))

        for split in ["train", "val", "test"]:
            values = history[key].get(split, [])

            if not values:
                continue

            y = np.asarray(values, dtype=float)

            if as_percent and np.nanmax(y) <= 1.5:
                y = y * 100.0

            plt.plot(y, label=split.capitalize())

        plt.title(title)
        plt.xlabel("Epoch")
        plt.ylabel(f"{title} (%)" if as_percent else title)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        save_path = os.path.join(output_dir, f"{key}_{current_time}.png")
        plt.savefig(save_path, dpi=200)
        plt.close()

    print(f"Training curves saved to: {output_dir}")


# ============================================================
# SWA BatchNorm update
# ============================================================

@torch.no_grad()
def update_bn(
    loader: DataLoader,
    model: nn.Module,
    device: torch.device,
    max_batches: Optional[int] = None,
) -> None:
    """
    Recalculate BatchNorm running statistics for SWA model.
    """
    if model is None:
        return

    for module in model.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            module.reset_running_stats()
            module.momentum = None

    was_training = model.training
    model.train()

    for batch_idx, (videos, labels) in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break

        videos = videos.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        _ = model(videos, labels, epoch=0, train=False)

    model.train(was_training)


# ============================================================
# Argument parser
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--video_root", type=str, default="/media/ubuntu/sda1/lyk/scl_embryo/clean_embryo_datasets/embryo_dataset_op/Cut_2")
    parser.add_argument("--csv_root", type=str, default="/media/ubuntu/sda1/lyk/scl_embryo/clean_embryo_datasets/embryo_dataset_annotations")
    parser.add_argument("--encoder_pretrain_pth", type=str, default="/media/ubuntu/sda1/lyk/scl_embryo/encoder_pretrain_weights/ircsn_from_scratch_r50_ig65m_20210617-ce545a37.pth")

    parser.add_argument("--num_frames", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=16)

    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-3)

    parser.add_argument("--seed", type=int, default=729401928)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--min_delta", type=float, default=1e-4)

    parser.add_argument("--use_swa", type=int, default=1)
    parser.add_argument("--swa_start_frac", type=float, default=0.6)
    parser.add_argument("--swa_lr", type=float, default=1e-7)
    parser.add_argument("--swa_anneal_epochs", type=int, default=10)
    parser.add_argument("--swa_bn_max_batches", type=int, default=0)

    return parser.parse_args()


# ============================================================
# Main
# ============================================================

def main() -> None:
    args = parse_args()

    local_rank = ddp_setup()
    device = torch.device(f"cuda:{local_rank}")

    rank = get_rank()
    world_size = get_world_size()
    rank0 = is_main_process()

    set_seed(args.seed)

    current_time = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    checkpoint_dir = f"./checkpoints/{current_time}"
    output_dir = f"./res/{current_time}"
    output_file = os.path.join(output_dir, "training_log.txt")

    if rank0:
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(checkpoint_dir, exist_ok=True)

        print(f"Output directory: {output_dir}")
        print(f"Checkpoint directory: {checkpoint_dir}")

    if is_dist_avail_and_initialized():
        dist.barrier(device_ids=[local_rank])

    (
        train_loader,
        val_loader,
        test_loader,
        class_weights,
        train_sampler,
        val_sampler,
        test_sampler,
        train_dirs,
        val_dirs,
        test_dirs,
    ) = create_data_loaders(
        video_root=args.video_root,
        csv_root=args.csv_root,
        num_frames=args.num_frames,
        batch_size=args.batch_size,
        train_size=0.8,
        val_size=0.1,
        test_size=0.1,
        random_state=args.seed,
        num_workers=args.num_workers,
        pin_memory=True,
        distributed=(world_size > 1),
        rank=rank,
        world_size=world_size,
        drop_last=True,
        val_on_rank0_only=True,
    )

    class_weights = class_weights.to(device)

    num_classes = len(CLASS_NAMES)

    if rank0:
        video_dirs = [
            d for d in os.listdir(args.video_root)
            if os.path.isdir(os.path.join(args.video_root, d))
        ]

        transmat, priors = compute_transition_matrix(
            video_dirs=video_dirs,
            csv_root=args.csv_root,
            num_classes=num_classes,
        )

        transmat = transmat.to(device)
        priors = priors.to(device)
    else:
        transmat = torch.empty((num_classes, num_classes), dtype=torch.float32, device=device)
        priors = torch.empty((num_classes,), dtype=torch.float32, device=device)

    dist.broadcast(transmat, src=0)
    dist.broadcast(priors, src=0)

    model = models.CLEmbryoModel(
        num_classes=num_classes,
        class_weights=class_weights,
        pretrained_encoder_path=args.encoder_pretrain_pth,
        img_size=224,
        topk=3,
        pk=0.5,
        ph=0.5,
        r=7,
        c=7,
        alpha=0.1,
        transmat=transmat,
        priors=priors,
    ).to(device)

    model = DDP(
        model,
        device_ids=[local_rank],
        output_device=local_rank,
        find_unused_parameters=False,
    )

    if rank0:
        model_params = count_parameters(model.module)
        print(f"Trainable parameters: {model_params:,} ({model_params / 1e6:.1f}M)")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.1,
        patience=5,
        verbose=rank0,
    )

    scaler = GradScaler()

    swa_enabled = args.use_swa == 1
    start_swa_epoch = int(args.epochs * args.swa_start_frac) if swa_enabled else args.epochs + 1
    start_swa_epoch = max(0, min(start_swa_epoch, args.epochs - 1))

    swa_model = AveragedModel(model.module).to(device) if rank0 and swa_enabled else None
    swa_scheduler = None

    history = None

    if rank0:
        history = {
            "loss": {"train": [], "val": [], "test": []},
            "accuracy": {"train": [], "val": [], "test": []},
            "weighted_f1": {"train": [], "val": [], "test": []},
            "transition_accuracy": {"train": [], "val": [], "test": []},
        }

    best_val_acc = 0.0
    max_test_acc = 0.0
    bad_epochs = 0
    last_epoch = -1

    stop_flag = torch.zeros(1, device=device, dtype=torch.uint8)

    for epoch in range(args.epochs):
        last_epoch = epoch

        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        train_metrics = train_epoch(
            model=model,
            train_loader=train_loader,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            epoch=epoch,
            num_epochs=args.epochs,
        )

        if is_dist_avail_and_initialized():
            dist.barrier()

        stop_flag.zero_()

        if rank0:
            with open(output_file, "a", encoding="utf-8") as log_file:
                log_metrics(
                    epoch,
                    train_metrics,
                    is_train=True,
                    file=log_file,
                )

                val_metrics = evaluate_epoch(
                    model=model.module,
                    loader=val_loader,
                    device=device,
                    epoch=epoch,
                    num_epochs=args.epochs,
                    split_name="Val",
                )

                log_metrics(
                    epoch,
                    val_metrics,
                    is_train=False,
                    file=log_file,
                )

                current_val_acc = float(val_metrics["accuracy"])
                current_val_loss = float(val_metrics.get("total_loss", val_metrics.get("loss", 0.0)))

                improved = current_val_acc > best_val_acc + args.min_delta

                if improved:
                    best_val_acc = current_val_acc
                    bad_epochs = 0

                    print(f"val_acc improved -> best={best_val_acc * 100:.2f}%")

                    test_metrics = evaluate_epoch(
                        model=model.module,
                        loader=test_loader,
                        device=device,
                        epoch=epoch,
                        num_epochs=args.epochs,
                        split_name="Test",
                    )

                    max_test_acc = max(max_test_acc, float(test_metrics.get("accuracy", 0.0)))

                    log_metrics(
                        epoch,
                        test_metrics,
                        is_train=False,
                        is_test=True,
                        file=log_file,
                        max_test_acc=max_test_acc,
                    )

                    torch.save(
                        model.module.state_dict(),
                        os.path.join(output_dir, "model_best.pth"),
                    )

                    checkpoint = {
                        "epoch": epoch + 1,
                        "model_state_dict": model.module.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),

                        "train_loss": train_metrics.get("total_loss"),
                        "train_acc": train_metrics.get("accuracy"),
                        "train_weighted_f1": train_metrics.get("weighted_f1"),

                        "val_loss": val_metrics.get("total_loss"),
                        "val_acc": val_metrics.get("accuracy"),
                        "best_val_acc": best_val_acc,
                        "val_weighted_f1": val_metrics.get("weighted_f1"),

                        "test_loss": test_metrics.get("total_loss"),
                        "test_acc": test_metrics.get("accuracy"),
                        "test_weighted_f1": test_metrics.get("weighted_f1"),
                    }

                    torch.save(
                        checkpoint,
                        os.path.join(checkpoint_dir, f"checkpoint_epoch_{epoch + 1}.pth"),
                    )
                else:
                    bad_epochs += 1

                    print(
                        f"val_acc no improve {bad_epochs}/{args.patience} | "
                        f"best={best_val_acc * 100:.2f}% "
                        f"cur={current_val_acc * 100:.2f}%"
                    )

                history["loss"]["train"].append(train_metrics.get("loss"))
                history["loss"]["val"].append(val_metrics.get("loss"))

                history["accuracy"]["train"].append(train_metrics.get("accuracy"))
                history["accuracy"]["val"].append(val_metrics.get("accuracy"))

                history["weighted_f1"]["train"].append(train_metrics.get("weighted_f1"))
                history["weighted_f1"]["val"].append(val_metrics.get("weighted_f1"))

                history["transition_accuracy"]["train"].append(train_metrics.get("transition_accuracy"))
                history["transition_accuracy"]["val"].append(val_metrics.get("transition_accuracy"))

                if bad_epochs >= args.patience:
                    print(f"Early stopping triggered at epoch {epoch + 1}")
                    stop_flag.fill_(1)

            val_loss_tensor = torch.tensor(
                [current_val_loss],
                device=device,
                dtype=torch.float32,
            )
        else:
            val_loss_tensor = torch.zeros(1, device=device, dtype=torch.float32)

        dist.broadcast(val_loss_tensor, src=0)
        synced_val_loss = float(val_loss_tensor[0].item())

        if (not swa_enabled) or (epoch < start_swa_epoch):
            scheduler.step(synced_val_loss)
        else:
            if swa_scheduler is None:
                current_lr = float(optimizer.param_groups[0]["lr"])
                swa_lr = float(args.swa_lr) if float(args.swa_lr) > 0 else current_lr

                swa_scheduler = SWALR(
                    optimizer,
                    swa_lr=swa_lr,
                    anneal_epochs=args.swa_anneal_epochs,
                )

                if rank0:
                    print(
                        f"[SWA] start_epoch={start_swa_epoch} | "
                        f"current_lr={current_lr:.6g} | swa_lr={swa_lr:.6g}"
                    )

            if rank0 and swa_model is not None:
                swa_model.update_parameters(model.module)

            swa_scheduler.step()

        if is_dist_avail_and_initialized():
            dist.barrier()
            dist.broadcast(stop_flag, src=0)

        if stop_flag.item() == 1:
            break

    if rank0:
        plot_training_history(history, output_dir)

        if (
            swa_enabled
            and swa_model is not None
            and swa_scheduler is not None
            and last_epoch >= start_swa_epoch
        ):
            print("[SWA] Updating BatchNorm statistics...")

            bn_loader = DataLoader(
                train_loader.dataset,
                batch_size=train_loader.batch_size,
                shuffle=False,
                num_workers=train_loader.num_workers,
                pin_memory=True,
                drop_last=False,
                persistent_workers=getattr(train_loader, "persistent_workers", False),
                prefetch_factor=getattr(train_loader, "prefetch_factor", 2),
            )

            bn_max_batches = None if args.swa_bn_max_batches <= 0 else args.swa_bn_max_batches

            update_bn(
                loader=bn_loader,
                model=swa_model,
                device=device,
                max_batches=bn_max_batches,
            )

            with open(output_file, "a", encoding="utf-8") as log_file:
                log_file.write("\n" + "=" * 50 + "\n")
                log_file.write("SWA Final Evaluation\n")
                log_file.write("=" * 50 + "\n")

                val_metrics_swa = evaluate_epoch(
                    model=swa_model,
                    loader=val_loader,
                    device=device,
                    epoch=last_epoch,
                    num_epochs=args.epochs,
                    split_name="Val-SWA",
                )

                log_metrics(
                    last_epoch,
                    val_metrics_swa,
                    is_train=False,
                    file=log_file,
                )

                test_metrics_swa = evaluate_epoch(
                    model=swa_model,
                    loader=test_loader,
                    device=device,
                    epoch=last_epoch,
                    num_epochs=args.epochs,
                    split_name="Test-SWA",
                )

                log_metrics(
                    last_epoch,
                    test_metrics_swa,
                    is_train=False,
                    is_test=True,
                    file=log_file,
                    max_test_acc=max(max_test_acc, test_metrics_swa.get("accuracy", 0.0)),
                )

            swa_path = os.path.join(output_dir, "model_swa.pth")
            torch.save(swa_model.state_dict(), swa_path)

            print(f"[SWA] saved to {swa_path}")

        print("Training completed!")

    if is_dist_avail_and_initialized():
        dist.barrier(device_ids=[local_rank])

    ddp_cleanup()


if __name__ == "__main__":
    main()