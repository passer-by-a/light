"""Config, data pipeline, transforms, losses, metrics and the training loop.

Paths are resolved against the package root, not the current working directory.
"""

from __future__ import annotations

import ast
import csv
import json
import logging
import math
import os
import platform
import random
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from sklearn.metrics import average_precision_score, roc_auc_score
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from model import XrayClassifier, build_model, model_metadata

PROJECT_ROOT = Path(__file__).resolve().parents[2]
# Development configs live next to the submission package, not inside it.
CONFIG_DIR = PROJECT_ROOT.parent / "configs"


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
def load_config(path: Optional[str | Path] = None) -> Dict[str, Any]:
    """Load a YAML config. Relative paths inside the config are resolved
    against the project root, never against the current working directory."""
    cfg_path = Path(path) if path else CONFIG_DIR / "baseline.yaml"
    if not cfg_path.is_absolute():
        cfg_path = (PROJECT_ROOT / cfg_path).resolve()
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Invalid config: {cfg_path}")
    return cfg


def resolve_path(value: str | Path) -> Path:
    p = Path(value)
    return p if p.is_absolute() else (PROJECT_ROOT / p).resolve()


def ensure_dir(path: str | Path) -> Path:
    p = resolve_path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #
def set_seed(seed: int, deterministic: bool = False) -> None:
    """Seed python / numpy / torch. Safe to call before torch import."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        else:
            torch.backends.cudnn.benchmark = True
    except ImportError:  # audit script may run without torch
        pass


def worker_init_fn(worker_id: int) -> None:
    """Give every dataloader worker a distinct, reproducible seed."""
    base = int(os.environ.get("PYTHONHASHSEED", 0))
    seed = base + worker_id
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


# --------------------------------------------------------------------------- #
# Logging
# --------------------------------------------------------------------------- #
def get_logger(name: str = "cxr", log_file: Optional[str | Path] = None) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if logger.handlers:
        return logger

    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%H:%M:%S")
    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(fmt)
    logger.addHandler(stream)

    if log_file is not None:
        ensure_dir(resolve_path(log_file).parent)
        file_handler = logging.FileHandler(str(resolve_path(log_file)), encoding="utf-8")
        file_handler.setFormatter(fmt)
        logger.addHandler(file_handler)
    return logger


# --------------------------------------------------------------------------- #
# Small utilities
# --------------------------------------------------------------------------- #
class Timer:
    """Context manager measuring wall-clock time."""

    def __init__(self) -> None:
        self.elapsed = 0.0

    def __enter__(self) -> "Timer":
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.elapsed = time.perf_counter() - self._start


def save_json(obj: Any, path: str | Path, indent: int = 2) -> None:
    target = resolve_path(path)
    ensure_dir(target.parent)
    with open(target, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=indent)


def load_json(path: str | Path) -> Any:
    with open(resolve_path(path), "r", encoding="utf-8") as f:
        return json.load(f)


def count_parameters(model: Any, trainable_only: bool = False) -> int:
    params = model.parameters()
    if trainable_only:
        return sum(p.numel() for p in params if p.requires_grad)
    return sum(p.numel() for p in params)


def class_names(cfg: Dict[str, Any]) -> list[str]:
    names = cfg["data"].get("class_names")
    ids = cfg["data"]["class_ids"]
    if names and len(names) == len(ids):
        return [str(n) for n in names]
    return [f"class_{c}" for c in ids]


# ###########################################################################
# Labels: parsing the raw annotation strings
# ###########################################################################

# Parse status values returned together with the label ids.
STATUS_OK = "ok"
STATUS_MISSING = "missing"
STATUS_INVALID = "invalid"
STATUS_UNCERTAIN = "uncertain"


def parse_label_value(
    raw: Any,
    class_ids: Sequence[int],
    separator: str = ";",
    uncertain_tokens: Iterable[str] = ("-1",),
) -> Tuple[List[int], List[int], List[str], str]:
    """Parse one `Predict_class` cell.

    Returns
    -------
    (positive_ids, uncertain_ids, invalid_tokens, status)

    A missing / empty value is reported as ``missing`` and *must not* be
    silently treated as a confirmed negative; callers should zero its
    supervision mask instead.
    """
    uncertain_norm = {str(t).strip().lower() for t in uncertain_tokens}
    if raw is None:
        return [], [], [], STATUS_MISSING
    if isinstance(raw, float) and math.isnan(raw):
        return [], [], [], STATUS_MISSING

    text = str(raw).strip()
    if text == "" or text.lower() in {"nan", "none", "null"}:
        return [], [], [], STATUS_MISSING

    tokens = [t.strip() for t in text.replace(",", separator).split(separator) if t.strip()]
    valid_ids = {int(c) for c in class_ids}
    positives: List[int] = []
    uncertain: List[int] = []
    invalid: List[str] = []

    for token in tokens:
        if token.lower() in uncertain_norm:
            try:
                value = int(float(token))
            except ValueError:
                continue
            if value in valid_ids:
                uncertain.append(value)
            continue
        try:
            value = int(float(token))
        except ValueError:
            invalid.append(token)
            continue
        if value in valid_ids:
            positives.append(value)
        else:
            invalid.append(token)

    positives = sorted(set(positives))
    uncertain = sorted(set(uncertain) - set(positives))
    if invalid:
        return positives, uncertain, invalid, STATUS_INVALID
    if uncertain and not positives:
        return [], uncertain, [], STATUS_UNCERTAIN
    if not positives and not uncertain:
        return [], [], [], STATUS_MISSING
    return positives, uncertain, [], STATUS_OK


def multi_hot(ids: Iterable[int], class_ids: Sequence[int]) -> List[int]:
    """Binary vector aligned to `class_ids`."""
    present = {int(i) for i in ids}
    return [1 if int(c) in present else 0 for c in class_ids]


def validity_mask(
    uncertain_ids: Iterable[int],
    class_ids: Sequence[int],
    has_labels: bool = True,
) -> List[int]:
    """1 = supervised, 0 = exclude from the loss (missing/uncertain)."""
    if not has_labels:
        return [0] * len(class_ids)
    uncertain = {int(i) for i in uncertain_ids}
    return [0 if int(c) in uncertain else 1 for c in class_ids]


# ###########################################################################
# Preprocessing and augmentation
# ###########################################################################

cv2.setNumThreads(0)  # avoid thread oversubscription inside dataloader workers


# --------------------------------------------------------------------------- #
# Basic IO and geometry
# --------------------------------------------------------------------------- #
def read_image(path: str, grayscale: bool = True) -> np.ndarray:
    """Read an image as uint8. Returns HxW for grayscale, HxWx3 otherwise."""
    flag = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
    image = cv2.imread(path, flag)
    if image is None:
        raise FileNotFoundError(f"Failed to read image: {path}")
    return image


def read_image_fast(path: str) -> np.ndarray:
    """Grayscale decode with libjpeg downscaling (``>=512 px`` kept)."""
    with Image.open(path) as handle:
        handle.draft("L", (512, 512))
        return np.asarray(handle.convert("L"))


def letterbox(
    image: np.ndarray,
    size: int,
    pad_value: int = 0,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Resize preserving aspect ratio and pad to `size` x `size`.

    Returns the padded image and the geometry needed to map predictions back
    to original coordinates: (scale, pad_x, pad_y).
    """
    h, w = image.shape[:2]
    if h <= 0 or w <= 0:
        raise ValueError(f"Invalid image shape: {image.shape}")

    scale = min(size / h, size / w)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR

    if (new_w, new_h) != (w, h):
        image = cv2.resize(image, (new_w, new_h), interpolation=interpolation)

    pad_x = (size - new_w) // 2
    pad_y = (size - new_h) // 2
    bottom = size - new_h - pad_y
    right = size - new_w - pad_x

    if image.ndim == 2:
        canvas = np.full((size, size), pad_value, dtype=image.dtype)
        canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = image
    else:
        canvas = np.full((size, size, image.shape[2]), pad_value, dtype=image.dtype)
        canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w, :] = image
    del bottom, right  # only needed conceptually, padding is right/bottom aligned

    geometry = {"scale": float(scale), "pad_x": float(pad_x), "pad_y": float(pad_y)}
    return canvas, geometry


def to_rgb(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    if image.shape[2] == 1:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


# --------------------------------------------------------------------------- #
# Pipelines
# --------------------------------------------------------------------------- #
def normalize_arrays(cfg: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    pre = cfg["preprocess"]
    mode = str(pre.get("normalize_mode", "dataset")).lower()
    if mode == "imagenet":
        mean, std = pre["mean"], pre["std"]
    elif mode == "dataset":
        mean, std = pre.get("dataset_mean"), pre.get("dataset_std")
        if mean is None or std is None:
            raise ValueError(
                "normalize_mode=dataset requires preprocess.dataset_mean/std; "
                "used imagenet instead is not automatic to keep runs explicit."
            )
    else:
        raise ValueError(f"Unknown normalize_mode: {mode}")
    return (
        np.asarray(mean, dtype=np.float32).reshape(1, 1, -1),
        np.asarray(std, dtype=np.float32).reshape(1, 1, -1),
    )


class XrayTransform:
    """Callable transform: file path -> normalized CHW float32 tensor.

    Parameters
    ----------
    cfg: full project config
    train: enables augmentation
    """

    def __init__(self, cfg: Dict[str, Any], train: bool = False,
                 fast_decode: bool = False) -> None:
        pre = cfg["preprocess"]
        self.size = int(pre.get("image_size", 320))
        self.pad_value = int(pre.get("pad_value", 0))
        self.grayscale_to_rgb = bool(pre.get("grayscale_to_rgb", True))
        self.mean, self.std = normalize_arrays(cfg)
        self.fast_decode = bool(fast_decode)
        # (x / 255 - mean) / std folded into one pass: x * scale + bias
        self.norm_scale = (1.0 / (255.0 * self.std)).astype(np.float32)
        self.norm_bias = (-self.mean / self.std).astype(np.float32)

        self.augment: Optional[A.Compose] = None
        self.randaugment: Optional["RandAugment"] = None
        if train:
            self.augment = build_augment_pipeline(cfg)
            ra = cfg.get("augment", {}).get("randaugment")
            if ra:
                self.randaugment = RandAugment(
                    num_ops=int(ra.get("num_ops", 2)),
                    magnitude=float(ra.get("magnitude", 7)),
                    p=float(ra.get("p", 0.5)),
                )

    def _fast(self, path: str) -> torch.Tensor:
        """Inference path: reduced decode, one-channel resize, fused normalise."""
        return self.fast_from(read_image_fast(path))

    def fast_from(self, image: np.ndarray) -> torch.Tensor:
        """Same as :meth:`_fast` but reuses an already decoded grayscale image.

        The 384/320 ensemble members need two letterbox sizes; decoding the
        JPEG once and resizing twice is what keeps that affordable.
        """
        h, w = image.shape
        scale = min(self.size / h, self.size / w)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        if (new_w, new_h) != (w, h):
            image = cv2.resize(
                image, (new_w, new_h),
                interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR,
            )
        canvas = np.full((self.size, self.size), self.pad_value, dtype=np.uint8)
        pad_x = (self.size - new_w) // 2
        pad_y = (self.size - new_h) // 2
        canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = image
        if self.grayscale_to_rgb:
            canvas = cv2.cvtColor(canvas, cv2.COLOR_GRAY2RGB)
        else:
            canvas = canvas[:, :, None]
        array = canvas.astype(np.float32) * self.norm_scale + self.norm_bias
        array = np.transpose(array, (2, 0, 1))
        return torch.from_numpy(np.ascontiguousarray(array))

    def __call__(self, path: str) -> torch.Tensor:
        if self.fast_decode:
            return self._fast(path)
        image = read_image(path, grayscale=True)
        if self.grayscale_to_rgb:
            image = to_rgb(image)
        image, _ = letterbox(image, self.size, pad_value=self.pad_value)

        if self.augment is not None:
            image = self.augment(image=image)["image"]
        if self.randaugment is not None:
            image = self.randaugment(image)

        array = image.astype(np.float32) / 255.0
        array = (array - self.mean) / self.std
        array = np.transpose(array, (2, 0, 1))
        return torch.from_numpy(np.ascontiguousarray(array))


def build_augment_pipeline(cfg: Dict[str, Any]) -> A.Compose:
    aug = cfg.get("augment", {})
    scale = aug.get("scale_range", [0.95, 1.05])
    ops = [
            A.Rotate(
                limit=float(aug.get("rotation_deg", 7)),
                border_mode=cv2.BORDER_CONSTANT,
                fill=int(cfg["preprocess"].get("pad_value", 0)),
                p=float(aug.get("p_rotate", 0.4)),
            ),
            A.Affine(
                scale=(float(scale[0]), float(scale[1])),
                translate_percent={
                    "x": (-float(aug.get("translate_pct", 0.03)), float(aug.get("translate_pct", 0.03))),
                    "y": (-float(aug.get("translate_pct", 0.03)), float(aug.get("translate_pct", 0.03))),
                },
                rotate=0,
                border_mode=cv2.BORDER_CONSTANT,
                fill=int(cfg["preprocess"].get("pad_value", 0)),
                p=float(aug.get("p_affine", 0.4)),
            ),
            A.RandomBrightnessContrast(
                brightness_limit=float(aug.get("brightness_limit", 0.15)),
                contrast_limit=float(aug.get("contrast_limit", 0.15)),
                p=float(aug.get("p_brightness", 0.5)),
            ),
            A.GaussNoise(
                std_range=(0.0, float(aug.get("noise_std", 0.02))),
                p=float(aug.get("p_noise", 0.2)),
            ),
    ]

    # Random erasing; patch value matches the letterbox padding.
    erase_p = float(aug.get("random_erasing_p", 0.0))
    if erase_p > 0.0:
        holes = aug.get("random_erasing_holes", [2, 4])
        frac = aug.get("random_erasing_scale", [0.05, 0.12])
        ops.append(
            A.CoarseDropout(
                num_holes_range=(int(holes[0]), int(holes[1])),
                hole_height_range=(float(frac[0]), float(frac[1])),
                hole_width_range=(float(frac[0]), float(frac[1])),
                fill=int(cfg["preprocess"].get("pad_value", 0)),
                p=erase_p,
            )
        )

    return A.Compose(ops)


class RandAugment:
    """Random augmentation for radiographs, applied after the base pipeline.

    albumentations 2.0 has no built-in ``RandAugment``, so this applies
    ``num_ops`` transforms drawn uniformly from a photometric-only pool at a
    fixed magnitude.  Flips and large geometric warps are excluded on purpose:
    mirroring swaps the cardiac silhouette and the aortic arch.
    """

    def __init__(self, num_ops: int = 2, magnitude: float = 7.0, p: float = 0.5) -> None:
        self.num_ops = max(1, int(num_ops))
        self.magnitude = float(np.clip(magnitude, 0.0, 10.0))
        self.p = float(p)

    def _ops(self) -> list:
        m = self.magnitude
        gamma = int(round(8.0 * m))
        bits = max(8 - int(round(m / 1.6)), 3)
        thr = float(np.clip(0.9 - 0.06 * m, 0.05, 0.95))
        return [
            A.RandomGamma(gamma_limit=(max(100 - gamma, 30), min(100 + gamma, 300)), p=1.0),
            A.CLAHE(clip_limit=1.0 + 0.4 * m, tile_grid_size=(8, 8), p=1.0),
            A.Equalize(p=1.0),
            A.Sharpen(alpha=(0.1 + 0.03 * m, 0.2 + 0.05 * m), lightness=(0.5, 1.0), p=1.0),
            A.Posterize(num_bits=bits, p=1.0),
            A.Solarize(threshold_range=(thr, thr), p=1.0),
            A.RandomBrightnessContrast(
                brightness_limit=0.05 + 0.02 * m, contrast_limit=0.05 + 0.02 * m, p=1.0
            ),
            A.RandomToneCurve(scale=0.03 + 0.015 * m, p=1.0),
            A.GaussNoise(std_range=(0.0, 0.01 + 0.004 * m), p=1.0),
            A.MotionBlur(blur_limit=(3, 3 + 2 * int(m // 3)), p=1.0),
            A.Downscale(scale_range=(max(0.85, 1.0 - 0.02 * m),) * 2, p=1.0),
        ]

    def __call__(self, image: np.ndarray) -> np.ndarray:
        if np.random.rand() >= self.p:
            return image
        ops = self._ops()
        for _ in range(self.num_ops):
            op = ops[int(np.random.randint(len(ops)))]
            image = op(image=image)["image"]
        return image


def denormalize(tensor: torch.Tensor, cfg: Dict[str, Any]) -> np.ndarray:
    """Convert a normalized CHW tensor back to a displayable HWC uint8 image."""
    mean, std = normalize_arrays(cfg)
    mean = mean.reshape(-1, 1, 1)
    std = std.reshape(-1, 1, 1)
    array = tensor.detach().cpu().numpy()
    array = array * std + mean
    array = np.clip(array, 0.0, 1.0)
    array = np.transpose(array, (1, 2, 0))
    if array.shape[2] == 3:
        array = array[:, :, ::-1]  # RGB -> BGR for cv2
    return (array * 255.0).round().astype(np.uint8)


# ###########################################################################
# Metrics (image- and study-level)
# ###########################################################################

# --------------------------------------------------------------------------- #
# Aggregation
# --------------------------------------------------------------------------- #
def aggregate_by_study(
    probs: np.ndarray,
    study_ids: Sequence[str],
    mode: str = "mean",
) -> Tuple[np.ndarray, List[str], np.ndarray]:
    """Aggregate image probabilities into one vector per study.

    Parameters
    ----------
    probs: [N, C] probabilities
    study_ids: length-N study id per image
    mode: "mean" | "max"

    Returns
    -------
    (study_probs [S, C], study_order, counts [S])
    """
    probs = np.asarray(probs, dtype=np.float64)
    if probs.ndim != 2:
        raise ValueError(f"probs must be 2-D, got {probs.shape}")
    if len(study_ids) != probs.shape[0]:
        raise ValueError("study_ids length does not match probs")

    codes, uniques = pd.factorize(pd.Series(list(study_ids), dtype="object"), sort=True)
    n_studies = len(uniques)
    counts = np.bincount(codes, minlength=n_studies).astype(np.float64)

    if mode == "mean":
        out = np.zeros((n_studies, probs.shape[1]), dtype=np.float64)
        np.add.at(out, codes, probs)
        out /= np.maximum(counts[:, None], 1.0)
    elif mode == "max":
        out = np.full((n_studies, probs.shape[1]), -np.inf, dtype=np.float64)
        np.maximum.at(out, codes, probs)
    else:
        raise ValueError(f"Unknown aggregation mode: {mode}")

    return out, [str(s) for s in uniques.tolist()], counts


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _safe_auc(y_true: np.ndarray, y_score: np.ndarray) -> Optional[float]:
    """ROC-AUC or None when only one class is present."""
    if len(np.unique(y_true)) < 2:
        return None
    return float(roc_auc_score(y_true, y_score))


def _safe_pr_auc(y_true: np.ndarray, y_score: np.ndarray) -> Optional[float]:
    """Non-interpolated average precision, or None without both classes."""
    if len(np.unique(y_true)) < 2:
        return None
    return float(average_precision_score(y_true, y_score))


def _prf(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, float, float]:
    tp = float(np.sum((y_true == 1) & (y_pred == 1)))
    fp = float(np.sum((y_true == 0) & (y_pred == 1)))
    fn = float(np.sum((y_true == 1) & (y_pred == 0)))
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return precision, recall, f1


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    class_ids: Sequence[int],
    threshold: float = 0.5,
    valid_mask: Optional[np.ndarray] = None,
    exclude_ids: Sequence[int] = (),
) -> Dict[str, Any]:
    """Per-class AUC/F1/PR-AUC and macro averages at study level.

    ``exclude_ids`` are dropped from the official averages (the competition
    leaves the no-finding class out of both the AUC/PR-AUC combination and the
    support-weighted F1).
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    if y_true.shape != y_prob.shape:
        raise ValueError(f"shape mismatch: {y_true.shape} vs {y_prob.shape}")
    if y_true.shape[1] != len(class_ids):
        raise ValueError("class_ids length does not match label dimension")
    if valid_mask is not None:
        valid_mask = np.asarray(valid_mask)
        if valid_mask.shape != y_true.shape:
            raise ValueError("valid_mask shape mismatch")

    excluded = {int(c) for c in exclude_ids}
    auc: Dict[str, Optional[float]] = {}
    pr_auc: Dict[str, Optional[float]] = {}
    precision: Dict[str, float] = {}
    recall: Dict[str, float] = {}
    f1: Dict[str, float] = {}
    support: Dict[str, int] = {}
    defined_aucs: List[float] = []
    defined_prs: List[float] = []

    for i, c in enumerate(class_ids):
        if valid_mask is None:
            rows = np.ones(len(y_true), dtype=bool)
        else:
            rows = valid_mask[:, i] > 0.5
        yt, yp = y_true[rows, i], y_prob[rows, i]

        value = _safe_auc(yt, yp)
        auc[str(c)] = value
        pr_value = _safe_pr_auc(yt, yp)
        pr_auc[str(c)] = pr_value
        if int(c) not in excluded:
            if value is not None:
                defined_aucs.append(value)
            if pr_value is not None:
                defined_prs.append(pr_value)

        p, r, f = _prf(yt, (yp >= threshold).astype(int))
        precision[str(c)] = p
        recall[str(c)] = r
        f1[str(c)] = f
        support[str(c)] = int(np.sum(yt == 1))

    macro_auc = float(np.mean(defined_aucs)) if defined_aucs else None
    macro_pr_auc = float(np.mean(defined_prs)) if defined_prs else None
    combined = None
    if macro_auc is not None and macro_pr_auc is not None:
        combined = 0.5 * (macro_auc + macro_pr_auc)

    official_f1 = [f1[str(c)] for c in class_ids if int(c) not in excluded]
    official_support = [support[str(c)] for c in class_ids if int(c) not in excluded]
    total_support = float(sum(official_support))
    if total_support > 0:
        weighted_f1 = float(
            sum(f * n for f, n in zip(official_f1, official_support)) / total_support
        )
    else:
        weighted_f1 = None

    return {
        "macro_auc": macro_auc,
        "macro_pr_auc": macro_pr_auc,
        "combined_score": combined,
        "weighted_f1": weighted_f1,
        "n_defined_auc": len(defined_aucs),
        "n_defined_pr_auc": len(defined_prs),
        "undefined_auc_classes": [str(c) for c, v in auc.items() if v is None],
        "auc": auc,
        "pr_auc": pr_auc,
        "macro_f1": float(np.mean(official_f1)) if official_f1 else None,
        "macro_precision": float(np.mean(list(precision.values()))) if precision else None,
        "macro_recall": float(np.mean(list(recall.values()))) if recall else None,
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "support": support,
        "threshold": float(threshold),
        "n_samples": int(y_true.shape[0]),
    }


def compute_group_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    groups: Sequence[str],
    class_ids: Sequence[int],
    threshold: float = 0.5,
    valid_mask: Optional[np.ndarray] = None,
    exclude_ids: Sequence[int] = (),
) -> Dict[str, Dict[str, Any]]:
    """Per-group metrics, e.g. by ViewPosition composition.

    ``exclude_ids`` must match the overall scorer (class 10 excluded), otherwise
    group scores mix in a class the national metric does not rank.
    """
    groups = np.asarray(groups, dtype=object)
    out: Dict[str, Dict[str, Any]] = {}
    for group in sorted({str(g) for g in groups.tolist()}):
        mask = np.array([str(g) == group for g in groups.tolist()])
        if mask.sum() == 0:
            continue
        out[group] = compute_metrics(
            y_true[mask],
            y_prob[mask],
            class_ids,
            threshold=threshold,
            valid_mask=valid_mask[mask] if valid_mask is not None else None,
            exclude_ids=exclude_ids,
        )
        out[group]["n_samples"] = int(mask.sum())
    return out


def metrics_to_rows(
    metrics: Dict[str, Any], class_ids: Sequence[int], split: str = ""
) -> List[Dict[str, Any]]:
    """Flatten class metrics into a tidy table (for CSV export)."""
    rows = []
    for c in class_ids:
        key = str(c)
        rows.append(
            {
                "split": split,
                "class_id": int(c),
                "auc": metrics["auc"].get(key),
                "f1": metrics["f1"].get(key),
                "precision": metrics["precision"].get(key),
                "recall": metrics["recall"].get(key),
                "support": metrics["support"].get(key),
            }
        )
    return rows


# ###########################################################################
# Losses
# ###########################################################################

def masked_bce_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    pos_weight: Optional[torch.Tensor] = None,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    """BCE with logits reduced only over supervised entries.

    A plain `BCEWithLogitsLoss` mean over all 10 classes would treat missing
    labels as negatives, which is unsafe; here the denominator is the number of
    supervised (sample, class) pairs.

    `label_smoothing` shrinks the 0/1 targets towards 0.5 by that fraction,
    which damps over-confidence on noisily annotated classes.
    """
    if mask is None:
        mask = torch.ones_like(targets)
    if label_smoothing > 0.0:
        targets = targets * (1.0 - label_smoothing) + 0.5 * label_smoothing
    loss = F.binary_cross_entropy_with_logits(
        logits, targets, pos_weight=pos_weight, reduction="none"
    )
    loss = loss * mask
    denom = mask.sum().clamp(min=1.0)
    return loss.sum() / denom


def masked_bce_on_probs(
    probs: torch.Tensor,
    targets: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    label_smoothing: float = 0.0,
    eps: float = 1e-6,
) -> torch.Tensor:
    """BCE on already-sigmoided, study-pooled probabilities.

    Evaluation pools the image probabilities inside a study (``p_s = mean_j
    sigmoid(z_sj)``) before scoring.  Optimising per-image logits therefore
    trains a different quantity than the one being measured, and a study with
    more images contributes more to the gradient.  This loss takes the pooled
    probability and applies BCE once per study, so the training unit matches
    the evaluation unit.
    """
    if mask is None:
        mask = torch.ones_like(targets)
    if label_smoothing > 0.0:
        targets = targets * (1.0 - label_smoothing) + 0.5 * label_smoothing
    probs = probs.clamp(min=eps, max=1.0 - eps)
    loss = F.binary_cross_entropy(probs, targets, reduction="none")
    loss = loss * mask
    denom = mask.sum().clamp(min=1.0)
    return loss.sum() / denom


def aggregate_study_probs(
    probs: torch.Tensor,
    image_mask: Optional[torch.Tensor] = None,
    mode: str = "mean",
) -> torch.Tensor:
    """Aggregate image probabilities into study probabilities.

    ``probs`` is (N, C) for one study or (B, N, C) for a padded study batch.
    Training, validation and submission use the same mean/max definition.
    """
    if probs.dim() == 2:
        if mode == "max":
            return probs.max(dim=0).values
        if mode == "mean":
            return probs.mean(dim=0)
        raise ValueError(f"Unknown study aggregation: {mode}")
    if probs.dim() != 3:
        raise ValueError(f"Expected 2D or 3D probabilities, got {tuple(probs.shape)}")
    if mode == "max":
        if image_mask is not None:
            probs = probs.masked_fill(image_mask.unsqueeze(-1) <= 0.5, -1.0)
        return probs.max(dim=1).values
    if mode == "mean":
        if image_mask is None:
            return probs.mean(dim=1)
        mask = image_mask.unsqueeze(-1).to(probs.dtype)
        return (probs * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
    raise ValueError(f"Unknown study aggregation: {mode}")


def compute_pos_weight(
    labels: np.ndarray,
    masks: Optional[np.ndarray] = None,
    clip: tuple[float, float] = (0.1, 10.0),
    max_weight: float = 10.0,
) -> np.ndarray:
    """Per-class `neg/pos` ratio from the **training** split only.

    Weights are clipped to a sane range so rare classes do not destabilise
    training.  Never use validation or test statistics here.
    """
    labels = np.asarray(labels, dtype=np.float32)
    if masks is not None:
        masks = np.asarray(masks, dtype=np.float32)
        positives = (labels * masks).sum(axis=0)
        supervised = masks.sum(axis=0)
    else:
        positives = labels.sum(axis=0)
        supervised = np.full(labels.shape[1], labels.shape[0], dtype=np.float32)

    negatives = np.maximum(supervised - positives, 0.0)
    weights = negatives / np.maximum(positives, 1.0)
    # A class with no positive sample cannot be up-weighted meaningfully.
    weights = np.where(positives > 0, weights, 1.0)
    weights = np.clip(weights, clip[0], min(clip[1], max_weight))
    return weights.astype(np.float32)


def compute_partial_pos_weight(
    labels: np.ndarray,
    masks: Optional[np.ndarray] = None,
    power: float = 0.25,
    cap: float = 4.0,
) -> np.ndarray:
    """Mild per-class positive weighting: ``(neg/pos) ** power`` clipped to ``[1, cap]``.

    ``power=1`` equals full inverse-frequency balancing, which over-corrects the
    common classes; a fractional power keeps the correction on the rarest
    classes while leaving frequent ones nearly untouched.  Statistics come from
    the training split only.
    """
    labels = np.asarray(labels, dtype=np.float32)
    if masks is not None:
        masks = np.asarray(masks, dtype=np.float32)
        positives = (labels * masks).sum(axis=0)
        supervised = masks.sum(axis=0)
    else:
        positives = labels.sum(axis=0)
        supervised = np.full(labels.shape[1], labels.shape[0], dtype=np.float32)

    negatives = np.maximum(supervised - positives, 0.0)
    ratio = negatives / np.maximum(positives, 1.0)
    weights = np.where(positives > 0, np.power(np.maximum(ratio, 1.0), float(power)), 1.0)
    weights = np.clip(weights, 1.0, float(cap))
    return weights.astype(np.float32)


class AsymmetricLoss(nn.Module):
    """ASL (Ben-Baruch et al., 2020) with mask support.

    Implements the official formulation: the negative probability is shifted by
    `clip` and both branches are focal-weighted by `(1 - pt) ** gamma`, with
    `gamma_neg > gamma_pos` down-weighting easy negatives that dominate chest
    X-ray multi-label data.
    """

    def __init__(
        self,
        gamma_pos: float = 0.0,
        gamma_neg: float = 4.0,
        clip: float = 0.05,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        self.gamma_pos = float(gamma_pos)
        self.gamma_neg = float(gamma_neg)
        self.clip = float(clip)
        self.eps = float(eps)

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if mask is None:
            mask = torch.ones_like(targets)

        prob = torch.sigmoid(logits)
        xs_pos = prob.clamp(min=self.eps)
        xs_neg = (1.0 - prob + self.clip).clamp(max=1.0).clamp(min=self.eps)

        log_pos = torch.log(xs_pos)
        log_neg = torch.log(xs_neg)
        loss = -(targets * log_pos + (1.0 - targets) * log_neg)

        if self.gamma_pos > 0.0 or self.gamma_neg > 0.0:
            pt = xs_pos * targets + xs_neg * (1.0 - targets)
            gamma = self.gamma_pos * targets + self.gamma_neg * (1.0 - targets)
            focal = torch.pow((1.0 - pt).clamp(min=0.0), gamma)
            loss = loss * focal

        loss = loss * mask
        denom = mask.sum().clamp(min=1.0)
        return loss.sum() / denom


class FocalLoss(nn.Module):
    """Binary sigmoid focal loss (Lin et al., 2017) with mask support.

    ``loss = alpha_t * (1 - p_t) ** gamma * BCE`` where ``p_t = t * p + (1 - t)
    * (1 - p)``.  Soft targets (label smoothing) are handled through ``p_t``,
    so the same knobs as the shipped BCE recipe (0.05 smoothing) still apply.
    """

    def __init__(
        self,
        gamma: float = 2.0,
        alpha_pos: float = 0.5,
        alpha_neg: float = 0.5,
        label_smoothing: float = 0.0,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        self.gamma = float(gamma)
        self.alpha_pos = float(alpha_pos)
        self.alpha_neg = float(alpha_neg)
        self.label_smoothing = float(label_smoothing)
        self.eps = float(eps)

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if mask is None:
            mask = torch.ones_like(targets)
        if self.label_smoothing > 0.0:
            targets = targets * (1.0 - self.label_smoothing) + 0.5 * self.label_smoothing

        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        prob = torch.sigmoid(logits)
        pt = targets * prob + (1.0 - targets) * (1.0 - prob)
        focal = torch.pow((1.0 - pt).clamp(min=0.0, max=1.0 - self.eps), self.gamma)
        alpha = targets * self.alpha_pos + (1.0 - targets) * self.alpha_neg

        loss = alpha * focal * bce * mask
        denom = mask.sum().clamp(min=1.0)
        return loss.sum() / denom


class FZLPRLoss(nn.Module):
    """Focal ZLPR (Su et al., 2022) for multi-label ranking with missing labels.

    ZLPR ranks every supervised positive above every supervised negative with
    two log-sum-exp terms::

        L = log(1 + sum_{i in P} exp(-s_i)) + log(1 + sum_{j in N} exp(s_j))

    Classes with an unknown label are dropped from both sums instead of being
    treated as negatives, which is what plain BCE does.  The focal variant
    reweights each term by its confidence ``p = 1 / (1 + sum exp)`` in ``[0, 1]``
    by ``(1 - p) ** gamma``, so studies whose positives are already separated
    stop dominating the gradient.  Both terms are computed with ``logsumexp``
    (zeros prepended), so they stay finite for arbitrarily confident logits.

    The loss is a per-study/per-image quantity, so the denominator is the number
    of units with at least one supervised class, not the number of entries.
    Targets are used as hard 0/1 labels; label smoothing is not supported.
    """

    def __init__(
        self,
        gamma_pos: float = 1.0,
        gamma_neg: float = 1.0,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        self.gamma_pos = float(gamma_pos)
        self.gamma_neg = float(gamma_neg)
        self.eps = float(eps)

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if mask is None:
            mask = torch.ones_like(targets)

        neg_inf = torch.finfo(logits.dtype).min
        pos_weights = targets * mask
        neg_weights = (1.0 - targets) * mask
        pos_terms = torch.where(pos_weights > 0.5, -logits, neg_inf)
        neg_terms = torch.where(neg_weights > 0.5, logits, neg_inf)

        zeros = torch.zeros_like(pos_terms[:, :1])
        # log(1 + sum exp(-s_i)) and log(1 + sum exp(s_j)) in a stable form.
        lse_pos = torch.logsumexp(torch.cat([zeros, pos_terms], dim=1), dim=1)
        lse_neg = torch.logsumexp(torch.cat([zeros, neg_terms], dim=1), dim=1)

        # 1 / (1 + sum exp(.)), written as exp(-logsumexp) to stay in [0, 1].
        p_pos = torch.exp(-lse_pos)
        p_neg = torch.exp(-lse_neg)
        loss = (1.0 - p_pos).clamp(min=0.0).pow(self.gamma_pos) * lse_pos
        loss = loss + (1.0 - p_neg).clamp(min=0.0).pow(self.gamma_neg) * lse_neg

        valid = (mask.sum(dim=1) > 0).to(logits.dtype)
        return (loss * valid).sum() / valid.sum().clamp(min=1.0)


def build_loss(
    cfg: Dict[str, Any],
    train_labels: np.ndarray,
    train_masks: Optional[np.ndarray] = None,
    device: Optional[torch.device] = None,
) -> Callable[..., torch.Tensor]:
    """Factory returning `criterion(logits, targets, mask)`."""
    loss_cfg = cfg.get("loss", {}) or {}
    train_cfg = cfg.get("train", {}) or {}
    name = str(loss_cfg.get("name", train_cfg.get("loss", "bce"))).lower()

    if name in {"bce", "bcewithlogits", "bce_with_logits"}:
        smooth = float(loss_cfg.get("label_smoothing", 0.0))
        power = float(loss_cfg.get("pos_weight_power", 0.0) or 0.0)
        weights = None
        pos_weight = None
        if power > 0.0:
            weights = compute_partial_pos_weight(
                train_labels,
                train_masks,
                power=power,
                cap=float(loss_cfg.get("pos_weight_max", 4.0)),
            )
            pos_weight = torch.tensor(weights, dtype=torch.float32, device=device)

        def criterion(logits, targets, mask=None):
            return masked_bce_with_logits(
                logits, targets, mask, pos_weight=pos_weight, label_smoothing=smooth
            )

        if pos_weight is not None:
            criterion.name = (
                f"bce(smooth={smooth}, pos_weight={np.round(weights, 3).tolist()})"
            )
        else:
            criterion.name = f"bce(smooth={smooth})" if smooth > 0 else "bce"
        return criterion

    if name in {"weighted_bce", "weighted", "wbce"}:
        clip_cfg = loss_cfg.get("weight_clip", [0.1, 10.0])
        weights = compute_pos_weight(
            train_labels,
            train_masks,
            clip=(float(clip_cfg[0]), float(clip_cfg[1])),
            max_weight=float(loss_cfg.get("max_pos_weight", 10.0)),
        )
        pos_weight = torch.tensor(weights, dtype=torch.float32, device=device)
        smooth = float(loss_cfg.get("label_smoothing", 0.0))

        def criterion(logits, targets, mask=None):
            return masked_bce_with_logits(
                logits, targets, mask, pos_weight=pos_weight, label_smoothing=smooth
            )

        criterion.name = f"weighted_bce(pos_weight={np.round(weights, 3).tolist()})"
        return criterion

    if name == "asl":
        asl_cfg = loss_cfg.get("asl", {}) or {}
        asl = AsymmetricLoss(
            gamma_pos=float(asl_cfg.get("gamma_pos", 0.0)),
            gamma_neg=float(asl_cfg.get("gamma_neg", 4.0)),
            clip=float(asl_cfg.get("clip", 0.05)),
        )

        def criterion(logits, targets, mask=None):
            return asl(logits, targets, mask)

        criterion.name = (
            f"asl(gamma_pos={asl.gamma_pos}, gamma_neg={asl.gamma_neg}, clip={asl.clip})"
        )
        return criterion

    if name in {"focal", "focal_loss", "sigmoid_focal"}:
        focal_cfg = loss_cfg.get("focal", {}) or {}
        smooth = float(loss_cfg.get("label_smoothing", 0.0))
        focal = FocalLoss(
            gamma=float(focal_cfg.get("gamma", 2.0)),
            alpha_pos=float(focal_cfg.get("alpha_pos", 0.5)),
            alpha_neg=float(focal_cfg.get("alpha_neg", 0.5)),
            label_smoothing=smooth,
        )

        def criterion(logits, targets, mask=None):
            return focal(logits, targets, mask)

        criterion.name = (
            f"focal(gamma={focal.gamma}, alpha_pos={focal.alpha_pos}, "
            f"alpha_neg={focal.alpha_neg}, smooth={smooth})"
        )
        return criterion

    if name in {"fzlpr", "focal_zlpr", "zlpr_focal"}:
        zlpr_cfg = loss_cfg.get("fzlpr", {}) or {}
        if float(loss_cfg.get("label_smoothing", 0.0)) > 0.0:
            raise ValueError("fzlpr uses hard 0/1 targets; set loss.label_smoothing to 0")
        zlpr = FZLPRLoss(
            gamma_pos=float(zlpr_cfg.get("gamma_pos", 1.0)),
            gamma_neg=float(zlpr_cfg.get("gamma_neg", 1.0)),
        )

        def criterion(logits, targets, mask=None):
            return zlpr(logits, targets, mask)

        criterion.name = (
            f"fzlpr(gamma_pos={zlpr.gamma_pos}, gamma_neg={zlpr.gamma_neg})"
        )
        return criterion

    raise ValueError(f"Unknown loss: {name}")


# ###########################################################################
# Datasets, collate functions and dataloaders
# ###########################################################################

def _parse_list_cell(value: Any) -> List[int]:
    """Parse a cell like "[1, 2]" / "[]" produced by the audit tables."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    if isinstance(value, (list, tuple)):
        return [int(v) for v in value]
    text = str(value).strip()
    if text in {"", "[]", "None", "nan"}:
        return []
    try:
        parsed = ast.literal_eval(text)
        return [int(v) for v in parsed]
    except (ValueError, SyntaxError):
        return [int(t) for t in text.strip("[]").split(",") if t.strip()]


class ChestXrayDataset(Dataset):
    """Image-level dataset that keeps study/view metadata for fusion.

    Parameters
    ----------
    cfg:
        Full project config.
    split:
        One of ``data.splits`` keys (train / valid / test).
    train:
        Enables augmentation when True.
    dedupe_images:
        Drop exact duplicate images inside a study (training default).
    limit:
        Optional debug limit applied after all filtering.
    check_paths:
        Verify every image file exists at construction time. Disable in tests
        that use synthetic frames.
    """

    def __init__(
        self,
        cfg: Dict[str, Any],
        split: str,
        train: bool = False,
        dedupe_images: Optional[bool] = None,
        limit: Optional[int] = None,
        check_paths: bool = True,
        transform: Optional[XrayTransform] = None,
    ) -> None:
        self.cfg = cfg
        self.split = split
        # A pool name may cover several source splits (train_full = train + valid).
        self.source_splits = [
            str(s) for s in cfg["data"].get("split_pools", {}).get(split, [split])
        ]
        self.train = train
        self.class_ids = [int(c) for c in cfg["data"]["class_ids"]]
        self.num_classes = len(self.class_ids)
        self.image_size = int(cfg["preprocess"]["image_size"])
        labeled_splits = set(cfg["data"].get("labeled_splits", ["train", "valid"]))
        self.labeled = any(s in labeled_splits for s in self.source_splits)
        self.transform = transform if transform is not None else XrayTransform(cfg, train=train)

        if dedupe_images is None:
            key = "dedupe_train_images" if train else "dedupe_eval_images"
            dedupe_images = bool(cfg.get("dataloader", {}).get(key, False))

        frame = self._load_frame()
        if "split" in frame.columns:
            # The audit index contains all splits in one file.
            frame = frame[
                frame["split"].astype(str).isin(self.source_splits)
            ].reset_index(drop=True)
        frame = frame.copy()

        # Optional patient subset, training split only (used by grouped folds).
        subject_filter = (self.cfg.get("data") or {}).get("subject_filter")
        train_split_name = str((self.cfg.get("data") or {}).get("splits", {}).get("train", "train"))
        if subject_filter and self.split == train_split_name:
            keep = {
                line.strip()
                for line in resolve_path(subject_filter).read_text().splitlines()
                if line.strip()
            }
            frame = frame[frame["Subject_id"].astype(str).isin(keep)].reset_index(drop=True)

        frame = self._ensure_labels(frame)
        frame = self._ensure_views(frame)
        frame = self._ensure_paths(frame)

        if dedupe_images:
            frame = self._dedupe(frame)
        if limit:
            frame = frame.head(int(limit)).copy()

        frame = frame.reset_index(drop=True)
        self.frame = frame
        self.paths = frame["resolved_path"].tolist()
        self.labels = np.stack(frame["label_vector"].to_list()).astype(np.float32)
        self.valid_masks = np.stack(frame["mask_vector"].to_list()).astype(np.float32)
        self.study_ids = frame["Study_id"].astype(str).tolist()
        self.view_indices = frame["view_index"].astype(int).to_numpy()

        # Optional teacher soft targets for knowledge distillation.  Targets are
        # stored per study and broadcast to every image of that study.
        self.soft_labels: Optional[np.ndarray] = None
        self.soft_valid: Optional[np.ndarray] = None
        soft_path = (cfg.get("distill") or {}).get("soft_label_path")
        if soft_path and self.split == "train":
            soft_file = resolve_path(soft_path)
            if not soft_file.is_file():
                raise FileNotFoundError(f"distill soft labels not found: {soft_file}")
            payload = np.load(soft_file, allow_pickle=True)
            ids = [str(s) for s in payload["study_ids"]]
            probs = payload["probs"].astype(np.float32)
            mapping = {sid: probs[i] for i, sid in enumerate(ids)}
            self.soft_labels = np.zeros(
                (len(self.study_ids), self.num_classes), dtype=np.float32
            )
            self.soft_valid = np.zeros(len(self.study_ids), dtype=np.float32)
            for i, sid in enumerate(self.study_ids):
                target = mapping.get(sid)
                if target is not None:
                    self.soft_labels[i] = target
                    self.soft_valid[i] = 1.0
            print(
                f"[distill] {self.split}: {int(self.soft_valid.sum())}/{len(self.soft_valid)} "
                f"images have teacher soft targets ({soft_file})",
                flush=True,
            )

        # Optional training-time patient label mix (training split only).
        mix = float((cfg.get("augment") or {}).get("patient_label_mix", 0.0) or 0.0)
        if mix > 0.0 and train and "Subject_id" in frame.columns:
            self.labels = self._mix_patient_labels(frame, self.labels, mix)

        study_codes, study_uniques = pd.factorize(
            pd.Series(self.study_ids, dtype="object"), sort=True
        )
        self.study_index = study_codes.astype(np.int64)
        self.study_uniques = [str(s) for s in study_uniques]
        self.study_to_indices = self._build_study_index()

        if check_paths:
            missing = [p for p in self.paths if not os.path.isfile(p)]
            if missing:
                raise FileNotFoundError(
                    f"{len(missing)} image(s) missing for split '{split}', "
                    f"first: {missing[0]}"
                )

    # ------------------------------------------------------------------ #
    # Construction helpers
    # ------------------------------------------------------------------ #
    def _mix_patient_labels(
        self, frame: pd.DataFrame, labels: np.ndarray, mix: float
    ) -> np.ndarray:
        """Blend every study target with the mean target of that patient's other
        studies (fixed ratio, training only).  Studies whose patient has no other
        study in this split keep their original target."""
        studies = frame["Study_id"].astype(str).tolist()
        subjects = frame["Subject_id"].astype(str).tolist()

        study_to_label: Dict[str, np.ndarray] = {}
        subject_studies: Dict[str, List[str]] = {}
        for study, subject, label in zip(studies, subjects, labels):
            if study not in study_to_label:
                study_to_label[study] = label
                subject_studies.setdefault(subject, []).append(study)

        mixed: Dict[str, np.ndarray] = {}
        for group in subject_studies.values():
            if len(group) < 2:
                continue
            for study in group:
                others = [study_to_label[s] for s in group if s != study]
                mixed[study] = (
                    (1.0 - mix) * study_to_label[study]
                    + mix * np.mean(others, axis=0)
                )

        self.n_patient_mixed = len(mixed)
        if not mixed:
            return labels
        out = labels.copy()
        for i, study in enumerate(studies):
            if study in mixed:
                out[i] = mixed[study]
        return out.astype(np.float32)

    def _load_frame(self) -> pd.DataFrame:
        data_cfg = self.cfg["data"]
        index_csv = data_cfg.get("index_csv")
        if index_csv:
            index_path = resolve_path(index_csv)
            if index_path.is_file():
                frame = pd.read_csv(
                    index_path, dtype=str, keep_default_na=False, na_values=[""]
                )
                required = {"split", "Dicom_id", "Subject_id", "Study_id"}
                if required.issubset(frame.columns):
                    return frame
        return self._load_raw_csv()

    def _load_raw_csv(self) -> pd.DataFrame:
        data_cfg = self.cfg["data"]
        root = resolve_path(data_cfg["root"])
        csv_name = data_cfg.get("csv_pattern", "{split}.csv").format(split=self.split)
        csv_path = root / csv_name
        if not csv_path.is_file():
            raise FileNotFoundError(f"CSV not found: {csv_path}")
        frame = pd.read_csv(
            csv_path, dtype=str, keep_default_na=False, na_values=[""]
        )
        frame["split"] = self.split
        return frame

    def _ensure_labels(self, frame: pd.DataFrame) -> pd.DataFrame:
        class_cols = [f"class_{c}" for c in self.class_ids]
        label_vectors: List[List[int]]

        if all(c in frame.columns for c in class_cols):
            # Audit index already stores the 10-dim binary labels.
            label_vectors = frame[class_cols].astype(int).to_numpy().tolist()
        else:
            label_col = self.cfg["data"].get("label_column", "Predict_class")
            raw_values = frame[label_col] if label_col in frame.columns else [None] * len(frame)
            label_vectors = []
            for raw in raw_values:
                ids = parse_label_value(
                    raw,
                    self.class_ids,
                    separator=str(self.cfg["data"].get("label_separator", ";")),
                    uncertain_tokens=self.cfg["data"].get("uncertain_tokens", ["-1"]),
                )[0]
                label_vectors.append(multi_hot(ids, self.class_ids))

        mask_vectors: List[List[int]] = []
        for i in range(len(frame)):
            if not self.labeled:
                # Test split carries no annotations: never supervise it.
                mask_vectors.append([0] * self.num_classes)
                continue

            if "uncertain_ids" in frame.columns:
                uncertain = _parse_list_cell(frame.iloc[i]["uncertain_ids"])
                mask_vectors.append(validity_mask(uncertain, self.class_ids, has_labels=True))
                continue
            if "valid_mask" in frame.columns:
                raw_mask = _parse_list_cell(frame.iloc[i]["valid_mask"])
                mask_vectors.append(
                    raw_mask if len(raw_mask) == self.num_classes else [1] * self.num_classes
                )
                continue
            mask_vectors.append([1] * self.num_classes)

        frame["label_vector"] = label_vectors
        frame["mask_vector"] = mask_vectors
        return frame

    def _ensure_views(self, frame: pd.DataFrame) -> pd.DataFrame:
        vocab = {str(k).upper(): int(v) for k, v in self.cfg["data"].get("view_vocab", {}).items()}
        unknown = vocab.get("UNKNOWN", max(vocab.values(), default=0) + 1)

        def encode(value: Any) -> int:
            if value is None or (isinstance(value, float) and np.isnan(value)):
                return unknown
            return vocab.get(str(value).strip().upper(), unknown)

        if "ViewPosition" in frame.columns:
            frame["view_index"] = frame["ViewPosition"].map(encode).astype(int)
        else:
            frame["view_index"] = unknown
        return frame

    def _ensure_paths(self, frame: pd.DataFrame) -> pd.DataFrame:
        data_cfg = self.cfg["data"]
        root = resolve_path(data_cfg["root"])
        template = data_cfg["image_path_template"]
        extensions = data_cfg.get("image_extensions", [".jpg"])
        split_folders = data_cfg["splits"]

        resolved: List[str] = []
        for row in frame.itertuples(index=False):
            subject = str(getattr(row, "Subject_id"))
            study = str(getattr(row, "Study_id"))
            dicom = str(getattr(row, "Dicom_id"))
            # Each row keeps its source split so pooled pools resolve the
            # correct image folder (train/ vs valid/).
            row_split = str(getattr(row, "split", "") or self.split)
            split_folder = split_folders.get(row_split) or split_folders.get(self.split)
            if split_folder is None:
                raise KeyError(
                    f"no folder mapping for split '{row_split}' (pool '{self.split}')"
                )
            candidates = [
                template.format(
                    root=str(root),
                    split=split_folder,
                    subject_id=subject,
                    study_id=study,
                    dicom_id=dicom,
                    ext=ext,
                )
                for ext in extensions
            ]
            provided = getattr(row, "image_path", None)
            if isinstance(provided, str) and provided:
                candidates.append(provided)

            resolved.append(next((p for p in candidates if os.path.isfile(p)), candidates[0]))
        frame["resolved_path"] = resolved
        return frame

    def _dedupe(self, frame: pd.DataFrame) -> pd.DataFrame:
        if "exact_duplicate_group" not in frame.columns:
            return frame
        group = frame["exact_duplicate_group"].fillna("").astype(str)
        has_group = group != ""
        # Keep the first image of each confirmed duplicate group.
        keep = ~has_group | ~frame.assign(_g=group).duplicated(subset=["Study_id", "_g"])
        removed = int((~keep).sum())
        if removed:
            frame = frame[keep].copy()
        return frame

    def _build_study_index(self) -> Dict[str, List[int]]:
        mapping: Dict[str, List[int]] = {}
        for idx, study_id in enumerate(self.study_ids):
            mapping.setdefault(study_id, []).append(idx)
        return mapping

    # ------------------------------------------------------------------ #
    # Dataset protocol
    # ------------------------------------------------------------------ #
    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        image = self.transform(self.paths[index])
        item = {
            "image": image,
            "labels": torch.from_numpy(self.labels[index]),
            "valid_mask": torch.from_numpy(self.valid_masks[index]),
            "study_index": int(self.study_index[index]),
            "view_index": int(self.view_indices[index]),
            "image_index": int(index),
        }
        if self.soft_labels is not None:
            item["soft"] = torch.from_numpy(self.soft_labels[index])
            item["soft_valid"] = torch.tensor(self.soft_valid[index])
        return item

    # ------------------------------------------------------------------ #
    # Convenience
    # ------------------------------------------------------------------ #
    def study_groups(self) -> Dict[str, List[int]]:
        """Study_id -> list of image indices (ordered)."""
        return self.study_to_indices

    def study_frame(self) -> pd.DataFrame:
        """One row per study with labels and image count."""
        rows = []
        for study_id, indices in self.study_to_indices.items():
            sub = self.frame.iloc[indices]
            rows.append(
                {
                    "Study_id": study_id,
                    "Subject_id": str(sub["Subject_id"].iloc[0]),
                    "n_images": len(indices),
                    "labels": self.labels[indices[0]].astype(int).tolist(),
                    "valid_mask": self.valid_masks[indices[0]].astype(int).tolist(),
                    "views": sub["ViewPosition"].fillna("NA").astype(str).tolist() if "ViewPosition" in sub else [],
                }
            )
        return pd.DataFrame(rows)

    def summary(self) -> Dict[str, Any]:
        return {
            "split": self.split,
            "images": len(self),
            "studies": len(self.study_to_indices),
            "subjects": int(self.frame["Subject_id"].nunique()),
            "multi_image_studies": int(sum(len(v) > 1 for v in self.study_to_indices.values())),
            "labeled": self.labeled,
            "positive_counts": self.labels.sum(axis=0).astype(int).tolist(),
        }


class StudyDataset(Dataset):
    """Study-level dataset: every item is *all* images of one examination.

    Used for validation, test-time inference and any fusion experiment.  The
    transform is always deterministic (no augmentation) so metrics are stable
    across runs.
    """

    def __init__(
        self,
        cfg: Dict[str, Any],
        split: str,
        max_images: int = 8,
        base: Optional[ChestXrayDataset] = None,
    ) -> None:
        self.cfg = cfg
        self.split = split
        self.max_images = int(max_images)
        self.base = base or ChestXrayDataset(cfg, split, train=False, dedupe_images=False)
        self.study_to_indices = self.base.study_groups()
        self.study_ids = list(self.study_to_indices.keys())
        self.image_size = self.base.image_size

        too_many = [sid for sid, idx in self.study_to_indices.items() if len(idx) > self.max_images]
        if too_many:
            raise ValueError(
                f"{len(too_many)} study(ies) exceed max_images={self.max_images}, "
                f"first: {too_many[0]} with {len(self.study_to_indices[too_many[0]])} images"
            )

    def __len__(self) -> int:
        return len(self.study_ids)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        study_id = self.study_ids[index]
        indices = self.study_to_indices[study_id]
        images = [self.base.transform(self.base.paths[i]) for i in indices]
        first = indices[0]
        frame = self.base.frame.iloc[first]
        item = {
            "images": torch.stack(images, dim=0),                # [n, 3, H, W]
            "labels": torch.from_numpy(self.base.labels[first]),   # [C]
            "valid_mask": torch.from_numpy(self.base.valid_masks[first]),
            "view_index": torch.from_numpy(
                self.base.view_indices[indices].astype(np.int64)
            ),                                                   # [n]
            "study_id": study_id,
            "subject_id": str(frame["Subject_id"]),
            "n_images": len(indices),
            "image_index": indices,
        }
        if self.base.soft_labels is not None:
            item["soft"] = torch.from_numpy(self.base.soft_labels[first])
            item["soft_valid"] = torch.tensor(self.base.soft_valid[first])
        return item


def collate_study_batch(batch: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Pad variable-length studies to the batch maximum."""
    batch_size = len(batch)
    max_n = max(item["n_images"] for item in batch)
    channels, height, width = batch[0]["images"].shape[1:]

    images = torch.zeros(batch_size, max_n, channels, height, width, dtype=torch.float32)
    image_mask = torch.zeros(batch_size, max_n, dtype=torch.float32)
    view_index = torch.full(
        (batch_size, max_n), -1, dtype=torch.long
    )

    for i, item in enumerate(batch):
        n = item["n_images"]
        images[i, :n] = item["images"]
        image_mask[i, :n] = 1.0
        view_index[i, :n] = item["view_index"]

    out = {
        "images": images,
        "image_mask": image_mask,
        "view_index": view_index,
        "labels": torch.stack([item["labels"] for item in batch]),
        "valid_mask": torch.stack([item["valid_mask"] for item in batch]),
        "study_id": [item["study_id"] for item in batch],
        "subject_id": [item["subject_id"] for item in batch],
        "n_images": torch.tensor([item["n_images"] for item in batch], dtype=torch.long),
        "image_index": [list(item["image_index"]) for item in batch],
    }
    if all("soft" in item for item in batch):
        out["soft"] = torch.stack([item["soft"] for item in batch])
        out["soft_valid"] = torch.stack([item["soft_valid"] for item in batch])
    return out


def build_study_dataloader(
    cfg: Dict[str, Any],
    split: str,
    batch_size: Optional[int] = None,
    num_workers: Optional[int] = None,
    max_images: int = 8,
    dataset: Optional[StudyDataset] = None,
    shuffle: bool = False,
    drop_last: bool = False,
) -> DataLoader:
    loader_cfg = cfg.get("dataloader", {})
    dataset = dataset or StudyDataset(cfg, split, max_images=max_images)
    batch_size = int(batch_size or loader_cfg.get("study_batch_size", 8))
    num_workers = int(
        loader_cfg.get("num_workers", cfg.get("project", {}).get("num_workers", 8))
        if num_workers is None
        else num_workers
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=bool(loader_cfg.get("pin_memory", True)) and torch.cuda.is_available(),
        drop_last=drop_last,
        persistent_workers=bool(loader_cfg.get("persistent_workers", True)) and num_workers > 0,
        worker_init_fn=worker_init_fn,
        collate_fn=collate_study_batch,
    )


def build_view_balanced_sampler(
    dataset: ChestXrayDataset,
    max_ratio: float = 10.0,
) -> WeightedRandomSampler:
    """Balance the (view group x No-Finding) strata of the training split.

    AP films are over-represented and also contain more disease, so plain
    image sampling lets the network learn "AP -> abnormal".  Equalising the
    six strata keeps each view x finding combination equally represented.
    """
    vocab = dataset.cfg["data"].get("view_vocab", {})
    ap_id = int(vocab.get("AP", 0))
    pa_id = int(vocab.get("PA", 1))
    views = dataset.view_indices
    group = np.where(views == ap_id, 0, np.where(views == pa_id, 1, 2))
    has_finding = (dataset.labels[:, -1] < 0.5).astype(int)
    strata = group * 2 + has_finding
    counts = np.bincount(strata, minlength=6).astype(np.float64)
    per_stratum = np.zeros_like(counts)
    per_stratum[counts > 0] = 1.0 / counts[counts > 0]

    weights = per_stratum[strata]
    positive = weights[weights > 0]
    if positive.size:
        # Cap the largest oversampling factor so rare strata cannot dominate.
        weights = np.clip(weights, positive.min(), positive.min() * float(max_ratio))
    return WeightedRandomSampler(
        torch.as_tensor(weights, dtype=torch.double),
        num_samples=len(dataset),
        replacement=True,
    )


def build_study_balanced_sampler(
    dataset: ChestXrayDataset,
    alpha: float = 1.0,
    max_ratio: float = 10.0,
) -> WeightedRandomSampler:
    """Give every study the same expected exposure regardless of image count.

    Training is image-level while scoring averages over the images of a study,
    so a two-view study is seen twice as often as an AP-only study.  On the
    held-out valid split the AP-only group is the largest and weakest (51.5%
    of studies, ~13 macro-AUC points below the rest), so the asymmetry is
    worth reducing for training.  ``alpha=1`` gives every study one unit of
    weight, ``alpha=0.5`` only halves the imbalance.
    """
    counts = np.bincount(dataset.study_index)
    per_image = 1.0 / counts[dataset.study_index].astype(np.float64)
    weights = per_image ** float(alpha)
    weights = weights / weights.mean()
    weights = np.clip(weights, 0.0, float(max_ratio))
    return WeightedRandomSampler(
        torch.as_tensor(weights, dtype=torch.double),
        num_samples=len(dataset),
        replacement=True,
    )


def build_dataloader(
    cfg: Dict[str, Any],
    split: str,
    train: bool = False,
    batch_size: Optional[int] = None,
    shuffle: Optional[bool] = None,
    num_workers: Optional[int] = None,
    dataset: Optional[ChestXrayDataset] = None,
) -> DataLoader:
    loader_cfg = cfg.get("dataloader", {})
    if dataset is None:
        dataset = ChestXrayDataset(cfg, split, train=train)

    batch_size = int(batch_size or loader_cfg.get("batch_size", 16))
    num_workers = int(
        loader_cfg.get("num_workers", cfg.get("project", {}).get("num_workers", 8))
        if num_workers is None
        else num_workers
    )
    if shuffle is None:
        shuffle = train

    sampler = None
    sampler_name = str(loader_cfg.get("sampler", "")).lower()
    if train and sampler_name == "view_balanced":
        sampler = build_view_balanced_sampler(
            dataset, max_ratio=float(loader_cfg.get("view_balance_max_ratio", 10.0))
        )
        shuffle = False
    elif train and sampler_name == "study_balanced":
        sampler = build_study_balanced_sampler(
            dataset,
            alpha=float(loader_cfg.get("study_balance_alpha", 1.0)),
            max_ratio=float(loader_cfg.get("study_balance_max_ratio", 10.0)),
        )
        shuffle = False

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle if sampler is None else False,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=bool(loader_cfg.get("pin_memory", True)) and torch.cuda.is_available(),
        drop_last=bool(loader_cfg.get("drop_last", True)) and train,
        persistent_workers=bool(loader_cfg.get("persistent_workers", True)) and num_workers > 0,
        worker_init_fn=worker_init_fn,
    )


# ###########################################################################
# Training loop
# ###########################################################################

def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def model_summary_lines(
    model: Any, cfg: Dict[str, Any], device: Any, data_stats: Optional[Dict[str, Any]] = None
) -> List[str]:
    """One-line-per-item summary logged once at the start of a training run."""
    train_cfg = cfg.get("train", {})
    data_stats = data_stats or {}
    total = count_parameters(model)
    trainable = count_parameters(model, trainable_only=True)
    lines = [
        f"backbone       : {train_cfg.get('backbone')} | "
        f"image_size {cfg['preprocess']['image_size']} | dropout {train_cfg.get('dropout')}",
        f"parameters     : {total / 1e6:.2f}M total | {trainable / 1e6:.2f}M trainable",
        f"device         : {device} | pretrained={train_cfg.get('pretrained', False)} | "
        f"seed {cfg.get('project', {}).get('seed')}",
    ]
    if data_stats:
        lines.append(
            "data           : "
            f"{data_stats.get('train_images', 0)} train images / "
            f"{data_stats.get('train_studies', 0)} studies | "
            f"{data_stats.get('val_images', 0)} val images / "
            f"{data_stats.get('val_studies', 0)} studies"
        )
    return lines


class Trainer:
    def __init__(
        self,
        cfg: Dict[str, Any],
        exp_dir: str | Path,
        logger: Optional[Any] = None,
        train_dataset=None,
        val_dataset: Optional[StudyDataset] = None,
    ) -> None:
        self.cfg = cfg
        self.train_cfg = cfg.get("train", {})
        self.class_ids = [int(c) for c in cfg["data"]["class_ids"]]
        self.num_classes = len(self.class_ids)
        self.exp_dir = ensure_dir(exp_dir)
        self.ckpt_dir = ensure_dir(self.exp_dir / "checkpoints")
        self.logger = logger or get_logger("train", self.exp_dir / "train.log")

        self.seed = int(cfg.get("project", {}).get("seed", 42))
        set_seed(self.seed)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.amp = bool(self.train_cfg.get("amp", True)) and self.device.type == "cuda"
        self.epochs = int(self.train_cfg.get("epochs", 30))
        self.patience = int(self.train_cfg.get("patience", 8))
        self.min_delta = float(self.train_cfg.get("min_delta", 1e-4))
        self.threshold = float(cfg.get("metrics", {}).get("threshold", 0.5))
        self.eval_fusion = str(self.train_cfg.get("eval_fusion", "mean")).lower()
        self.max_images = int(self.train_cfg.get("max_images_per_study", 8))
        self.log_interval = int(self.train_cfg.get("log_interval", 50))
        # `train_split` may name a pool (e.g. train_full = train + valid).
        self.train_split = str(self.train_cfg.get("train_split", "train"))
        # Fixed schedule without a held-out split.
        self.validate = bool(self.train_cfg.get("validate", True))

        # ---- Data ----------------------------------------------------------
        if train_dataset is None:
            train_dataset = ChestXrayDataset(cfg, self.train_split, train=True)
        self.train_dataset = train_dataset
        # Knowledge distillation: teacher soft targets are stored per study and
        # broadcast to every image by ChestXrayDataset.
        self.distill_cfg = cfg.get("distill") or {}
        self.distill_alpha = float(self.distill_cfg.get("alpha", 0.0) or 0.0)
        self.distill_enabled = bool(
            self.distill_alpha > 0.0
            and getattr(self.train_dataset, "soft_labels", None) is not None
        )
        # Study-level training: one item holds all images of a study.
        self.study_level = bool((cfg.get("loss") or {}).get("study_level", False))
        if self.study_level:
            # Variable image counts per batch make cuDNN autotune useless.
            torch.backends.cudnn.benchmark = False
            self.train_study_dataset = StudyDataset(
                cfg, self.train_split, max_images=self.max_images, base=train_dataset
            )
            self.train_loader = build_study_dataloader(
                cfg,
                self.train_split,
                dataset=self.train_study_dataset,
                max_images=self.max_images,
                shuffle=True,
                drop_last=True,
                batch_size=int(
                    (cfg.get("dataloader") or {}).get(
                        "study_train_batch_size",
                        (cfg.get("dataloader") or {}).get("study_batch_size", 8),
                    )
                ),
            )
        else:
            self.train_study_dataset = None
            self.train_loader = build_dataloader(
                cfg, self.train_split, train=True, dataset=train_dataset
            )
        if self.validate:
            self.val_dataset = val_dataset or StudyDataset(
                cfg, "valid", max_images=self.max_images
            )
            self.val_loader = build_study_dataloader(
                cfg, "valid", dataset=self.val_dataset, max_images=self.max_images
            )
        else:
            self.val_dataset = None
            self.val_loader = None

        # ---- Model / loss / optimiser --------------------------------------
        self.model: XrayClassifier = build_model(cfg).to(self.device)
        self.criterion = build_loss(
            cfg,
            self.train_dataset.labels,
            self.train_dataset.valid_masks,
            device=self.device,
        )
        base_lr = float(self.train_cfg.get("lr", 1e-3))
        backbone_lr = float(self.train_cfg.get("backbone_lr", base_lr))
        head_lr = float(self.train_cfg.get("head_lr", base_lr))
        weight_decay = float(self.train_cfg.get("weight_decay", 1e-4))
        if backbone_lr != base_lr or head_lr != base_lr:
            # Fine-tuning a large pretrained ViT: keep the backbone at a lower
            # LR than the freshly initialised 10-class head.
            backbone_params = [
                p for n, p in self.model.named_parameters() if n.startswith("encoder.")
            ]
            head_params = [
                p for n, p in self.model.named_parameters() if not n.startswith("encoder.")
            ]
            groups = []
            if backbone_params:
                groups.append({"params": backbone_params, "lr": backbone_lr})
            if head_params:
                groups.append({"params": head_params, "lr": head_lr})
            self.optimizer = torch.optim.AdamW(
                groups, lr=base_lr, weight_decay=weight_decay
            )
        else:
            self.optimizer = torch.optim.AdamW(
                self.model.parameters(), lr=base_lr, weight_decay=weight_decay
            )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=max(1, self.epochs),
            eta_min=min(backbone_lr, head_lr)
            * float(self.train_cfg.get("min_lr_ratio", 0.01)),
        )
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp)
        self.grad_clip = float(self.train_cfg.get("grad_clip_norm", 5.0))
        # Batch-level mixing; 0.0 disables both.
        aug_cfg = cfg.get("augment", {})
        self.mixup_alpha = float(aug_cfg.get("mixup_alpha", 0.0))
        self.cutmix_alpha = float(aug_cfg.get("cutmix_alpha", 0.0))

        # Exponential moving average of the weights.
        self.ema_enabled = bool(self.train_cfg.get("ema", False))
        self.ema_decay = float(self.train_cfg.get("ema_decay", 0.999))
        self.ema_state: Optional[Dict[str, torch.Tensor]] = None
        self._raw_state: Optional[Dict[str, torch.Tensor]] = None
        if self.ema_enabled:
            self.ema_state = {
                key: value.detach().clone()
                for key, value in self.model.state_dict().items()
            }

        # Per-class view vocabulary (for grouped reporting).
        vocab = cfg["data"].get("view_vocab", {})
        self.view_names = {int(v): str(k) for k, v in vocab.items()}

        self.history: List[Dict[str, Any]] = []
        self.best_score: Optional[float] = None
        self.best_epoch: int = -1
        self.bad_epochs: int = 0
        self.start_epoch: int = 0

        self.logger.info(f"experiment dir : {self.exp_dir}")
        data_stats = {
            "train_images": len(self.train_dataset),
            "train_studies": len(self.train_dataset.study_groups()),
            "val_studies": len(self.val_dataset) if self.val_dataset else 0,
            "val_images": (
                sum(len(v) for v in self.val_dataset.study_to_indices.values())
                if self.val_dataset
                else 0
            ),
        }
        for line in model_summary_lines(self.model, cfg, self.device, data_stats):
            self.logger.info(line)
        self.logger.info(
            f"criterion      : {getattr(self.criterion, 'name', type(self.criterion).__name__)}"
            f" | amp={self.amp} | epoch log interval={self.log_interval} batches"
            f" | study_level={self.study_level}"
        )
        self.logger.info(
            f"distillation   : alpha={self.distill_alpha:.2f} "
            f"| enabled={self.distill_enabled}"
        )
        self.logger.info(
            f"sampler        : "
            f"{str((cfg.get('dataloader') or {}).get('sampler') or 'random')}"
        )

    # ------------------------------------------------------------------ #
    # Checkpointing
    # ------------------------------------------------------------------ #
    def _state_dict(self) -> Dict[str, Any]:
        return {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "scaler": self.scaler.state_dict(),
            "epoch": self.start_epoch,
            "last_completed_epoch": self.start_epoch,
            "best_score": self.best_score,
            "best_epoch": self.best_epoch,
            "bad_epochs": self.bad_epochs,
            "history": self.history,
            "config": self.cfg,
            "model_meta": model_metadata(self.model),
        }

    def save_checkpoint(self, path: Path, is_best: bool = False) -> None:
        torch.save(self._state_dict(), path)
        if is_best:
            torch.save(self._state_dict(), self.ckpt_dir / "best.pth")

    def load_weights_only(self, path: str | Path) -> None:
        """Initialise the model from another checkpoint without restoring the
        optimiser, scheduler, epoch counter, EMA or early-stopping state.

        Used for 448 -> 320 fine-tuning/distillation: the architecture is the
        same DenseNet-169, only the input resolution changes.
        """
        path = resolve_path(path)
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        state = checkpoint.get("model", checkpoint)
        state = {
            key: (value.float() if torch.is_tensor(value) and value.is_floating_point() else value)
            for key, value in state.items()
        }
        self.model.load_state_dict(state, strict=True)
        if self.ema_state is not None:
            self.ema_state = {
                key: value.detach().clone()
                for key, value in self.model.state_dict().items()
            }
        self.start_epoch = 0
        self.best_score = None
        self.best_epoch = -1
        self.bad_epochs = 0
        self.history = []
        self.logger.info(
            f"initialised weights from {path} "
            f"(optimizer/scheduler/EMA/early-stop state reset)"
        )

    def load_checkpoint(self, path: str | Path, load_optimizer: bool = True) -> None:
        path = resolve_path(path)
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint["model"])
        if load_optimizer and "optimizer" in checkpoint:
            self.optimizer.load_state_dict(checkpoint["optimizer"])
            self.scheduler.load_state_dict(checkpoint["scheduler"])
            self.scaler.load_state_dict(checkpoint.get("scaler", {}))
        self.start_epoch = int(checkpoint.get("epoch", 0))
        self.best_score = checkpoint.get("best_score")
        self.best_epoch = int(checkpoint.get("best_epoch", -1))
        self.bad_epochs = int(checkpoint.get("bad_epochs", 0))
        self.history = list(checkpoint.get("history", []))
        self.logger.info(
            f"resumed from {path} at epoch {self.start_epoch} "
            f"(best AUC {self.best_score})"
        )

    # ------------------------------------------------------------------ #
    # Train
    # ------------------------------------------------------------------ #
    def _mix_batch(
        self,
        images: torch.Tensor,
        labels: torch.Tensor,
        masks: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """MixUp or CutMix one image batch.

        Targets and validity masks are mixed with the same coefficient.  A
        class stays supervised only where both source studies carry a definite
        label, so uncertain (-1) entries never leak a soft target.
        """
        if self.mixup_alpha <= 0.0 and self.cutmix_alpha <= 0.0:
            return images, labels, masks
        use_cutmix = self.cutmix_alpha > 0.0 and np.random.rand() < 0.5
        alpha = self.cutmix_alpha if use_cutmix else self.mixup_alpha
        lam = float(np.random.beta(alpha, alpha))
        lam = max(lam, 1.0 - lam)
        perm = torch.randperm(images.shape[0], device=images.device)
        if use_cutmix:
            height, width = images.shape[-2:]
            ratio = float(np.sqrt(1.0 - lam))
            edges = [
                int(round(height * ratio)), int(round(width * ratio)),
                int(np.random.randint(height)), int(np.random.randint(width)),
            ]
            cut_h, cut_w, center_y, center_x = edges
            y1, y2 = max(center_y - cut_h // 2, 0), min(center_y + cut_h // 2, height)
            x1, x2 = max(center_x - cut_w // 2, 0), min(center_x + cut_w // 2, width)
            images = images.clone()
            images[:, :, y1:y2, x1:x2] = images[perm][:, :, y1:y2, x1:x2]
            lam = 1.0 - ((y2 - y1) * (x2 - x1) / float(height * width))
        else:
            images = lam * images + (1.0 - lam) * images[perm]
        labels = lam * labels + (1.0 - lam) * labels[perm]
        masks = masks * masks[perm]
        return images, labels, masks

    def _study_batch_loss(self, batch: Dict[str, Any]) -> tuple[torch.Tensor, int]:
        """Forward one study batch and return (study-level loss, n_studies).

        Image probabilities are averaged inside each study *before* the BCE,
        so p_s = mean_j sigmoid(z_sj) and every study contributes exactly once
        regardless of how many radiographs it contains.  Padded slots never
        reach the network, so a wide study cannot re-weight the batch.
        """
        images = batch["images"].to(self.device, non_blocking=True)
        image_mask = batch["image_mask"].to(self.device, non_blocking=True)
        labels = batch["labels"].to(self.device, non_blocking=True)
        masks = batch["valid_mask"].to(self.device, non_blocking=True)
        view_index = batch["view_index"].to(self.device, non_blocking=True)

        b, n, c, h, w = images.shape
        flat = images.view(b * n, c, h, w)
        valid = image_mask.view(-1) > 0.5
        with torch.amp.autocast("cuda", enabled=self.amp):
            logits = self.model(flat[valid], view_index.view(-1)[valid])
        probs = torch.sigmoid(logits.float())
        pooled = probs.new_zeros(b * n, self.num_classes)
        pooled[valid] = probs
        pooled = pooled.view(b, n, self.num_classes)
        pooled = aggregate_study_probs(pooled, image_mask, "mean")
        # 配置的 criterion（BCE/ASL/...）统一作用在 study 概率的 logit 上,
        # 与验证/提交的 mean 聚合保持一致。
        loss = self.criterion(
            torch.logit(pooled.clamp(1e-6, 1.0 - 1e-6)), labels, masks
        )
        if self.distill_enabled and "soft" in batch:
            soft = batch["soft"].to(self.device, non_blocking=True)
            soft_valid = batch["soft_valid"].to(self.device, non_blocking=True)
            soft_mask = masks * soft_valid.unsqueeze(1)
            loss_soft = masked_bce_on_probs(pooled, soft, soft_mask, 0.0)
            loss = (1.0 - self.distill_alpha) * loss + self.distill_alpha * loss_soft
        return loss, b

    def train_epoch(self, epoch: int) -> Dict[str, float]:
        self.model.train()
        total_loss = 0.0
        total_units = 0
        start = time.perf_counter()
        total_batches = len(self.train_loader)
        lr = self.optimizer.param_groups[0]["lr"]
        unit = "studies" if self.study_level else "images"
        self.logger.info(
            f"epoch {epoch + 1}/{self.epochs} start | {total_batches} batches "
            f"| batch_size {self.train_loader.batch_size} {unit} | lr {lr:.2e}"
        )

        for step, batch in enumerate(self.train_loader, start=1):
            self.optimizer.zero_grad(set_to_none=True)
            if self.study_level:
                loss, units = self._study_batch_loss(batch)
            else:
                images = batch["image"].to(self.device, non_blocking=True)
                labels = batch["labels"].to(self.device, non_blocking=True)
                masks = batch["valid_mask"].to(self.device, non_blocking=True)
                views = batch["view_index"].to(self.device, non_blocking=True)

                images, labels, masks = self._mix_batch(images, labels, masks)

                with torch.amp.autocast("cuda", enabled=self.amp):
                    logits = self.model(images, views)
                    loss = self.criterion(logits, labels, masks)
                if self.distill_enabled and "soft" in batch:
                    soft = batch["soft"].to(self.device, non_blocking=True)
                    soft_valid = batch["soft_valid"].to(self.device, non_blocking=True)
                    soft_mask = masks * soft_valid.unsqueeze(1)
                    loss_soft = masked_bce_on_probs(
                        torch.sigmoid(logits.float()), soft, soft_mask, 0.0
                    )
                    loss = (
                        (1.0 - self.distill_alpha) * loss
                        + self.distill_alpha * loss_soft
                    )
                units = int(images.shape[0])

            if not torch.isfinite(loss):
                self.logger.warning(f"non-finite loss at epoch {epoch}, batch skipped")
                self.optimizer.zero_grad(set_to_none=True)
                continue

            self.scaler.scale(loss).backward()
            if self.grad_clip > 0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()

            if self.ema_state is not None:
                self._ema_update()

            total_loss += float(loss.detach()) * units
            total_units += units

            if step % self.log_interval == 0 or step == total_batches:
                elapsed = time.perf_counter() - start
                speed = total_units / max(elapsed, 1e-6)
                remaining = (total_batches - step) * (elapsed / step)
                self.logger.info(
                    f"  epoch {epoch + 1}/{self.epochs} [{step}/{total_batches}] "
                    f"loss {total_loss / max(total_units, 1):.4f} "
                    f"| {speed:.0f} {unit[:-1]}/s | elapsed {elapsed:.0f}s | eta {remaining:.0f}s"
                )

        elapsed = time.perf_counter() - start
        return {
            "loss": total_loss / max(total_units, 1),
            "images": total_units,
            "seconds": elapsed,
            "images_per_s": total_units / elapsed if elapsed else 0.0,
        }

    # ------------------------------------------------------------------ #
    # Validation
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def evaluate(self, loader: Optional[DataLoader] = None) -> Dict[str, Any]:
        """Run study-level evaluation and return metrics + predictions."""
        loader = loader or self.val_loader
        self.model.eval()
        self.logger.info(
            f"validating {len(loader.dataset)} studies "
            f"({sum(len(v) for v in loader.dataset.study_to_indices.values())} images) ..."
        )

        all_probs: List[np.ndarray] = []
        all_labels: List[np.ndarray] = []
        all_masks: List[np.ndarray] = []
        study_ids: List[str] = []
        view_groups: List[str] = []

        total_loss = 0.0
        total_images = 0

        for batch in loader:
            images = batch["images"].to(self.device, non_blocking=True)
            image_mask = batch["image_mask"].to(self.device, non_blocking=True)
            labels = batch["labels"].to(self.device, non_blocking=True)
            masks = batch["valid_mask"].to(self.device, non_blocking=True)
            view_index = batch["view_index"]
            counts = batch["n_images"].to(self.device)

            b, n, c, h, w = images.shape
            flat = images.view(b * n, c, h, w)
            valid_flat = image_mask.view(-1) > 0.5
            views_flat = view_index.view(-1).to(self.device)
            with torch.amp.autocast("cuda", enabled=self.amp):
                logits = self.model(flat, views_flat)
                # Every image inherits its study's labels; padded images are dropped.
                targets_img = torch.repeat_interleave(labels, counts, dim=0)
                masks_img = torch.repeat_interleave(masks, counts, dim=0)
                loss = self.criterion(logits[valid_flat], targets_img, masks_img)
            probs = torch.sigmoid(logits.float()).view(b, n, self.num_classes)

            total_loss += float(loss) * b
            total_images += b

            for i in range(b):
                count = int(batch["n_images"][i])
                study_probs = probs[i, :count]
                aggregated = aggregate_study_probs(
                    study_probs, mode=self.eval_fusion
                )
                all_probs.append(aggregated.cpu().numpy())
                all_labels.append(labels[i].cpu().numpy())
                all_masks.append(masks[i].cpu().numpy())
                study_ids.append(str(batch["study_id"][i]))

                views = sorted(
                    {
                        self.view_names.get(int(v), str(int(v)))
                        for v in view_index[i, :count].tolist()
                        if int(v) >= 0
                    }
                )
                view_groups.append("+".join(views) if views else "NA")

        y_prob = np.stack(all_probs)
        y_true = np.stack(all_labels)
        valid_mask = np.stack(all_masks)

        exclude_ids = (int(self.cfg["data"].get("no_finding_id", 10)),)
        metrics = compute_metrics(
            y_true, y_prob, self.class_ids, threshold=self.threshold,
            valid_mask=valid_mask, exclude_ids=exclude_ids,
        )
        metrics["loss"] = total_loss / max(len(loader.dataset), 1)
        metrics["n_studies"] = len(study_ids)

        # Group metrics by study view composition (AP-only, PA-only, other).
        group = np.array(
            [("AP" if g == "AP" else ("PA" if g == "PA" else "OTHER")) for g in view_groups]
        )
        metrics["groups"] = compute_group_metrics(
            y_true, y_prob, group, self.class_ids,
            threshold=self.threshold, valid_mask=valid_mask,
            exclude_ids=exclude_ids,
        )

        return {
            "metrics": metrics,
            "probs": y_prob,
            "labels": y_true,
            "valid_mask": valid_mask,
            "study_ids": study_ids,
            "view_groups": view_groups,
        }

    # ------------------------------------------------------------------ #
    # Exponential moving average
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def _ema_update(self) -> None:
        decay = self.ema_decay
        for key, value in self.model.state_dict().items():
            shadow = self.ema_state[key]
            if value.dtype.is_floating_point:
                shadow.mul_(decay).add_(value.detach(), alpha=1.0 - decay)
            else:
                shadow.copy_(value.detach())

    def _apply_ema(self) -> None:
        self._raw_state = {
            key: value.detach().clone()
            for key, value in self.model.state_dict().items()
        }
        self.model.load_state_dict(self.ema_state, strict=True)

    def _restore_raw(self) -> None:
        if self._raw_state is not None:
            self.model.load_state_dict(self._raw_state, strict=True)
            self._raw_state = None

    # ------------------------------------------------------------------ #
    # Fit
    # ------------------------------------------------------------------ #
    def fit(self) -> Dict[str, Any]:
        for epoch in range(self.start_epoch, self.epochs):
            display_epoch = epoch + 1
            self.start_epoch = display_epoch
            train_stats = self.train_epoch(epoch)
            self.scheduler.step()

            if not self.validate:
                lr = float(self.optimizer.param_groups[0]["lr"])
                self.history.append(
                    {
                        "epoch": display_epoch,
                        "lr": lr,
                        "train_loss": train_stats["loss"],
                        "train_seconds": train_stats["seconds"],
                        "images_per_s": train_stats["images_per_s"],
                        "val_loss": None,
                        "score": None,
                        "combined": None,
                        "macro_auc": None,
                        "macro_pr_auc": None,
                        "weighted_f1": None,
                        "macro_auc_raw": None,
                        "macro_auc_ema": None,
                        "weights": "ema-final" if self.ema_state is not None else "raw-final",
                        "macro_f1": None,
                        "n_defined_auc": 0,
                        "best_auc": None,
                        "improved": 0,
                        "time": _now(),
                    }
                )
                self._write_log()
                self.logger.info(
                    f"epoch {display_epoch}/{self.epochs} done | "
                    f"train {train_stats['loss']:.4f} | lr {lr:.2e} | "
                    f"{train_stats['seconds']:.0f}s (fixed schedule, no validation)"
                )
                continue

            eval_out = self.evaluate()
            raw_score = eval_out["metrics"]["combined_score"]
            ema_score: Optional[float] = None
            ema_active = False
            if self.ema_state is not None:
                self._apply_ema()
                ema_out = self.evaluate()
                ema_score = ema_out["metrics"]["combined_score"]
                if ema_score is not None and (raw_score is None or ema_score > raw_score):
                    eval_out = ema_out  # model still holds the EMA weights
                    ema_active = True
                else:
                    self._restore_raw()

            metrics = eval_out["metrics"]
            score = metrics["combined_score"] or metrics["macro_auc"]
            lr = float(self.optimizer.param_groups[0]["lr"])

            improved = False
            if score is not None:
                if self.best_score is None or score > self.best_score + self.min_delta:
                    improved = True
                    self.best_score = float(score)
                    self.best_epoch = display_epoch
                    self.bad_epochs = 0
                else:
                    self.bad_epochs += 1

            record = {
                "epoch": display_epoch,
                "lr": lr,
                "train_loss": train_stats["loss"],
                "train_seconds": train_stats["seconds"],
                "images_per_s": train_stats["images_per_s"],
                "val_loss": metrics["loss"],
                "score": score,
                "combined": metrics["combined_score"],
                "macro_auc": metrics["macro_auc"],
                "macro_pr_auc": metrics["macro_pr_auc"],
                "weighted_f1": metrics["weighted_f1"],
                "macro_auc_raw": raw_score,
                "macro_auc_ema": ema_score,
                "weights": "ema" if ema_active else "raw",
                "macro_f1": metrics["macro_f1"],
                "n_defined_auc": metrics["n_defined_auc"],
                "best_auc": self.best_score,
                "improved": int(improved),
                "time": _now(),
            }
            self.history.append(record)
            self._write_log()

            auc_text = f"{score:.4f}" if score is not None else "undefined"
            if ema_score is not None:
                auc_text += (
                    f" (raw {raw_score:.4f} / ema {ema_score:.4f}, "
                    f"keeping {'ema' if ema_active else 'raw'})"
                )
            def _fmt(v: Optional[float]) -> str:
                return f"{v:.4f}" if v is not None else "NA"

            self.logger.info(
                f"epoch {display_epoch}/{self.epochs} done | train {train_stats['loss']:.4f} | "
                f"val {metrics['loss']:.4f} | score {auc_text} | "
                f"AUC {_fmt(metrics['macro_auc'])} | PR-AUC {_fmt(metrics['macro_pr_auc'])} | "
                f"wF1 {_fmt(metrics['weighted_f1'])} | lr {lr:.2e} | "
                f"{train_stats['seconds']:.0f}s"
                + (" | best" if improved else "")
            )

            # last.pth keeps raw weights (matches the optimiser state);
            # best.pth keeps whichever weights won the validation comparison.
            if ema_active:
                if improved:
                    torch.save(self._state_dict(), self.ckpt_dir / "best.pth")
                self._restore_raw()
                torch.save(self._state_dict(), self.ckpt_dir / "last.pth")
            else:
                self.save_checkpoint(self.ckpt_dir / "last.pth", is_best=improved)
            if improved:
                self._save_best_artifacts(eval_out)

            if self.bad_epochs >= self.patience:
                self.logger.info(
                    f"early stopping at epoch {display_epoch}/{self.epochs} "
                    f"(no improvement for {self.bad_epochs} epochs)"
                )
                break

        if not self.validate:
            self._save_final_snapshot()
        self._plot_curves()
        summary = self._final_summary()
        self.logger.info(
            f"done: best macro-AUC {self.best_score} at epoch {self.best_epoch}"
        )
        return summary

    def _save_final_snapshot(self) -> None:
        """Fixed-schedule run: ship the last epoch, EMA weights if enabled."""
        torch.save(self._state_dict(), self.ckpt_dir / "last.pth")
        if self.ema_state is not None:
            self._apply_ema()
        torch.save(self._state_dict(), self.ckpt_dir / "best.pth")
        self._restore_raw()
        self.logger.info(
            f"saved final snapshot after {len(self.history)} epochs "
            f"(weights={'ema' if self.ema_state is not None else 'raw'})"
        )

    # ------------------------------------------------------------------ #
    # Artifacts
    # ------------------------------------------------------------------ #
    def _write_log(self) -> None:
        path = self.exp_dir / "train_log.csv"
        fields = list(self.history[0].keys()) if self.history else []
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for row in self.history:
                writer.writerow(row)

    def _save_best_artifacts(self, eval_out: Dict[str, Any]) -> None:
        metrics = eval_out["metrics"]
        with open(self.exp_dir / "val_metrics_best.json", "w", encoding="utf-8") as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2, default=float)

        rows = metrics_to_rows(metrics, self.class_ids, split="valid")
        pd.DataFrame(rows).to_csv(self.exp_dir / "val_class_metrics.csv", index=False)

        pd.DataFrame(
            {
                "Study_id": eval_out["study_ids"],
                "view_group": eval_out["view_groups"],
                **{
                    f"class_{c}": eval_out["probs"][:, i]
                    for i, c in enumerate(self.class_ids)
                },
                **{
                    f"label_{c}": eval_out["labels"][:, i].astype(int)
                    for i, c in enumerate(self.class_ids)
                },
            }
        ).to_csv(self.exp_dir / "val_study_predictions.csv", index=False, encoding="utf-8")

    def _plot_curves(self) -> None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        if not self.history:
            return
        epochs = [r["epoch"] for r in self.history]
        train_loss = [r["train_loss"] for r in self.history]
        val_loss = [r["val_loss"] for r in self.history]

        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.plot(epochs, train_loss, label="train")
        if any(v is not None for v in val_loss):
            ax.plot(epochs, val_loss, label="valid")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_title("Loss curve")
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(self.exp_dir / "loss_curve.png", dpi=150)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(8, 4.5))
        auc = [
            r["macro_auc"] if r["macro_auc"] is not None else np.nan
            for r in self.history
        ]
        f1 = [
            r["macro_f1"] if r["macro_f1"] is not None else np.nan
            for r in self.history
        ]
        ax.plot(epochs, auc, marker="o", label="macro-AUC (selection)")
        ax.plot(epochs, f1, marker="s", alpha=0.7, label="macro-F1 @0.5")
        if self.best_epoch >= 0:
            ax.axvline(self.best_epoch, color="red", linestyle="--", linewidth=1,
                       label=f"best epoch {self.best_epoch}")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Score")
        ax.set_title("Validation metrics")
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(self.exp_dir / "auc_curve.png", dpi=150)
        plt.close(fig)

    def _final_summary(self) -> Dict[str, Any]:
        best_metrics_path = self.exp_dir / "val_metrics_best.json"
        best_metrics = None
        if best_metrics_path.is_file():
            with open(best_metrics_path, "r", encoding="utf-8") as f:
                best_metrics = json.load(f)

        summary = {
            "experiment_dir": str(self.exp_dir),
            "best_epoch": self.best_epoch,
            "best_macro_auc": self.best_score,
            "epochs_trained": len(self.history),
            "early_stopped": len(self.history) < self.epochs,
            "selection_metric": "study-level macro-AUC",
            "eval_fusion": self.eval_fusion,
            "criterion": getattr(self.criterion, "name", type(self.criterion).__name__),
            "model": model_metadata(self.model),
            "best_metrics": best_metrics,
            "history": self.history,
            "environment": {
                "python": sys.version.split()[0],
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                "platform": platform.platform(),
                "seed": self.seed,
            },
            "config": self.cfg,
        }
        with open(self.exp_dir / "metrics.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2, default=float)
        return summary
