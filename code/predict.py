"""Inference entry points shared by `cost.py` and the CLI."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from model import XrayClassifier, build_model
from utils import XrayTransform, load_config, read_image_fast, resolve_path

# Frozen members used by the final submission.
ENSEMBLE: List[str] = [
    "model/b0_384_imagenet.pth",
    "model/d121_320_imagenet.pth",
    "model/densenet169_320_imagenet.pth",
    "model/cnxsmall22k_s7_320.pth",
    "model/effv2m21k_320.pth",
    "model/cnxsmall_bce_320.pth",
]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def load_model_from_checkpoint(
    checkpoint_path: str | Path,
    device: torch.device,
    cfg: Optional[Dict[str, Any]] = None,
) -> Tuple[XrayClassifier, Dict[str, Any], Dict[str, Any]]:
    """Rebuild the model described by the checkpoint and load its weights.

    Returns (model, config, model_metadata).
    """
    path = resolve_path(checkpoint_path)
    checkpoint = torch.load(path, map_location=device, weights_only=False)

    checkpoint_cfg = checkpoint.get("config")
    if cfg is None:
        if not checkpoint_cfg:
            raise ValueError("Checkpoint has no config; pass --config explicitly")
        cfg = checkpoint_cfg
    else:
        # Keep architecture-relevant fields from the checkpoint (training cfg may
        # have been edited afterwards).
        if checkpoint_cfg:
            cfg["train"]["backbone"] = checkpoint_cfg["train"]["backbone"]
            cfg["train"]["pretrained"] = checkpoint_cfg["train"].get("pretrained", False)
            cfg["train"]["dropout"] = checkpoint_cfg["train"].get("dropout", 0.2)
            cfg["train"]["view_conditioning"] = checkpoint_cfg["train"].get(
                "view_conditioning", False
            )
            cfg["train"]["view_dim"] = checkpoint_cfg["train"].get("view_dim", 16)
            cfg["preprocess"]["image_size"] = checkpoint_cfg["preprocess"]["image_size"]
            cfg["preprocess"]["normalize_mode"] = checkpoint_cfg["preprocess"].get(
                "normalize_mode", cfg["preprocess"].get("normalize_mode", "dataset")
            )
            for key in ("dataset_mean", "dataset_std", "mean", "std", "pad_value"):
                if key in checkpoint_cfg["preprocess"]:
                    cfg["preprocess"][key] = checkpoint_cfg["preprocess"][key]

    # Weights come from the checkpoint; skip torchvision downloads at load time.
    cfg["train"]["pretrained"] = False
    model = build_model(cfg).to(device)
    state = checkpoint["model"]
    if any(v.is_floating_point() and v.dtype != torch.float32 for v in state.values()):
        # Members are stored as fp16; compute in fp32.
        state = {k: (v.float() if v.is_floating_point() else v) for k, v in state.items()}
    model.load_state_dict(state)
    model.eval()
    meta = checkpoint.get("model_meta", {})
    completed = len(checkpoint.get("history", [])) or checkpoint.get("last_completed_epoch") \
        or checkpoint.get("epoch")
    meta.update({"epoch": completed, "best_score": checkpoint.get("best_score")})
    return model, cfg, meta


@torch.no_grad()
def predict_study_loader(
    model: XrayClassifier,
    loader: DataLoader,
    device: torch.device,
    num_classes: int,
    modes: Sequence[str] = ("mean",),
    amp: bool = True,
    return_image_probs: bool = False,
) -> Dict[str, Any]:
    """Run inference over a study loader and aggregate image probabilities.

    Returns per-study probabilities for every requested mode, plus study ids,
    labels, masks and view strings for reporting.
    """
    model.eval()
    modes = list(dict.fromkeys(modes))

    base_dataset = getattr(loader.dataset, "base", loader.dataset)
    view_lookup = {
        int(v): str(k) for k, v in base_dataset.cfg["data"].get("view_vocab", {}).items()
    }

    study_ids: List[str] = []
    study_probs: Dict[str, List[np.ndarray]] = {m: [] for m in modes}
    labels: List[np.ndarray] = []
    masks: List[np.ndarray] = []
    view_groups: List[str] = []
    subject_ids: List[str] = []
    image_index: List[List[int]] = []
    image_probs: List[np.ndarray] = []
    image_study_ids: List[str] = []

    use_amp = amp and device.type == "cuda"

    for batch in loader:
        images = batch["images"].to(device, non_blocking=True)
        b, n, c, h, w = images.shape
        views = batch["view_index"].to(device).view(-1)
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(images.view(b * n, c, h, w), views)
        probs = torch.sigmoid(logits.float()).view(b, n, num_classes)

        if return_image_probs:
            for i in range(b):
                count = int(batch["n_images"][i])
                image_probs.append(probs[i, :count].cpu().numpy())
                image_study_ids.extend([str(batch["study_id"][i])] * count)

        for i in range(b):
            count = int(batch["n_images"][i])
            study_prob = probs[i, :count]
            for mode in modes:
                if mode == "max":
                    aggregated = study_prob.max(dim=0).values
                else:
                    aggregated = study_prob.mean(dim=0)
                study_probs[mode].append(aggregated.cpu().numpy())

            study_ids.append(str(batch["study_id"][i]))
            subject_ids.append(str(batch["subject_id"][i]))
            labels.append(batch["labels"][i].cpu().numpy())
            masks.append(batch["valid_mask"][i].cpu().numpy())
            image_index.append(list(batch["image_index"][i]) if "image_index" in batch else [])

            views = []
            for v in batch["view_index"][i, :count].tolist():
                if int(v) < 0:
                    continue
                views.append(view_lookup.get(int(v), str(int(v))))
            view_groups.append("+".join(sorted(set(views))) if views else "NA")

    out: Dict[str, Any] = {
        "study_ids": study_ids,
        "subject_ids": subject_ids,
        "labels": np.stack(labels) if labels else np.zeros((0, num_classes)),
        "valid_mask": np.stack(masks) if masks else np.zeros((0, num_classes)),
        "view_groups": view_groups,
        "image_index": image_index,
        "probs": {m: np.stack(v) for m, v in study_probs.items()},
    }
    if return_image_probs:
        out["image_probs"] = np.concatenate(image_probs, axis=0) if image_probs else np.zeros((0, num_classes))
        out["image_study_ids"] = image_study_ids
    return out


def preprocess_signature(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Pixel-affecting preprocess fields; must match to share a batch."""
    pre = cfg.get("preprocess", {})
    keys = (
        "image_size", "pad_value", "normalize_mode", "mean", "std",
        "dataset_mean", "dataset_std",
    )
    return {k: pre.get(k) for k in keys}


@torch.inference_mode()
def forward_members(
    models: Sequence[XrayClassifier],
    images: torch.Tensor,
    views: torch.Tensor,
    num_classes: int,
    amp: bool = True,
    channels_last: bool = False,
    chunk_size: int = 1,
) -> List[torch.Tensor]:
    """Run every member on the same images and return per-member GPU probs.

    `chunk_size` fixes the forward batch shape: the tail is padded by
    repeating the last image.  cuDNN builds a plan per shape (seconds on some
    machines), so a constant shape keeps that to a single one-off.
    """
    n_images = int(images.shape[0])
    if n_images == 0:
        return [torch.zeros((0, num_classes), device=images.device) for _ in models]
    step = int(chunk_size) if chunk_size and chunk_size > 0 else n_images
    if step > 0 and n_images % step:
        pad = step - (n_images % step)
        images = torch.cat([images, images[-1:].expand(pad, -1, -1, -1)], dim=0)
        views = torch.cat([views, views[-1:].expand(pad)], dim=0)
    if channels_last:
        images = images.contiguous(memory_format=torch.channels_last)

    use_amp = amp and images.device.type == "cuda"
    outputs: List[torch.Tensor] = []
    for model in models:
        chunks_out = []
        for start in range(0, images.shape[0], step):
            stop = start + step
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(images[start:stop], views[start:stop])
            chunks_out.append(torch.sigmoid(logits.float()))
        outputs.append(torch.cat(chunks_out, dim=0)[:n_images])
    return outputs


@torch.inference_mode()
def predict_study_loader_multi(
    models: Sequence[XrayClassifier],
    loader: DataLoader,
    device: torch.device,
    num_classes: int,
    modes: Sequence[str] = ("mean",),
    amp: bool = True,
    channels_last: bool = False,
    chunk_size: int = 16,
    model_names: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Run several models over the *same* preprocessed batch.

    Unlike calling :func:`predict_study_loader` once per member, the loader is
    iterated once: JPEG decode, letterbox and normalisation are shared, and
    padded slots are dropped before the forward pass.  Returns per-member
    study probabilities plus their average.

    Forwards always use a fixed `chunk_size` (the tail is padded by repeating
    the last image).  cuDNN builds a plan per input shape and this environment
    needs ~5 s for a new one, so a constant shape turns that cost into a single
    one-off instead of one stall per distinct study batch size.
    """
    modes = list(dict.fromkeys(modes))
    names = list(model_names) if model_names is not None else [
        f"model_{i}" for i in range(len(models))
    ]
    if len(names) != len(models):
        raise ValueError("model_names must have one entry per model")

    base_dataset = getattr(loader.dataset, "base", loader.dataset)
    view_lookup = {
        int(v): str(k) for k, v in base_dataset.cfg["data"].get("view_vocab", {}).items()
    }

    for model in models:
        model.eval()
        if channels_last:
            model.to(memory_format=torch.channels_last)

    use_amp = amp and device.type == "cuda"
    study_ids: List[str] = []
    subject_ids: List[str] = []
    view_groups: List[str] = []
    image_index: List[List[int]] = []
    labels: List[np.ndarray] = []
    masks: List[np.ndarray] = []
    chunks: Dict[str, Dict[str, List[np.ndarray]]] = {
        name: {mode: [] for mode in modes} for name in names
    }

    for batch in loader:
        images = batch["images"].to(device, non_blocking=True)
        keep = batch["image_mask"].to(device) > 0.5
        flat = images[keep]
        views = batch["view_index"].to(device)[keep]

        b, n_max = keep.shape
        mask = keep.unsqueeze(-1)
        member_probs = forward_members(
            models, flat, views, num_classes, amp=use_amp,
            channels_last=channels_last, chunk_size=chunk_size,
        )
        for name, probs in zip(names, member_probs):
            padded = probs.new_zeros((b, n_max, num_classes))
            padded[keep] = probs
            for mode in modes:
                if mode == "mean":
                    agg = (padded * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
                elif mode == "max":
                    agg = padded.masked_fill(mask <= 0, -1.0).max(dim=1).values
                else:
                    raise ValueError(f"Unknown pooling mode: {mode}")
                chunks[name][mode].append(agg.cpu().numpy())

        study_ids.extend(str(s) for s in batch["study_id"])
        subject_ids.extend(str(s) for s in batch["subject_id"])
        labels.extend(batch["labels"].cpu().numpy())
        masks.extend(batch["valid_mask"].cpu().numpy())
        image_index.extend(list(x) for x in batch["image_index"])
        for i in range(b):
            count = int(batch["n_images"][i])
            seen = {
                view_lookup.get(int(v), str(int(v)))
                for v in batch["view_index"][i, :count].tolist() if int(v) >= 0
            }
            view_groups.append("+".join(sorted(seen)) if seen else "NA")

    probs_out = {
        name: {
            mode: (np.concatenate(values, axis=0) if values
                   else np.zeros((0, num_classes), dtype=np.float32))
            for mode, values in per_mode.items()
        }
        for name, per_mode in chunks.items()
    }
    return {
        "study_ids": study_ids,
        "subject_ids": subject_ids,
        "labels": np.stack(labels) if labels else np.zeros((0, num_classes)),
        "valid_mask": np.stack(masks) if masks else np.zeros((0, num_classes)),
        "view_groups": view_groups,
        "image_index": image_index,
        "probs": probs_out,
        "ensemble": {
            mode: np.mean([probs_out[name][mode] for name in names], axis=0)
            for mode in modes
        },
        "model_names": names,
    }


# --------------------------------------------------------------------------- #
# Ensemble entry used by cost.py / the CLI
# --------------------------------------------------------------------------- #
def load_ensemble(
    device: torch.device,
    cfg_path: str | None = None,
    checkpoints: Sequence[str] | None = None,
) -> Tuple[List[Any], Dict[str, Any], List[int], List[str], List[Dict[str, Any]]]:
    """Load every frozen member.

    Without ``cfg_path`` the config comes from the checkpoints, so no external
    YAML is needed.  Returns one preprocess signature per member, since members
    do not all use the same input size or normalisation.
    """
    paths = [str(p) for p in (checkpoints or ENSEMBLE)]
    cfg = load_config(cfg_path) if cfg_path else None
    models = []
    signatures: List[Dict[str, Any]] = []
    for path in paths:
        model, cfg, _meta = load_model_from_checkpoint(path, device, cfg)
        model.eval()
        models.append(model)
        signatures.append(preprocess_signature(cfg))
    class_ids = [int(c) for c in cfg["data"]["class_ids"]]
    return models, cfg, class_ids, paths, signatures


def list_images(root: str | Path) -> List[str]:
    """Recursively collect images in a deterministic order."""
    root = resolve_path(str(root))
    files = [
        str(p) for p in sorted(root.rglob("*"))
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    ]
    if not files:
        raise FileNotFoundError(f"no images found under {root}")
    return files


def study_key(path: str) -> Tuple[str, str]:
    """Study_id / Subject_id from `<split>/<Subject>/<Study>/<file>` layouts."""
    parent = Path(path).parent
    return parent.name, parent.parent.name


def group_by_study(paths: Sequence[str]) -> Dict[str, List[str]]:
    groups: Dict[str, List[str]] = {}
    for path in paths:
        study, _subject = study_key(path)
        groups.setdefault(study, []).append(path)
    return groups


class ImageScorer:
    """Frozen ensemble + deterministic preprocessing for one image or study."""

    def __init__(
        self,
        models: Sequence[Any],
        cfg: Dict[str, Any],
        device: torch.device,
        num_classes: int,
        amp: bool = False,
        chunk_size: int = 1,
        model_paths: Optional[Sequence[str]] = None,
        preprocess_cfgs: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> None:
        self.models = list(models)
        self.cfg = cfg
        self.device = device
        self.num_classes = int(num_classes)
        self.chunk_size = int(chunk_size)

        # One transform per distinct preprocessing signature; members can share
        # a forward batch only when their pixel pipeline matches.
        self.groups: List[Tuple[List[int], XrayTransform]] = []
        if preprocess_cfgs is not None and len(preprocess_cfgs) == len(self.models):
            buckets: Dict[Tuple[Any, ...], List[int]] = {}
            for index, sig in enumerate(preprocess_cfgs):
                key = tuple(sorted((k, str(v)) for k, v in sig.items()))
                buckets.setdefault(key, []).append(index)
            for indices in buckets.values():
                sig = preprocess_cfgs[indices[0]]
                self.groups.append((
                    indices,
                    XrayTransform({"preprocess": sig}, train=False, fast_decode=True),
                ))
        else:
            self.groups.append((
                list(range(len(self.models))),
                XrayTransform(cfg, train=False, fast_decode=True),
            ))
        unknown = int(cfg["data"].get("view_vocab", {}).get("UNKNOWN", 0))
        self.view = torch.tensor([unknown], dtype=torch.long, device=device)

        # fp16 autocast; the scoring GPU has no TF32.
        self.amp = bool(amp) and device.type == "cuda"
        if device.type == "cuda":
            # Fixed kernels keep submission.csv and the cost.py rerun identical.
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cuda.matmul.allow_tf32 = False
        for model in self.models:
            model.eval()

        # CUDA Graph replay for batch=1 forwards, captured lazily per member and
        # disabled on any failure.
        self.graph_mode = device.type == "cuda"
        self.graphs: List[Optional[torch.cuda.CUDAGraph]] = [None] * len(self.models)
        self.graph_inputs: List[Optional[torch.Tensor]] = [None] * len(self.models)
        self.graph_outputs: List[Optional[torch.Tensor]] = [None] * len(self.models)

    @torch.inference_mode()
    def _capture(self, index: int, image: torch.Tensor) -> None:
        """Capture one member's batch=1 forward into a CUDA Graph.

        The first call fixes the input shape; later calls copy into the captured
        buffer and replay.
        """
        model = self.models[index]
        buf = torch.empty_like(image)
        buf.copy_(image)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                with torch.amp.autocast("cuda", enabled=self.amp):
                    model(buf, self.view)
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            with torch.amp.autocast("cuda", enabled=self.amp):
                logits = model(buf, self.view)
            output = torch.sigmoid(logits.float())
        self.graphs[index] = graph
        self.graph_inputs[index] = buf
        self.graph_outputs[index] = output

    @torch.inference_mode()
    def _forward(
        self, image: torch.Tensor, indices: Sequence[int], flip: bool
    ) -> np.ndarray:
        if flip:
            image = torch.flip(image, dims=[-1])
        if self.graph_mode:
            try:
                for i in indices:
                    buf = self.graph_inputs[i]
                    if buf is None or buf.shape != image.shape:
                        self._capture(i, image)
                    else:
                        buf.copy_(image)
                for i in indices:
                    self.graphs[i].replay()
                return torch.stack(
                    [self.graph_outputs[i][0] for i in indices]
                ).cpu().numpy()
            except Exception:  # noqa: BLE001 - fall back to eager, never fail
                self.graph_mode = False
                self.graphs = [None] * len(self.models)
                self.graph_inputs = [None] * len(self.models)
                self.graph_outputs = [None] * len(self.models)
        models = [self.models[i] for i in indices]
        member_probs = forward_members(
            models, image, self.view, self.num_classes,
            amp=self.amp, chunk_size=self.chunk_size,
        )
        return np.stack([p[0].cpu().numpy() for p in member_probs], axis=0)

    @torch.inference_mode()
    def _load(self, transforms: Sequence[XrayTransform], path: str) -> List[torch.Tensor]:
        """Decode once, then letterbox/normalise per preprocessing group."""
        image = read_image_fast(path)
        return [
            transform.fast_from(image).unsqueeze(0).to(self.device, non_blocking=True)
            for transform in transforms
        ]

    @torch.inference_mode()
    def _forward_group(
        self,
        indices: Sequence[int],
        images: Sequence[torch.Tensor],
        flip: bool,
    ) -> np.ndarray:
        """Mean-over-images probabilities for one preprocessing group."""
        per_image = [self._forward(im, indices, flip=flip) for im in images]
        return np.stack(per_image, axis=0).mean(axis=0)

    @torch.inference_mode()
    def __call__(self, path: str) -> np.ndarray:
        """Return per-member probabilities, shape [n_models, num_classes]."""
        tensors = self._load([transform for _indices, transform in self.groups], path)
        member = np.zeros((len(self.models), self.num_classes), dtype=np.float32)
        for (indices, _transform), image in zip(self.groups, tensors):
            member[indices] = self._forward_group(indices, [image], flip=False)
        return member

    @torch.inference_mode()
    def score_study(self, paths: Sequence[str]) -> np.ndarray:
        """Study probabilities [n_models, num_classes], mean over images."""
        member = np.zeros((len(self.models), self.num_classes), dtype=np.float32)
        decoded: List[List[torch.Tensor]] = [[] for _ in self.groups]
        for path in paths:
            tensors = self._load([transform for _indices, transform in self.groups], path)
            for group_index, image in enumerate(tensors):
                decoded[group_index].append(image)
        for group_index, (indices, _transform) in enumerate(self.groups):
            member[indices] = self._forward_group(indices, decoded[group_index], flip=False)
        return member


def enforce_no_finding_exclusivity(probs: np.ndarray, class_ids: Sequence[int]) -> np.ndarray:
    """Class 10 (no finding) is mutually exclusive with the 9 findings.

    p10 is clipped to ``1 - max(other classes)``; finding scores are untouched.
    """
    ids = [int(c) for c in class_ids]
    if 10 not in ids or len(ids) < 2:
        return probs
    j = ids.index(10)
    probs[j] = min(float(probs[j]), 1.0 - float(np.delete(probs, j).max()))
    return probs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score an image directory")
    parser.add_argument("--images", type=str, required=True)
    parser.add_argument("--output", type=str, default="submission.csv")
    parser.add_argument("--config", type=str, default="",
                        help="Optional YAML override; default reads the config stored in the checkpoints")
    parser.add_argument("--chunk-size", type=int, default=1)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models, cfg, class_ids, checkpoint_paths, preprocess_cfgs = load_ensemble(
        device, args.config or None
    )
    scorer = ImageScorer(
        models, cfg, device, len(class_ids),
        amp=True, chunk_size=args.chunk_size, model_paths=checkpoint_paths,
        preprocess_cfgs=preprocess_cfgs,
    )

    groups = group_by_study(list_images(args.images))
    rows = []
    for study, paths in groups.items():
        subject = study_key(paths[0])[1]
        probs = enforce_no_finding_exclusivity(
            scorer.score_study(paths).mean(axis=0), class_ids
        )
        for j, class_id in enumerate(class_ids):
            rows.append(
                {
                    "Subject_id": subject,
                    "Study_id": study,
                    "Predict_class": class_id,
                    "Probability": round(float(probs[j]), 6),
                }
            )

    import pandas as pd

    output = resolve_path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output, index=False, encoding="utf-8")
    print(f"studies: {len(groups)} | rows: {len(rows)} | written: {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
