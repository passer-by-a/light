"""Backbone definitions and the classification head."""

from __future__ import annotations

from typing import Any, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models as tvm

SUPPORTED_BACKBONES = {
    "efficientnet_b0": "EfficientNet_B0_Weights",
    "efficientnet_b2": "EfficientNet_B2_Weights",
    "efficientnet_b3": "EfficientNet_B3_Weights",
    "densenet121": "DenseNet121_Weights",
    "densenet169": "DenseNet169_Weights",
    "densenet201": "DenseNet201_Weights",
    "convnext_tiny": "ConvNeXt_Tiny_Weights",
    "convnext_small": "ConvNeXt_Small_Weights",
    "efficientnet_v2_s": "EfficientNet_V2_S_Weights",
    "efficientnet_v2_m": "EfficientNet_V2_M_Weights",
    "regnet_y_1_6gf": "RegNet_Y_1_6GF_Weights",
    "regnet_y_3_2gf": "RegNet_Y_3_2GF_Weights",
    "resnet18": "ResNet18_Weights",
    "resnet34": "ResNet34_Weights",
    "resnet50": "ResNet50_Weights",
    "swin_t": "Swin_T_Weights",
}


class XrayClassifier(nn.Module):
    """Backbone plus a linear multi-label head."""

    def __init__(
        self,
        backbone: str = "efficientnet_b0",
        num_classes: int = 10,
        pretrained: bool = False,
        dropout: float = 0.2,
        num_views: int = 0,
        view_dim: int = 16,
        img_size: int = 224,
    ) -> None:
        super().__init__()
        if not backbone.startswith("timm:") and backbone not in SUPPORTED_BACKBONES:
            raise ValueError(f"Unsupported backbone: {backbone}")

        self.backbone_name = backbone
        weights = None
        if pretrained and not backbone.startswith("timm:"):
            weights = getattr(tvm, SUPPORTED_BACKBONES[backbone]).DEFAULT

        if backbone.startswith("timm:"):
            import timm

            spec = backbone.split(":", 1)[1]
            # num_classes=0 returns pooled features, matching the torchvision branches.
            # ViT/DINOv2 need the training resolution at construction time so the
            # positional embedding grid matches the 448px inputs.
            kwargs = {"pretrained": bool(pretrained), "num_classes": 0}
            if spec.startswith("vit_"):
                kwargs["img_size"] = int(img_size)
            net = timm.create_model(spec, **kwargs)
            feature_dim = net.num_features
        elif backbone.startswith("efficientnet"):
            net = getattr(tvm, backbone)(weights=weights)
            feature_dim = net.classifier[1].in_features
            net.classifier = nn.Identity()
        elif backbone.startswith("convnext"):
            net = getattr(tvm, backbone)(weights=weights)
            # Keep the final LayerNorm2d, drop the 1000-way linear.
            feature_dim = net.classifier[-1].in_features
            net.classifier = nn.Sequential(net.classifier[0], nn.Flatten(1))
        elif backbone.startswith("resnet"):
            net = getattr(tvm, backbone)(weights=weights)
            feature_dim = net.fc.in_features
            net.fc = nn.Identity()
        elif backbone.startswith("regnet"):
            # RegNet already applies avgpool + flatten.
            net = getattr(tvm, backbone)(weights=weights)
            feature_dim = net.fc.in_features
            net.fc = nn.Identity()
        elif backbone.startswith("swin"):
            net = getattr(tvm, backbone)(weights=weights)
            feature_dim = net.head.in_features
            net.head = nn.Identity()
        else:  # densenet121
            net = getattr(tvm, backbone)(weights=weights)
            feature_dim = net.classifier.in_features
            net.classifier = nn.Identity()

        self.feature_dim = int(feature_dim)
        self.encoder = net
        self.num_classes = int(num_classes)
        self.pretrained = bool(pretrained)
        self.img_size = int(img_size)

        # Optional view conditioning: a learned view embedding concatenated to
        # the pooled features.
        self.num_views = int(num_views)
        self.view_dim = int(view_dim)
        self.use_view = self.num_views > 0
        head_in = self.feature_dim
        if self.use_view:
            self.view_embed = nn.Embedding(self.num_views, self.view_dim)
            head_in += self.view_dim
        self.head = nn.Sequential(
            nn.Dropout(p=float(dropout)),
            nn.Linear(head_in, self.num_classes),
        )

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        features = self.encoder(x)
        if features.ndim > 2:
            features = F.adaptive_avg_pool2d(features, 1).flatten(1)
        return features

    def forward(
        self, x: torch.Tensor, view_index: torch.Tensor | None = None
    ) -> torch.Tensor:
        features = self.forward_features(x)
        if self.use_view:
            if view_index is None:
                view_vec = features.new_zeros(features.shape[0], self.view_dim)
            else:
                idx = view_index.to(device=features.device, dtype=torch.long)
                idx = idx.clamp_(0, self.num_views - 1)
                view_vec = self.view_embed(idx).to(features.dtype)
            features = torch.cat([features, view_vec], dim=1)
        return self.head(features)


def build_model(cfg: Dict[str, Any]) -> XrayClassifier:
    train_cfg = cfg.get("train", {})
    num_views = 0
    if bool(train_cfg.get("view_conditioning", False)):
        vocab = cfg["data"].get("view_vocab", {})
        num_views = int(max(vocab.values(), default=0)) + 1
    return XrayClassifier(
        backbone=str(train_cfg.get("backbone", "efficientnet_b0")),
        num_classes=len(cfg["data"]["class_ids"]),
        pretrained=bool(train_cfg.get("pretrained", False)),
        dropout=float(train_cfg.get("dropout", 0.2)),
        num_views=num_views,
        view_dim=int(train_cfg.get("view_dim", 16)),
        img_size=int(cfg["preprocess"].get("image_size", 224)),
    )


def model_metadata(model: XrayClassifier) -> Dict[str, Any]:
    return {
        "backbone": model.backbone_name,
        "num_classes": model.num_classes,
        "feature_dim": model.feature_dim,
        "img_size": model.img_size,
        "pretrained": model.pretrained,
        "view_conditioning": model.use_view,
        "num_views": model.num_views,
        "view_dim": model.view_dim,
        "parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }


def parameter_breakdown(model: XrayClassifier) -> Dict[str, int]:
    breakdown = {
        "encoder": sum(p.numel() for p in model.encoder.parameters()),
        "head": sum(p.numel() for p in model.head.parameters()),
    }
    if model.use_view:
        breakdown["view_embed"] = sum(p.numel() for p in model.view_embed.parameters())
    return breakdown


def estimate_flops(model: XrayClassifier, image_size: int, device: torch.device):
    """Forward FLOPs for one image, or None when the operator set is unsupported."""
    try:
        from torch.utils.flop_counter import FlopCounterMode

        was_training = model.training
        model.eval()
        dummy = torch.randn(1, 3, int(image_size), int(image_size), device=device)
        counter = FlopCounterMode(display=False)
        with counter, torch.no_grad():
            model(dummy)
        flops = int(counter.get_total_flops())
        model.train(was_training)
        return flops
    except Exception:  # noqa: BLE001 - informational only
        return None


def model_summary_lines(
    model: XrayClassifier,
    cfg: Dict[str, Any],
    device: torch.device,
    data_stats: Dict[str, int] | None = None,
) -> list[str]:
    """Human-readable model / run description printed before training."""
    train_cfg = cfg.get("train", {})
    pre_cfg = cfg.get("preprocess", {})
    loader_cfg = cfg.get("dataloader", {})
    image_size = int(pre_cfg.get("image_size", 320))
    num_classes = model.num_classes

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    breakdown = parameter_breakdown(model)
    flops = estimate_flops(model, image_size, device)
    data_stats = data_stats or {}

    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        device_text = (
            f"{device} | {torch.cuda.get_device_name(device)} | "
            f"{props.total_memory / 1e9:.1f} GB"
        )
    else:
        device_text = str(device)

    dropout = getattr(model.head[0], "p", 0.0)
    loss_name = (cfg.get("loss") or {}).get("name", "bce")

    lines = [
        "=" * 78,
        f"MODEL | {model.backbone_name} | ImageNet pretrained: {model.pretrained}",
        "-" * 78,
        f"  input             : 3 x {image_size} x {image_size} (letterbox, no crop)",
        f"  output            : {num_classes} logits (sigmoid + BCE, not softmax)",
        f"  encoder           : {model.encoder.__class__.__name__}"
        f" | params {breakdown['encoder']:,}",
        f"  head              : Dropout({dropout:.2f}) -> "
        f"Linear({model.head[-1].in_features} -> {num_classes}) | params {breakdown['head']:,}",
        f"  total params      : {total:,} ({total / 1e6:.2f} M)",
        f"  trainable params  : {trainable:,}",
        f"  weights size      : {total * 4 / (1024 ** 2):.1f} MB (fp32) | "
        f"{total * 2 / (1024 ** 2):.1f} MB (fp16)",
        f"  forward cost      : "
        + ("n/a" if flops is None else f"{flops / 1e9:.3f} GFLOPs per image (2 FLOPs/MAC)"),
        (
            f"  view conditioning : embedding({model.num_views} x {model.view_dim})"
            f" | params {breakdown.get('view_embed', 0):,}"
            if model.use_view else "  view conditioning : off"
        ),
        f"  device            : {device_text}",
        f"  AMP               : {bool(train_cfg.get('amp', True)) and device.type == 'cuda'}",
        "-" * 78,
        f"  train data        : {data_stats.get('train_images', 0):,} images / "
        f"{data_stats.get('train_studies', 0):,} studies",
        f"  valid data        : {data_stats.get('val_studies', 0):,} studies / "
        f"{data_stats.get('val_images', 0):,} images",
        f"  batch size        : {loader_cfg.get('batch_size')} (train, images) | "
        f"{loader_cfg.get('study_batch_size')} (valid, studies)",
        f"  schedule          : {train_cfg.get('epochs')} epochs | lr {train_cfg.get('lr')} | "
        f"wd {train_cfg.get('weight_decay')} | cosine | clip {train_cfg.get('grad_clip_norm')} | "
        f"loss {loss_name}",
        f"  selection         : study-level Macro-AUC | fusion {train_cfg.get('eval_fusion')}",
        "=" * 78,
    ]
    return lines
