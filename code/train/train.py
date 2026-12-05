#!/usr/bin/env python3
"""Train a multi-label chest X-ray classifier.

Examples
--------
    python code/train/train.py --config ../configs/baseline.yaml --pretrained \
        --normalize-mode imagenet --backbone efficientnet_b0 --batch-size 24 \
        --dropout 0.4 --lr 1e-4 --weight-decay 1e-3 --epochs 15 --patience 5 --seed 42

    # resume
    python code/train/train.py --config ../configs/baseline.yaml --resume ../experiments/<exp>/checkpoints/last.pth

Without ``--config`` the config is read from ``<package>/../configs/baseline.yaml``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import yaml  # noqa: E402

from utils import (  # noqa: E402
    CONFIG_DIR,
    ChestXrayDataset,
    Trainer,
    ensure_dir,
    get_logger,
    load_config,
    resolve_path,
    set_seed,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train chest X-ray multi-label model")
    parser.add_argument("--config", type=str, default="",
                        help=f"YAML config (default: {CONFIG_DIR / 'baseline.yaml'})")
    parser.add_argument("--data-root", type=str, default="", help="Override data.root")
    parser.add_argument("--exp-name", type=str, default="")
    parser.add_argument("--exp-root", type=str, default="")
    parser.add_argument("--backbone", type=str, default="")
    parser.add_argument("--image-size", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=0)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--loss", type=str, default="")
    parser.add_argument("--pretrained", action="store_true", help="Initialise with ImageNet weights")
    parser.add_argument("--normalize-mode", type=str, default="",
                        choices=["dataset", "imagenet"],
                        help="Use ImageNet statistics when fine-tuning pretrained weights")
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--patience", type=int, default=0)
    parser.add_argument("--view-conditioning", action="store_true",
                        help="Concatenate a learned view embedding to features")
    parser.add_argument("--view-dim", type=int, default=0)
    parser.add_argument("--sampler", type=str, default="",
                        choices=["", "view_balanced", "study_balanced"],
                        help="Training sampler; view_balanced equalises view x finding "
                             "strata, study_balanced equalises per-study exposure")
    parser.add_argument("--mixup", type=float, default=None, help="Image-level MixUp alpha")
    parser.add_argument("--cutmix", type=float, default=None, help="Image-level CutMix alpha")
    parser.add_argument("--eval-fusion", type=str, default="")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--limit-train", type=int, default=0, help="Debug: limit training images")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--init-from", type=str, default="",
                        help="Initialise model weights only (optimizer/scheduler/EMA/history reset)")
    return parser.parse_args()


def apply_overrides(cfg: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    if args.data_root:
        cfg["data"]["root"] = args.data_root
    if args.backbone:
        cfg["train"]["backbone"] = args.backbone
    if args.image_size:
        cfg["preprocess"]["image_size"] = int(args.image_size)
    if args.batch_size:
        cfg["dataloader"]["batch_size"] = int(args.batch_size)
        cfg["dataloader"]["study_batch_size"] = max(2, int(args.batch_size) // 4)
    if args.epochs:
        cfg["train"]["epochs"] = int(args.epochs)
    if args.lr is not None:
        cfg["train"]["lr"] = float(args.lr)
    if args.weight_decay is not None:
        cfg["train"]["weight_decay"] = float(args.weight_decay)
    if args.loss:
        cfg["loss"]["name"] = args.loss
    if args.pretrained:
        cfg["train"]["pretrained"] = True
    if args.normalize_mode:
        cfg["preprocess"]["normalize_mode"] = args.normalize_mode
    if args.dropout is not None:
        cfg["train"]["dropout"] = float(args.dropout)
    if args.patience:
        cfg["train"]["patience"] = int(args.patience)
    if args.view_conditioning:
        cfg["train"]["view_conditioning"] = True
    if args.view_dim:
        cfg["train"]["view_dim"] = int(args.view_dim)
    if args.sampler:
        cfg["dataloader"]["sampler"] = args.sampler
    if args.mixup is not None:
        cfg.setdefault("augment", {})["mixup_alpha"] = float(args.mixup)
    if args.cutmix is not None:
        cfg.setdefault("augment", {})["cutmix_alpha"] = float(args.cutmix)
    if args.eval_fusion:
        cfg["train"]["eval_fusion"] = args.eval_fusion
    if args.seed:
        cfg["project"]["seed"] = int(args.seed)
    if args.num_workers:
        cfg["dataloader"]["num_workers"] = int(args.num_workers)
    if args.no_amp:
        cfg["train"]["amp"] = False
    return cfg


def main() -> int:
    args = parse_args()
    cfg = apply_overrides(load_config(args.config or None), args)
    seed = int(cfg["project"]["seed"])
    set_seed(seed)

    exp_root = resolve_path(args.exp_root or cfg["train"].get("output_dir", "experiments"))
    ensure_dir(exp_root)
    name = args.exp_name or (
        f"{cfg['train']['backbone']}_{cfg['preprocess']['image_size']}px_{cfg['loss']['name']}"
    )
    exp_dir = exp_root / f"{time.strftime('%Y%m%d-%H%M%S')}_{name}"
    ensure_dir(exp_dir)

    with open(exp_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)

    logger = get_logger("train", exp_dir / "train.log")
    logger.info(f"config: {resolve_path(args.config) if args.config else 'built-in defaults'}")
    logger.info(f"seed  : {seed}")

    train_dataset = None
    if args.limit_train:
        train_dataset = ChestXrayDataset(cfg, "train", train=True, limit=int(args.limit_train))

    trainer = Trainer(cfg, exp_dir, logger=logger, train_dataset=train_dataset)
    if args.resume:
        trainer.load_checkpoint(args.resume)
    if args.init_from:
        trainer.load_weights_only(args.init_from)

    summary = trainer.fit()

    print("\n" + "=" * 72)
    print("TRAINING SUMMARY")
    print("=" * 72)
    print(f"experiment : {summary['experiment_dir']}")
    print(f"best epoch : {summary['best_epoch']}")
    print(f"score      : {summary['best_macro_auc']}")
    best = summary.get("best_metrics") or {}
    print(f"AUC        : {best.get('macro_auc')}")
    print(f"PR-AUC     : {best.get('macro_pr_auc')}")
    print(f"weightedF1 : {best.get('weighted_f1')}")
    print(f"classes    : {json.dumps(best.get('auc', {}), ensure_ascii=False)}")
    print("-" * 72)
    return 0


if __name__ == "__main__":
    sys.exit(main())
