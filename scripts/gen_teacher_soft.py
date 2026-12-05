#!/usr/bin/env python3
"""Generate per-study soft targets from a frozen teacher checkpoint."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "submission_package" / "code"
if not CODE.is_dir():
    CODE = ROOT / "code"
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

from model import build_model  # noqa: E402
from utils import (  # noqa: E402
    ChestXrayDataset,
    build_dataloader,
    ensure_dir,
    load_config,
    resolve_path,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--data-config", default="",
                        help="可选：覆盖教师的数据划分（例如对全部 fold_train 生成软标签）")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0, help="debug: limit images")
    args = parser.parse_args()

    ckpt = torch.load(resolve_path(args.ckpt), map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    if args.data_config:
        data_cfg = load_config(args.data_config)
        cfg["data"] = data_cfg["data"]
        cfg["preprocess"] = data_cfg["preprocess"]
        if "dataloader" in data_cfg:
            cfg["dataloader"] = data_cfg["dataloader"]
    cfg["train"]["pretrained"] = False
    device = torch.device("cuda")
    model = build_model(cfg).to(device)
    state = {
        k: (v.float() if torch.is_tensor(v) and v.is_floating_point() else v)
        for k, v in ckpt["model"].items()
    }
    model.load_state_dict(state, strict=True)
    model.eval()

    dataset = ChestXrayDataset(cfg, "train", train=False, limit=args.limit or None)
    loader = build_dataloader(
        cfg,
        "train",
        train=False,
        dataset=dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    n_studies = len(dataset.study_uniques)
    sums = np.zeros((n_studies, len(cfg["data"]["class_ids"])), dtype=np.float64)
    counts = np.zeros(n_studies, dtype=np.int64)
    study_index = np.asarray(dataset.study_index, dtype=np.int64)
    print(
        f"teacher: {args.ckpt} | {len(dataset)} images | {n_studies} studies | "
        f"size={cfg['preprocess']['image_size']}",
        flush=True,
    )

    start = time.perf_counter()
    seen = 0
    with torch.inference_mode():
        for step, batch in enumerate(loader, start=1):
            images = batch["image"].to(device, non_blocking=True)
            views = batch["view_index"].to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                probs = torch.sigmoid(model(images, views).float())
            probs = probs.cpu().numpy().astype(np.float64)
            idx = batch["study_index"].numpy().astype(np.int64)
            for i in range(len(idx)):
                sums[idx[i]] += probs[i]
                counts[idx[i]] += 1
            seen += len(idx)
            if step % 20 == 0 or step == len(loader):
                elapsed = time.perf_counter() - start
                print(
                    f"  [{step}/{len(loader)}] {seen}/{len(dataset)} images | "
                    f"{seen / max(elapsed, 1e-6):.0f} img/s | {elapsed:.0f}s",
                    flush=True,
                )

    missing = int((counts == 0).sum())
    if missing:
        raise RuntimeError(f"{missing} studies have no teacher prediction")
    probs = (sums / counts[:, None]).astype(np.float32)
    out = resolve_path(args.out)
    ensure_dir(out.parent)
    np.savez_compressed(
        out,
        study_ids=np.asarray(dataset.study_uniques, dtype=object),
        probs=probs,
        counts=counts,
    )
    print(
        f"saved {out} | studies={len(probs)} | images={int(counts.sum())} | "
        f"elapsed={time.perf_counter() - start:.0f}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
