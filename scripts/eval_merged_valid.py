#!/usr/bin/env python3
"""Evaluate checkpoints on the merged valid split with the national metric.

Reports merged-valid score plus the old-859 / new-700 subsets separately.
Subset scores are NOT averaged: every score is recomputed from the merged
study-level probabilities restricted to that subset.

    python scripts/eval_merged_valid.py --which old
    python scripts/eval_merged_valid.py --which all
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "submission_package" / "code"
if not CODE.is_dir():
    CODE = ROOT / "code"
sys.path.insert(0, str(CODE))

from model import build_model  # noqa: E402
from utils import (  # noqa: E402
    ChestXrayDataset,
    XrayTransform,
    compute_metrics,
    load_config,
    read_image_fast,
)

OLD_MODELS = [
    ("prov_b0_384", "submission_package/model/b0_384_imagenet.pth"),
    ("prov_d121_320", "submission_package/model/d121_320_imagenet.pth"),
    ("prov_d169_320", "submission_package/model/densenet169_320_imagenet.pth"),
    ("prov_cnx_s7", "submission_package/model/cnxsmall22k_s7_320.pth"),
    ("prov_cnx_bce", "submission_package/model/cnxsmall_bce_320.pth"),
    ("prov_effv2m", "submission_package/model/effv2m21k_320.pth"),
]
NEW_NAMES = ["gs_b0", "gs_d121", "gs_d169", "gs_effv2m", "gs_cnx_s7", "gs_cnx_bce"]

COMPACT_KEYS = (
    "macro_auc", "macro_pr_auc", "combined_score", "weighted_f1",
    "n_defined_auc", "n_samples",
)


def compact(metrics):
    return {k: metrics.get(k) for k in COMPACT_KEYS}


def resolve_new(name: str):
    hits = sorted(glob.glob(str(ROOT / "experiments_gs" / f"*_{name}" / "checkpoints" / "best.pth")))
    return hits[-1] if hits else None


def load_member(path: str, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    cfg = checkpoint["config"]
    cfg["train"]["pretrained"] = False
    net = build_model(cfg)
    state = checkpoint["model"]
    state = {k: (v.float() if v.is_floating_point() else v) for k, v in state.items()}
    net.load_state_dict(state)
    net.eval().to(device)
    return net, cfg


@torch.inference_mode()
def infer_image_probs(net, cfg, decoded, views, device, batch_size=32):
    tf = XrayTransform(cfg, train=False, fast_decode=True)
    out = np.empty((len(decoded), net.num_classes), dtype=np.float32)
    for start in range(0, len(decoded), batch_size):
        stop = min(start + batch_size, len(decoded))
        x = torch.stack([tf.fast_from(im) for im in decoded[start:stop]]).to(device)
        v = torch.from_numpy(views[start:stop]).to(device)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits = net(x, v)
        out[start:stop] = torch.sigmoid(logits.float()).cpu().numpy()
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", choices=["old", "new", "all"], default="all")
    ap.add_argument("--out", default=str(ROOT / "outputs/audit/merged_valid_eval.json"))
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--ckpt", action="append", default=[],
                    help="name=path（可重复）, 指定后忽略 --which")
    ap.add_argument("--ensemble", action="append", default=[],
                    help="name=member1+member2（可重复）, 等权融合")
    ap.add_argument("--config", default=str(ROOT / "configs_gs" / "b0_320_imagenet.yaml"),
                    help="评估所用 config（决定 valid 划分；5 折 pilot 传 fold 配置）")
    args = ap.parse_args()

    device = torch.device("cuda")
    base_cfg = load_config(args.config)
    ds = ChestXrayDataset(base_cfg, "valid", train=False)
    class_ids = [int(c) for c in base_cfg["data"]["class_ids"]]
    print(f"valid: {len(ds)} images / {len(ds.study_uniques)} studies")

    with ThreadPoolExecutor(max_workers=16) as pool:
        decoded = list(pool.map(read_image_fast, ds.paths))
    views = ds.view_indices.astype(np.int64)

    order = [(sid, ds.study_to_indices[sid]) for sid in ds.study_uniques]
    y_true = np.stack([ds.labels[inds[0]] for _sid, inds in order])
    valid_mask = np.stack([ds.valid_masks[inds[0]] for _sid, inds in order])
    # 旧省赛图像位于 data/cxr_first 下，国赛新增图像位于 data/guosai 下。
    # 用解析后的真实路径判断来源，兼容 fold CSV（旧行也补了 image_path）。
    is_new = np.array(
        [
            "/data/cxr_first/" not in str(ds.paths[inds[0]])
            for _sid, inds in order
        ]
    )
    old_idx = np.where(~is_new)[0]
    new_idx = np.where(is_new)[0]
    print(f"subset studies: old={len(old_idx)} new={len(new_idx)}")

    def study_probs(image_probs):
        return np.stack([image_probs[inds].mean(axis=0) for _sid, inds in order])

    def metrics_at(probs, idx=None, threshold=0.5):
        yy = y_true if idx is None else y_true[idx]
        mm = valid_mask if idx is None else valid_mask[idx]
        pp = probs if idx is None else probs[idx]
        return compute_metrics(
            yy, pp, class_ids, threshold=threshold, valid_mask=mm, exclude_ids=(10,)
        )

    members = []
    if args.ckpt:
        for item in args.ckpt:
            name, _, raw = item.partition("=")
            path = Path(raw)
            if not path.is_absolute():
                path = ROOT / path
            members.append((name.strip(), str(path)))
    elif args.which in ("old", "all"):
        members += [(name, str(ROOT / rel)) for name, rel in OLD_MODELS]
    if not args.ckpt and args.which in ("new", "all"):
        for name in NEW_NAMES:
            path = resolve_new(name)
            if path:
                members.append((name, path))
            else:
                print(f"[skip] no checkpoint for {name}")

    results = {"n_studies": len(order), "n_images": len(ds),
               "old_studies": len(old_idx), "new_studies": len(new_idx),
               "models": {}, "ensembles": {}}
    probs_by_name = {}
    for name, path in members:
        print(f"[eval] {name} <- {path}")
        net, cfg = load_member(path, device)
        image_probs = infer_image_probs(net, cfg, decoded, views, device, args.batch_size)
        probs = study_probs(image_probs)
        merged = metrics_at(probs)
        old_m = metrics_at(probs, old_idx)
        new_m = metrics_at(probs, new_idx)
        results["models"][name] = {
            "path": path,
            "merged": compact(merged),
            "old859": compact(old_m),
            "new700": compact(new_m),
        }
        results["models"][name]["merged"]["auc"] = merged["auc"]
        results["models"][name]["merged"]["pr_auc"] = merged["pr_auc"]
        results["models"][name]["merged"]["support"] = merged["support"]
        print(f"  merged S={merged['combined_score']:.4f} "
              f"AUC={merged['macro_auc']:.4f} AP={merged['macro_pr_auc']:.4f} "
              f"wF1={merged['weighted_f1']:.4f}")
        print(f"  old859 S={old_m['combined_score']:.4f} | "
              f"new700 S={new_m['combined_score']:.4f}")
        probs_by_name[name] = probs
        del net
        torch.cuda.empty_cache()

    groups = {}
    for name, probs in probs_by_name.items():
        groups.setdefault(name.split("_")[0], []).append((name, probs))
    for group, items in groups.items():
        ensemble = np.mean(np.stack([p for _n, p in items], axis=0), axis=0)
        full = metrics_at(ensemble)
        sweep = []
        for t in np.round(np.arange(0.05, 0.951, 0.01), 2):
            sweep.append((float(t), metrics_at(ensemble, threshold=float(t))["weighted_f1"]))
        best_t, best_f1 = max(sweep, key=lambda x: x[1])
        results["ensembles"][group] = {
            "members": [n for n, _p in items],
            "merged": compact(full),
            "old859": compact(metrics_at(ensemble, old_idx)),
            "new700": compact(metrics_at(ensemble, new_idx)),
            "gate": {
                "at_0.5": metrics_at(ensemble, threshold=0.5)["weighted_f1"],
                "best_threshold": best_t,
                "best_weighted_f1": best_f1,
            },
        }
        results["ensembles"][group]["merged"]["auc"] = full["auc"]
        results["ensembles"][group]["merged"]["pr_auc"] = full["pr_auc"]
        results["ensembles"][group]["merged"]["support"] = full["support"]
        print(f"[{group} ensemble {len(items)}] merged S={full['combined_score']:.4f} "
              f"AUC={full['macro_auc']:.4f} AP={full['macro_pr_auc']:.4f} "
              f"wF1@0.5={results['ensembles'][group]['gate']['at_0.5']:.4f}; "
              f"best Gate={best_t:.2f} wF1={best_f1:.4f}")

    for spec in args.ensemble:
        name, _, raw = spec.partition("=")
        names = [n.strip() for n in raw.split("+") if n.strip()]
        missing = [n for n in names if n not in probs_by_name]
        if missing:
            print(f"[skip ensemble {name}] missing {missing}")
            continue
        ensemble = np.mean(np.stack([probs_by_name[n] for n in names], axis=0), axis=0)
        full = metrics_at(ensemble)
        results["ensembles"][name] = {
            "members": names,
            "merged": compact(full),
            "old859": compact(metrics_at(ensemble, old_idx)),
            "new700": compact(metrics_at(ensemble, new_idx)),
        }
        results["ensembles"][name]["merged"]["auc"] = full["auc"]
        results["ensembles"][name]["merged"]["pr_auc"] = full["pr_auc"]
        results["ensembles"][name]["merged"]["support"] = full["support"]
        print(f"[{name}] merged S={full['combined_score']:.4f} "
              f"AUC={full['macro_auc']:.4f} AP={full['macro_pr_auc']:.4f} | "
              f"old S={results['ensembles'][name]['old859']['combined_score']:.4f} | "
              f"new S={results['ensembles'][name]['new700']['combined_score']:.4f}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    np.savez_compressed(
        out.with_suffix(".npz"),
        study_ids=np.array([sid for sid, _inds in order]),
        **{name: probs for name, probs in probs_by_name.items()},
    )
    print(f"[saved] {out} (+ .npz)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
