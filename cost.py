#!/usr/bin/env python3
"""Inference latency and submission consistency check.

Usage
-----
    python cost.py submission.csv pictures_100 pictures_5

argv[1] reference submission csv
argv[2] directory with 100 test images (timed), layout <subject>/<study>/<image>
argv[3] directory with 5 warm-up images (not timed)

A study is timed as a whole and its wall-clock time is divided by its image
count, so each sample is one image.  The per-image times are averaged over
`--rounds` and then over the 100 samples.  No result file is written.
"""

from __future__ import annotations

import argparse
import csv
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent
CODE_DIR = ROOT / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

import predict as P  # noqa: E402
from utils import resolve_path  # noqa: E402

ROUND_DP = 4
FIELDS = ["Subject_id", "Study_id", "Predict_class", "Probability"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inference latency and consistency")
    parser.add_argument("submission", type=str, nargs="?", default="submission.csv",
                        help="reference submission csv (default: submission.csv)")
    parser.add_argument("pictures_100", type=str, help="directory with 100 test images")
    parser.add_argument("pictures_5", type=str, help="directory with warm-up images")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--tolerance", type=float, default=1e-3,
                        help="max |cost - submission| counted as consistent")
    parser.add_argument("--config", type=str, default="",
                        help="optional YAML override; by default the config stored in the checkpoints is used")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    models, cfg, class_ids, checkpoint_paths, preprocess_cfgs = P.load_ensemble(
        device, args.config or None
    )
    scorer = P.ImageScorer(
        models, cfg, device, len(class_ids), amp=True, chunk_size=1,
        model_paths=checkpoint_paths, preprocess_cfgs=preprocess_cfgs,
    )

    warm_groups = P.group_by_study(P.list_images(args.pictures_5))
    test_paths = P.list_images(args.pictures_100)
    groups = P.group_by_study(test_paths)
    if len(groups) == 1 and next(iter(groups)) == Path(args.pictures_100).name:
        print("[WARN] pictures_100 是平铺目录，无法从路径得到 study id，"
              "一致性比对无意义；请使用 <subject>/<study>/<图片> 结构。")

    for paths in warm_groups.values():  # warm-up, not timed
        scorer.score_study(paths)
    if device.type == "cuda":
        torch.cuda.synchronize()

    samples = len(test_paths)
    times: Dict[str, List[float]] = {study: [] for study in groups}
    last: Dict[str, np.ndarray] = {}

    handle = tempfile.NamedTemporaryFile(
        "w", suffix=".csv", newline="", encoding="utf-8", delete=False
    )
    try:
        for _round in range(max(1, args.rounds)):
            handle.seek(0)
            handle.truncate()
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            for study, paths in groups.items():
                start = time.perf_counter()
                per_image = scorer.score_study(paths)
                probs = P.enforce_no_finding_exclusivity(per_image.mean(axis=0), class_ids)
                subject = P.study_key(paths[0])[1]
                for j, class_id in enumerate(class_ids):
                    writer.writerow({
                        "Subject_id": subject,
                        "Study_id": study,
                        "Predict_class": class_id,
                        "Probability": round(float(probs[j]), 6),
                    })
                handle.flush()
                times[study].append(time.perf_counter() - start)
                last[study] = per_image
    finally:
        handle.close()
        Path(handle.name).unlink(missing_ok=True)

    # One sample is one image: each study's time is shared out over its images.
    round_means = []
    for r in range(max(1, args.rounds)):
        total = sum(times[study][r] for study in groups)
        round_means.append(total / max(1, samples))
    mean_ms = float(np.mean(round_means)) * 1000.0

    rows = []
    for study in groups:
        probs = P.enforce_no_finding_exclusivity(last[study].mean(axis=0), class_ids)
        for j, class_id in enumerate(class_ids):
            rows.append({
                "Study_id": study,
                "Predict_class": class_id,
                "Probability": round(float(probs[j]), ROUND_DP),
            })

    predictions = pd.DataFrame(rows)
    submission = pd.read_csv(resolve_path(args.submission))
    submission["Probability"] = submission["Probability"].astype(float).round(ROUND_DP)
    merged = predictions.merge(submission, on=["Study_id", "Predict_class"],
                               suffixes=("_cost", "_sub"), how="left")
    missing = merged["Probability_sub"].isna()
    delta = (merged["Probability_cost"] - merged["Probability_sub"]).abs().fillna(np.inf)
    binary = (merged["Probability_cost"] >= 0.5) != (merged["Probability_sub"] >= 0.5)
    bad_rows = missing | (delta > args.tolerance) | binary
    bad_studies = set(merged.loc[bad_rows, "Study_id"])
    bad_samples = sum(len(groups[study]) for study in bad_studies)

    print(f"[CONCLUSION] 结论：{samples} 个样本、batch=1 串行、连续{args.rounds}轮；"
          f"单样本端到端墙钟时间先按每个样本{args.rounds}轮取均值，再对{samples}个取平均，"
          f"最终平均耗时{mean_ms:.1f}ms；预测结果与 {Path(args.submission).name} 比对 "
          f"{samples} 个样本，不一致{bad_samples}个样本；推理精度fp16。")
    return 0 if bad_samples == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
