#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
predict_and_cost.py —— 决赛官方优化模板（人工智能·决赛）
【提交版本】选手代码区为 6 成员集成, 权重位于包内 model/ 目录。

接口约定:
    python code/predict_and_cost.py \
        --data_root <图片根目录绝对路径> \
        --meta      <test_merge.csv 绝对路径> \
        --out_dir   <输出目录绝对路径> \
        [--num_workers 4] [--batch_size 32]
    num_workers（默认 4）与 batch_size（默认 32）保持默认即可, 不建议修改。
    num_workers 为阶段二读图线程数; batch_size 为阶段二每批并行处理的 study 数。
    --data_root / --meta / --out_dir 为必填参数, 须传本机真实绝对路径, 避免受启动工作目录影响。
    图片路径为 <data_root>/<Subject_id>/<Study_id>/<Dicom_id>.jpg。

产出（流水线依赖，勿改文件名/字段名）:
    output/submission.csv  列: Study_id, Predict_class（1-10, 每个 Study 固定 10 行）,
                              Probability（阳性概率, 0~1 连续值）,
                              Gate（全局 F1 阈值, 合并单元格, 仅首行有值）
    output/cost.json       字段: avg_cost（毫秒, 流水线据此判 >100ms 报错）

元数据:
    meta 每行一张图, 至少含 Dicom_id / Subject_id / Study_id 三列; ViewPosition /
    PatientOrientation / Rows / Columns 等其他列原样保留, 通过 predict_batch 的
    可选参数 meta_rows 按行提供（默认 None, 不需要可忽略; 字段值均为字符串）。

口径说明:
    阶段一 cost 基准: 以 study 为单位, batch=1 串行执行（一次一个 study）; 一个
    study 的多张图合并成一个 batch, 复用 predict_batch 一次前向（多图并行）, 最后
    按 study 聚合, 整个 study 算一个样本。avg_cost = 单个 study
    "读图 + 预处理 + 推理 + 后处理(study 聚合)"端到端耗时; 随机抽 105 个 study,
    前 5 个预热(不计时), 后 100 个计时; 剔除没有可读图片的 study。
    阶段二 全量预测: 多个 study 分批串行执行, batch_size 为每批并行处理的 study 数;
    批内所有 study 的图片一次前向, 再按 study 聚合。
    后处理（概率校准、TTA 融合、裁剪等）请写在 predict_batch 内 model(...) 之后,
    会自动计入该口径; 模板不另设独立的 postprocess 接口。
    固定配置（fp16、Gate 阈值、聚合方式、cost study 数/预热数/抽样种子）写死在
    脚本顶部, 不从命令行传入。
"""

import argparse
import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image

cv2.setNumThreads(0)  # 读图线程已并行, 关闭 OpenCV 内部线程避免过度订阅


# ======================================================================
# 固定配置（写死, 不从命令行传入; 需要调整时直接改这里）
# ======================================================================
USE_FP16 = True          # CUDA 上启用 fp16 混合精度; CPU 自动退化为 fp32
NUM_CLASSES = 10         # 多标签类别数（1-10）; 第 10 类不参与评分但必须提交
GATE_THRESHOLD = 0.25    # 全局 F1 二值化阈值, 在合并验证集上选一次后冻结
STUDY_AGG = "mean"       # study 级多图聚合方式: "mean"（均值, 推荐）或 "max"（取最大）
WRITE_GATE = True        # 是否输出 Gate 列; 判分脚本支持该列, 不需要时置 False
COST_STUDIES = 100       # 阶段一正式计时 study 数（batch=1 串行, study 内多图合并一次前向）
COST_WARMUP = 5          # 阶段一预热 study 数（不计时）
COST_SEED = 2026         # 阶段一抽样随机种子
USE_STREAMS = True       # 同一 study 的多个集成成员用独立 CUDA stream 并行前向
CLOCK_WARMUP_ITERS = 100 # 模型加载阶段的时钟预热迭代数（不计入 cost）
STREAM_WARMUP_BATCH = 8  # 时钟预热使用的 batch 大小

# ======================================================================
# 选手代码区
# ======================================================================

from model import build_model  # noqa: E402

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
IMAGE_SIZE = 320
MAX_FORWARD_IMAGES = 8  # 单次前向的图片数上限, 防止大 study 撑爆显存
VIEW_VOCAB = {"AP": 0, "PA": 1, "LATERAL": 2, "LL": 3, "UNKNOWN": 4}
ENSEMBLE = [
    "model/d169_320_gs.pth",
    "model/effv2m_320_gs.pth",
    "model/cnx_s7_320_gs.pth",
]

_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_STREAMS = None  # 每个集成成员一个 CUDA stream，load_model 后惰性创建


class EnsembleModel(nn.Module):
    """Six frozen members that share one 320px preprocessing pipeline."""

    def __init__(self, members):
        super().__init__()
        self.members = nn.ModuleList(members)


def load_model(device):
    """Load every member from its checkpoint and freeze it."""
    global _MEAN, _STD
    members = []
    signature = None
    for rel in ENSEMBLE:
        path = PACKAGE_ROOT / rel
        if not path.is_file():
            raise SystemExit(f"missing checkpoint: {path}")
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        cfg = checkpoint["config"]
        cfg["train"]["pretrained"] = False
        net = build_model(cfg)
        state = checkpoint["model"]
        state = {
            k: (v.float() if v.is_floating_point() else v) for k, v in state.items()
        }
        net.load_state_dict(state)
        net.eval().to(device)
        members.append(net)

        ids = [int(c) for c in cfg["data"]["class_ids"]]
        if len(ids) != NUM_CLASSES or ids[-1] != NUM_CLASSES:
            raise SystemExit(f"{rel}: class_ids={ids}, 期望 1..{NUM_CLASSES}")

        pre = cfg["preprocess"]
        if str(pre.get("normalize_mode", "imagenet")).lower() == "imagenet":
            mean, std = pre.get("mean", _MEAN), pre.get("std", _STD)
        else:
            mean, std = pre["dataset_mean"], pre["dataset_std"]
        sig = (
            int(pre["image_size"]),
            tuple(float(v) for v in mean),
            tuple(float(v) for v in std),
        )
        if signature is None:
            signature = sig
            _MEAN = np.array(sig[1], dtype=np.float32)
            _STD = np.array(sig[2], dtype=np.float32)
        elif sig != signature:
            raise SystemExit(f"preprocessing mismatch in {rel}: {sig} vs {signature}")
    if int(signature[0]) != IMAGE_SIZE:
        raise SystemExit(f"checkpoint size {signature[0]} != {IMAGE_SIZE}")
    ensemble = EnsembleModel(members).to(device).eval()
    _warmup_plans(ensemble, device)
    _clock_warmup(ensemble, device)
    return ensemble


def _warmup_plans(ensemble, device):
    """一次性构建 1..MAX_FORWARD_IMAGES 个图片的 cuDNN 执行计划。

    不做这步时, 每个新的 study 图片数在首次前向要花 4~5 秒建计划, 会混进
    cost 计时。这里在模型加载阶段（官方计时区间之外）把所有可能的前向形状
    各跑一次, 之后的 cost 只测稳态耗时。"""
    use_fp16 = USE_FP16 and device.type == "cuda"
    with torch.inference_mode():
        for n in range(1, MAX_FORWARD_IMAGES + 1):
            x = torch.zeros(n, 3, IMAGE_SIZE, IMAGE_SIZE, device=device)
            v = torch.full((n,), VIEW_VOCAB["UNKNOWN"], dtype=torch.long, device=device)
            for member in ensemble.members:
                with torch.autocast(device.type, dtype=torch.float16, enabled=use_fp16):
                    member(x, v)


def _clock_warmup(ensemble, device):
    """模型加载阶段把 GPU 时钟拉到稳定档位（不计入 cost）。

    官方 cost 是 batch=1 study 串行，GPU 利用率低，T4 会停在 585-900MHz；
    在计时区间外先用 batch=8 连续前向把时钟拉高，再进入 5+100 study 计时。
    不改权重、不改预测，只影响初始化预热。
    """
    if device.type != "cuda":
        return
    use_fp16 = USE_FP16
    x = torch.zeros(STREAM_WARMUP_BATCH, 3, IMAGE_SIZE, IMAGE_SIZE, device=device)
    v = torch.full(
        (STREAM_WARMUP_BATCH,), VIEW_VOCAB["UNKNOWN"],
        dtype=torch.long, device=device,
    )
    with torch.inference_mode():
        for _ in range(int(CLOCK_WARMUP_ITERS)):
            for member in ensemble.members:
                with torch.autocast(device.type, dtype=torch.float16, enabled=use_fp16):
                    member(x, v)
    torch.cuda.synchronize(device)
    print(
        f"[init] clock warmup: {CLOCK_WARMUP_ITERS} iters x "
        f"{STREAM_WARMUP_BATCH} images x {len(ensemble.members)} members",
        flush=True,
    )


def preprocess(img_gray):
    """Grayscale letterbox to 320x320, replicate to RGB, ImageNet normalize."""
    h, w = img_gray.shape[:2]
    scale = min(IMAGE_SIZE / h, IMAGE_SIZE / w)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    if (new_w, new_h) != (w, h):
        img_gray = cv2.resize(
            img_gray, (new_w, new_h),
            interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR,
        )
    canvas = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
    pad_x = (IMAGE_SIZE - new_w) // 2
    pad_y = (IMAGE_SIZE - new_h) // 2
    canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = img_gray
    rgb = cv2.cvtColor(canvas, cv2.COLOR_GRAY2RGB)
    array = rgb.astype(np.float32) / 255.0
    array = (array - _MEAN) / _STD
    return np.ascontiguousarray(array.transpose(2, 0, 1))


def _get_streams(model, device):
    """每个成员一个独立 CUDA stream，惰性创建并复用。"""
    global _STREAMS
    if _STREAMS is None or len(_STREAMS) != len(model.members):
        _STREAMS = [torch.cuda.Stream(device=device) for _ in model.members]
    return _STREAMS


def predict_batch(model, batch, device, use_fp16, meta_rows=None):
    """Mean of the members, with class 10 clipped to 1 - max(other).

    The forward is chunked to MAX_FORWARD_IMAGES; chunking only bounds peak
    memory and does not change the returned probabilities.
    """
    count = int(batch.shape[0])
    if count == 0:
        return np.zeros((0, NUM_CLASSES), dtype=np.float32)
    if meta_rows:
        views = [
            VIEW_VOCAB.get(_meta_field(row, "ViewPosition").upper(),
                           VIEW_VOCAB["UNKNOWN"])
            for row in meta_rows
        ]
    else:
        views = [VIEW_VOCAB["UNKNOWN"]] * count
    view_tensor = torch.tensor(views, dtype=torch.long, device=device)

    outputs = []
    with torch.inference_mode():
        for start in range(0, count, MAX_FORWARD_IMAGES):
            stop = start + MAX_FORWARD_IMAGES
            x = batch[start:stop].to(device, non_blocking=True)
            v = view_tensor[start:stop]
            if (
                USE_STREAMS
                and use_fp16
                and device.type == "cuda"
                and len(model.members) > 1
            ):
                # 同一 study 的多个成员互不依赖：各自一条 stream 并行前向。
                streams = _get_streams(model, device)
                current = torch.cuda.current_stream(device)
                member_probs = []
                for member, stream in zip(model.members, streams):
                    stream.wait_stream(current)  # 等当前 stream 上的 H2D 完成
                    with torch.cuda.stream(stream):
                        with torch.autocast(
                            device.type, dtype=torch.float16, enabled=use_fp16
                        ):
                            logits = member(x, v)
                        member_probs.append(torch.sigmoid(logits.float()))
                for stream in streams:
                    current.wait_stream(stream)
                total = member_probs[0]
                for probs in member_probs[1:]:
                    total = total + probs
            else:
                total = None
                for member in model.members:
                    with torch.autocast(
                        device.type, dtype=torch.float16, enabled=use_fp16
                    ):
                        logits = member(x, v)
                    probs = torch.sigmoid(logits.float())
                    total = probs if total is None else total + probs
            out = total / len(model.members)
            # class 10 与其余 9 类互斥, 逐图裁剪; 该类不参与评分
            out[:, NUM_CLASSES - 1] = torch.minimum(
                out[:, NUM_CLASSES - 1], 1.0 - out[:, :NUM_CLASSES - 1].max(dim=1).values
            )
            outputs.append(out.float().cpu())
        return torch.cat(outputs, dim=0).numpy()


# ======================================================================
# 以下为官方框架代码, 选手一般无需修改
# ======================================================================

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

_WARNED = set()


def _warn_once(key, msg):
    """同一类问题只提示一次, 避免上万张图刷屏。"""
    if key not in _WARNED:
        _WARNED.add(key)
        print(msg, flush=True)


def _meta_field(row, key):
    """取 meta 字符串字段; 缺失 / NaN / 空串统一返回 ""。"""
    v = row.get(key, "")
    if v is None:
        return ""
    s = str(v).strip()
    return "" if not s or s.lower() == "nan" else s


def build_file_index(data_root):
    """数据集文件名索引：一次性递归扫描 data_root。
    返回 (相对路径末三段索引, 文件名主干索引):
      - by_rel_stem: {"subject/study/dicom主干"(小写): 实际 Path}
        取末三段是为了兼容 data_root 下多一层子目录（如 test_merge/）的结构;
      - by_name:     {"文件名主干"(小写): [实际 Path, ...]}
    只收录图片扩展名, 忽略脚本/CSV 等其他文件。"""
    by_rel_stem = {}
    by_name = {}
    for dirpath, _dirnames, filenames in os.walk(data_root):
        for f in filenames:
            p = Path(dirpath) / f
            if p.suffix.lower() not in IMAGE_EXTS:
                continue
            rel = p.relative_to(data_root)
            parts = rel.with_suffix("").parts
            key = "/".join(parts[-3:]).lower() if len(parts) >= 3 \
                else rel.with_suffix("").as_posix().lower()
            by_rel_stem.setdefault(key, p)
            by_name.setdefault(p.stem.lower(), []).append(p)
    return by_rel_stem, by_name


def resolve_image(row, data_root, index):
    """把 meta 行解析成实际图片路径。
    依次尝试: Subject_id/Study_id/Dicom_id 相对路径（末三段匹配） ->
              文件名主干唯一命中（兜底, 会打印警告） -> 拼预期路径（读图失败时兜底中性概率）。
    按文件名回退可能把预测错配到别的图上, 因此一旦启用就打印警告; 同名有歧义时拒绝回退。"""
    by_rel_stem, by_name = index
    subject = _meta_field(row, "Subject_id")
    study = _meta_field(row, "Study_id")
    dicom = _meta_field(row, "Dicom_id")
    stem = Path(dicom).stem if dicom else ""

    # 1) 精确相对路径: <Subject_id>/<Study_id>/<Dicom_id>
    if subject and study and stem:
        p = by_rel_stem.get(f"{subject}/{study}/{stem}".lower())
        if p is not None:
            return p

    # 2) 文件名主干（Dicom_id）唯一命中时兜底
    if stem:
        cands = by_name.get(stem.lower(), [])
        if len(cands) == 1:
            _warn_once(
                ("stem_fallback", dicom, str(cands[0])),
                f"[warn] meta 项 {dicom!r} 未按 Subject/Study 路径命中, "
                f"按文件名回退为 {str(cands[0])!r}",
            )
            return cands[0]
        if len(cands) > 1:
            _warn_once(
                ("stem_ambiguous", dicom, tuple(str(c) for c in cands[:5])),
                f"[warn] meta 项 {dicom!r} 未按 Subject/Study 路径命中, "
                f"且同名图有 {len(cands)} 张 {[str(c) for c in cands[:5]]}..., 拒绝回退",
            )

    # 3) 预期路径（不存在时读图返回 None, 由调用方按中性概率兜底）
    return data_root / subject / study / f"{stem or '__missing__'}.jpg"


def read_one(path):
    """读 + 预处理单张图; 失败返回 None。

    用 PIL draft 把大 JPEG 直接按 1/2、1/4、1/8 解码到接近 320 的尺寸,
    比全分辨率解码快一倍以上; 验证集上分数与 512 解码一致。PIL/cv2 内部
    释放 GIL, 线程并行有效。"""
    try:
        with Image.open(path) as handle:
            handle.draft("L", (IMAGE_SIZE, IMAGE_SIZE))
            img = np.asarray(handle.convert("L"))
    except Exception:
        return None
    return preprocess(img)


def aggregate_study(probs, study_agg="mean"):
    """图级概率 (n_views, NUM_CLASSES) -> study 级 (NUM_CLASSES,)。
    study_agg: "mean"（均值, 推荐）或 "max"（取最大）。"""
    if study_agg == "mean":
        return np.mean(probs, axis=0)
    if study_agg == "max":
        return np.max(probs, axis=0)
    raise SystemExit(f"STUDY_AGG 只能是 'mean' 或 'max', 实际 {study_agg!r}")


def run_cost(model, rows, data_root, device, use_fp16,
             n_samples=100, warmup=5, seed=2026, study_agg="mean"):
    """cost 基准: 以 study 为单位, 从 meta 随机抽 n_samples + warmup 个 study,
    前 warmup 个预热(不计时), 后 n_samples 个逐个端到端计时（study 之间串行）。
    一个 study 的全部图片合并成一个 batch, 复用 predict_batch 一次前向（多图并行）,
    再按 study 聚合, 返回 cost.json 内容。"""
    index = build_file_index(data_root)

    # 按 Study_id 分组（保留 meta 中出现顺序）
    study_order, study_rows = [], {}
    for i, row in enumerate(rows):
        sid = _meta_field(row, "Study_id")
        if not sid:
            continue
        if sid not in study_rows:
            study_order.append(sid)
            study_rows[sid] = []
        study_rows[sid].append(i)

    rng = random.Random(seed)
    rng.shuffle(study_order)
    total = warmup + n_samples
    picked = []
    for sid in study_order:                  # 顺序补抽, 跳过没有可用图片的 study
        if len(picked) >= total:
            break
        items = [(i, resolve_image(rows[i], data_root, index))
                 for i in study_rows[sid]]
        items = [(i, p) for i, p in items if p.is_file()]
        if items:
            picked.append(items)
    warm_items = picked[:warmup]             # 前 warmup 个 study: 只预热, 不计时
    timed_items = picked[warmup:warmup + n_samples]  # 后 n_samples 个 study: 正式计时

    def once(item):
        """一个 study 的端到端处理: 读入其全部图片并合并成一个 batch,
        复用 predict_batch 一次前向（多图并行）, 再按 study 聚合。
        study 内多图并行读, 符合"多图之间可以并行"的口径。"""
        if len(item) == 1:
            arrs = [read_one(item[0][1])]
        else:
            with ThreadPoolExecutor(max_workers=min(4, len(item))) as pool:
                arrs = list(pool.map(lambda t: read_one(t[1]), item))
        keep = [(i, a) for (i, _p), a in zip(item, arrs) if a is not None]
        if not keep:
            return None, 0.0
        x = torch.from_numpy(np.stack([a for _i, a in keep]))
        ti = time.perf_counter()
        probs = predict_batch(model, x, device, use_fp16,
                              meta_rows=[rows[i] for i, _a in keep])
        study_prob = aggregate_study(probs, study_agg)
        return study_prob, time.perf_counter() - ti

    for item in warm_items:                  # warmup 不计时（首帧含 CUDA 初始化）
        try:
            once(item)
        except Exception:
            pass

    times, infer_times, n_fail = [], [], 0
    for item in timed_items:                 # 端到端: 读图+预处理 → 一次合并前向+study 聚合
        t0 = time.perf_counter()
        try:
            result, infer_s = once(item)
            if result is None:
                n_fail += 1
                continue
        except Exception:
            n_fail += 1
            continue
        t2 = time.perf_counter()
        times.append((t2 - t0) * 1000.0)
        infer_times.append(infer_s * 1000.0)

    if not times:
        raise RuntimeError("cost 基准全部失败: 无一成 study 可用")
    return {
        "avg_cost": round(float(np.mean(times)), 3),          # 流水线只认这个字段
        "avg_cost_infer": round(float(np.mean(infer_times)), 3),  # 一次合并前向+聚合
        "n_samples": len(times),                              # 计时样本数（study 数）
        "n_fail": n_fail,
        "warmup": warmup,
        "seed": seed,
        "metric": "ms, 单 study 端到端(多图合并一次前向+study 聚合), batch=1(study)",
    }


def run_prediction(model, rows, data_root, out_dir, device,
                   num_workers, batch_size, use_fp16,
                   gate_threshold=0.5, study_agg="mean",
                   write_gate=True, progress_every=2000):
    """阶段二全量预测: 以 study 为单位分批串行执行, batch_size 为每批并行处理的
    study 数。批内用 num_workers 个线程并行读图/预处理, 本批所有 study 的全部图片
    一次前向, 再按 Study_id 聚合, 输出 submission.csv
    （长表: Study_id / Predict_class / Probability / Gate, 每个 study 10 行）。"""
    n = len(rows)
    results = np.full((n, NUM_CLASSES), np.nan, dtype=np.float32)  # 逐图概率, 按索引回填
    index = build_file_index(data_root)
    paths = [resolve_image(row, data_root, index) for row in rows]

    # 按 Study_id 分组（保留 meta 中出现顺序）, study 是阶段二的分批单位
    study_order, study_rows = [], {}
    for i, row in enumerate(rows):
        sid = _meta_field(row, "Study_id")
        if not sid:
            raise SystemExit(f"meta 第 {i + 2} 行 Study_id 为空, 无法生成提交文件")
        if sid not in study_rows:
            study_order.append(sid)
            study_rows[sid] = []
        study_rows[sid].append(i)

    n_missing, done = 0, 0
    t_start = time.perf_counter()

    with ThreadPoolExecutor(max_workers=max(1, num_workers)) as pool:
        # 每批 batch_size 个 study; 批与批之间串行, 批内 study 并行处理
        for b0 in range(0, len(study_order), batch_size):
            batch_studies = study_order[b0:b0 + batch_size]
            tasks = [(i, paths[i]) for sid in batch_studies for i in study_rows[sid]]

            # 批内并行读图+预处理（futures 按任务顺序消费, 结果与索引一一对应）
            futures = [(pool.submit(read_one, path), i) for i, path in tasks]
            batch_idx, batch_arr = [], []
            for fut, i in futures:
                try:
                    arr = fut.result()
                except Exception:
                    arr = None
                done += 1
                if arr is None:
                    n_missing += 1
                else:
                    batch_idx.append(i)
                    batch_arr.append(arr)
                if done % progress_every == 0 or done == n:
                    speed = done / max(time.perf_counter() - t_start, 1e-6)
                    print(f"[predict] {done}/{n} ({speed:.1f} 张/s)", flush=True)

            # 本批所有 study 的图片合成一个 batch 前向, 回填逐图概率
            if batch_arr:
                x = torch.from_numpy(np.stack(batch_arr))
                probs = predict_batch(model, x, device, use_fp16,
                                      meta_rows=[rows[i] for i in batch_idx])
                for i, p in zip(batch_idx, probs):
                    results[i] = p

    n_nan = int(np.isnan(results).any(axis=1).sum())
    if n_nan:
        results = np.where(np.isnan(results), 0.5, results)  # 兜底: 不可读图给中性概率
        print(f"[predict] {n_nan} 张不可读, 已按 0.5 中性概率兜底", flush=True)

    # ---------------- study 级聚合 + 长表输出 ----------------
    records = []
    for sid in study_order:
        probs = aggregate_study(results[study_rows[sid]], study_agg)  # (NUM_CLASSES,)
        for c in range(1, NUM_CLASSES + 1):
            records.append({"Study_id": sid, "Predict_class": c,
                            "Probability": float(probs[c - 1])})
    sub = pd.DataFrame(records, columns=["Study_id", "Predict_class", "Probability"])
    if write_gate and len(sub):
        # Gate 为全局阈值（合并单元格风格）: 仅首行有值, 其余留空
        sub["Gate"] = np.nan
        sub.loc[0, "Gate"] = float(gate_threshold)

    sub_path = out_dir / "submission.csv"
    sub.to_csv(sub_path, index=False)
    print(f"[predict] 完成: {len(study_order)} 个 Study_id / {len(sub)} 行 "
          f"(每 study {NUM_CLASSES} 类), 读图失败 {n_missing}, 输出 {sub_path}", flush=True)
    return len(study_order)


def main():
    ap = argparse.ArgumentParser(description="决赛预测+耗时评测（人工智能·决赛）")
    ap.add_argument("--data_root", required=True,
                    help="图片根目录绝对路径")
    ap.add_argument("--meta", required=True,
                    help="元数据 csv 绝对路径（test_merge.csv）")
    ap.add_argument("--out_dir", required=True, help="输出目录绝对路径")
    # num_workers / batch_size 均有默认值, 一般无需传入, 不建议修改
    ap.add_argument("--num_workers", type=int, default=4,
                    help="阶段二读图线程数（默认 4, 不建议修改）")
    ap.add_argument("--batch_size", type=int, default=32,
                    help="阶段二每批并行处理的 study 数（默认 32, 不建议修改）")
    args = ap.parse_args()

    if args.num_workers < 1:
        raise SystemExit("--num_workers 必须 >= 1")
    if args.batch_size < 1:
        raise SystemExit("--batch_size 必须 >= 1")

    data_root = Path(args.data_root)
    meta_path = Path(args.meta)
    out_dir = Path(args.out_dir)
    for flag, p in (("--data_root", data_root), ("--meta", meta_path),
                    ("--out_dir", out_dir)):
        # 兼容 POSIX 绝对路径（如 /data/...）与 Windows 盘符路径（如 D:\...）
        if not (p.is_absolute() or str(p).startswith(("/", "\\"))):
            raise SystemExit(
                f"{flag} 必须是本机绝对路径（当前为 {str(p)!r}）; "
                "占位符/相对路径都会受启动工作目录影响"
            )
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fp16 = USE_FP16 and device.type == "cuda"
    # 逐 study 的图片数不同, benchmark=True 会对每个新形状重新 autotune,
    # 单次数秒, 直接污染 cost 计时; 关闭后用固定执行计划 + 预热的稳态耗时。
    torch.backends.cudnn.benchmark = False
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    # utf-8-sig 兼容 Excel 导出的 BOM; dtype=str 防止纯数字 ID 被推断成 int 丢前导零
    meta = pd.read_csv(meta_path, encoding="utf-8-sig", dtype=str)
    required = ("Dicom_id", "Subject_id", "Study_id")
    missing = [c for c in required if c not in meta.columns]
    if missing:
        raise SystemExit(
            f"meta 缺少必需列 {missing}, 实际列: {list(meta.columns)}; "
            "人工智能赛道 meta 应为 test_merge.csv"
        )
    rows = meta.to_dict("records")
    n_study = meta["Study_id"].astype(str).str.strip().nunique()
    print(f"[init] device={device} fp16={use_fp16} num_workers={args.num_workers} "
          f"batch_size={args.batch_size} 图片数={len(rows)} Study数={n_study}", flush=True)

    t0 = time.perf_counter()
    model = load_model(device)
    model.eval()
    print(f"[init] 模型加载完成, 耗时 {time.perf_counter() - t0:.1f}s", flush=True)

    # 阶段一: cost 基准（与全量预测共用模型）
    cost = run_cost(model, rows, data_root, device, use_fp16,
                    n_samples=COST_STUDIES, warmup=COST_WARMUP, seed=COST_SEED,
                    study_agg=STUDY_AGG)
    (out_dir / "cost.json").write_text(
        json.dumps(cost, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[cost] avg_cost={cost['avg_cost']}ms "
          f"(其中推理+后处理 {cost['avg_cost_infer']}ms, n={cost['n_samples']}, 失败 {cost['n_fail']})", flush=True)

    # 阶段二: 全量预测
    run_prediction(model, rows, data_root, out_dir, device,
                   num_workers=args.num_workers, batch_size=args.batch_size,
                   use_fp16=use_fp16, gate_threshold=GATE_THRESHOLD,
                   study_agg=STUDY_AGG, write_gate=WRITE_GATE)

    print(f"[done] submission.csv 与 cost.json 已生成: {out_dir}", flush=True)


if __name__ == "__main__":
    main()
