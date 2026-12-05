# 胸部 X 光片多标签疾病分类（国赛版）

按 `Study_id` 输出 10 类概率。主指标只统计第 1–9 类，且只统计同时有正负例的类：

```
S = mean_c ( ROC-AUC_c + AP_c ) / 2,  c in {1..9}
```

副指标为按各类真实正例数加权的 F1；第 10 类（无异常）仍须输出，但不参与两个排名指标。
全局 Gate 在所有模型与集成确定后，用隔离验证集选择一次并冻结，只影响同分时的加权 F1。

## 结构

```
code/
  model.py                 骨干与分类头（timm / torchvision）
  utils/
    __init__.py
    utils.py               配置、数据管线、增强、损失、指标、训练循环
  train/
    train.py               训练入口
  predict_and_cost.py      决赛预测 + 计时入口（Study 内多图合并前向）
  requirements.txt
configs/                   6 个训练成员配置（国赛合并数据索引）
configs/distill/           448→320 蒸馏 / v1 软标签蒸馏配置
scripts/
  eval_merged_valid.py     合并 valid 上的主指标/old/new/九类 AP 评估
  gen_teacher_soft.py      教师按 study 生成软标签
  export_v1_onnx.py        v1 三成员导出 ONNX（硬件无关）
  build_trt_engines.sh     在目标 GPU 上构建 TensorRT FP16 引擎
deploy/                    实验性部署变体（stream / 448 双成员），非最终包
licenses/                  上游预训练权重许可证
```

模型权重（`.pth`）、ONNX/engine、数据集、实验产物均不在本仓库。

## 数据

训练索引为 `outputs/audit/tables/image_index_guosai.csv`，由省赛 train 与国赛新增 train
合并生成；valid 为省赛 859 + 国赛新增 700，共 1,559 study。训练与验证按 `Subject_id`
隔离。配置中的 `data.index_csv` 指向该索引，新数据行通过索引里的 `image_path` 绝对路径
解析；启动日志会打印实际加载的图片数与唯一 Study 数。

## 环境

Python 3.12 + PyTorch 2.10.0 + CUDA 12.8：

```bash
pip install -r code/requirements.txt
```

## 训练

```bash
python code/train/train.py --config configs/densenet169_320_imagenet.yaml
```

共 6 个训练成员：EfficientNet-B0、DenseNet-121、DenseNet-169、ConvNeXt-Small ×2、
EfficientNetV2-M，均为 320px、ImageNet 预训练。训练时按主指标 `S` 选择原始/EMA 权重、
`best.pth` 与早停。

## 验证与蒸馏

```bash
python scripts/eval_merged_valid.py --ckpt name=path [--ckpt ...] \
  [--ensemble ens=name1+name2] [--config configs/...yaml]
```

`--config` 可换成 5 折 fold 配置，用同一批折外患者做 OOF 比较。蒸馏流程：

1. `scripts/gen_teacher_soft.py` 用冻结教师对官方 train 生成逐 study 软标签；
2. 训练配置里的 `distill.soft_label_path` + `alpha` 驱动学生训练，学生保留原标签 mask；
3. 教师只用于训练，不进最终推理，也不计入 500MB。

## 推理与耗时

```bash
python code/predict_and_cost.py \
  --data_root <测试图片根目录绝对路径> \
  --meta <test_merge.csv 绝对路径> \
  --out_dir <输出目录绝对路径>
```

输出：

- `submission.csv`：`Study_id, Predict_class, Probability, Gate`，每个 Study 10 行，Gate 仅首行有值；
- `cost.json`：`avg_cost`（毫秒 / Study）。

阶段一以 study 为单位、batch=1 串行：5 个 study 预热、100 个计时；一个 study 的多图合并成一次
前向，再按 study 聚合。阶段二按 study 分批，`num_workers` 个线程读图、`batch_size` 为每批 study 数。
模型加载阶段会一次性预热 1..8 张的 cuDNN 执行计划。

## 最终集成与当前状态

最终提交使用 3 个成员：DenseNet-169、ConvNeXt-Small、EfficientNetV2-M（320px），
Study 内先对图片概率取均值，再对成员等权平均；class 10 与其余 9 类互斥；Gate=0.25。
该版本官方评分为 **61.12**。

耗时说明：同一 v1 PyTorch 包在本机 4090D 上 `avg_cost` 约 96–101 ms/study；在本地 T4
上实测约 159.5 ms/study（推理 128 ms），主要受 batch=1 study 串行导致的低 GPU 占用/低
时钟影响。最终耗时检查以官方 T4 为准。仓库中的 `scripts/export_v1_onnx.py` 与
`scripts/build_trt_engines.sh` 用于在目标 T4 上构建 TensorRT FP16 引擎；`deploy/` 下是
stream/448 双成员等实验性变体，不是最终提交包。
