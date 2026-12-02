# 胸部 X 光片多标签疾病分类（国赛版）

按 `Study_id` 输出 10 类概率。主指标只统计第 1–9 类，且只统计同时有正负例的类：

```
S = mean_c ( ROC-AUC_c + AP_c ) / 2
```

副指标为按各类真实正例数加权的 F1；第 10 类（无异常）仍须输出，但不参与两个排名指标。
全局 Gate 在所有模型与集成确定后，用隔离验证集选择一次并冻结，只影响同分时的加权 F1。

## 结构

```
code/                 训练与推理代码
  model.py            骨干与分类头
  utils.py            配置、数据管线、增强、损失、指标、训练循环
  train.py            训练入口
  predict_and_cost.py 决赛预测 + 计时入口（Study 内多图合并前向）
  requirements.txt
configs/              6 个训练成员的实际配置（国赛合并数据索引）
licenses/             上游预训练权重的许可证
```

模型权重（`.pth`）与数据集不在此仓库。

## 数据与配置

训练索引为 `outputs/audit/tables/image_index_guosai.csv`，由省赛数据与国赛新增数据合并生成。
配置里的 `data.index_csv` 指向该索引，`data.root` 指向旧数据目录，新数据行通过索引中的
`image_path` 绝对路径解析；启动日志会打印实际加载的图片数与唯一 Study 数。
训练与验证按 `Subject_id` 隔离。

## 环境

Python 3.12 + PyTorch 2.10.0 + CUDA 12.8：

```bash
pip install -r code/requirements.txt
```

## 训练

```bash
python code/train.py --config configs/densenet169_320_imagenet.yaml
```

共 6 个训练成员：EfficientNet-B0、DenseNet-121、DenseNet-169、ConvNeXt-Small ×2、
EfficientNetV2-M，均为 320px、ImageNet 预训练。训练时按主指标 `S` 选择原始/EMA 权重、
`best.pth` 与早停。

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
模型加载阶段会一次性预热 1..8 张的 cuDNN 执行计划，避免首次出现新形状时数秒的计划构建混入计时。

## 最终集成

最终提交使用 3 个成员：DenseNet-169、ConvNeXt-Small、EfficientNetV2-M（320px）。
Study 内先对图片概率取均值，再对成员等权平均；class 10 与其余 9 类互斥。
