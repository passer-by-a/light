# 胸部 X 光片多标签疾病分类

按 `Study_id` 输出 10 类概率，主指标 Study 级 Macro-AUC，辅指标 Macro-F1。

## 结构

```
code/            推理与训练代码
  model.py       骨干与分类头
  utils.py       配置、数据管线、增强、损失、指标、训练循环
  train.py       训练入口
  predict.py     推理入口（cost.py 复用其模型加载与前向）
  requirements.txt
cost.py          耗时与一致性自检脚本
configs/         6 个集成成员各自的实际训练配置
licenses/        上游预训练权重的许可证
```

模型权重（`.pth`）与数据集不在此仓库。

## 环境

Python 3.12 + PyTorch 2.10.0 + CUDA 12.8：

```bash
pip install -r code/requirements.txt
```

## 训练

```bash
python code/train.py --config configs/d121_320_imagenet.yaml
```

配置里的 `data.root` 指向图像目录，`data.split_pools.train_full` 可把 train 与 valid 合并做固定轮次训练。

## 推理

```bash
python code/predict.py --images <测试图像目录> --output submission.csv
```

测试目录结构为 `<subject>/<study>/<图片>`；每个 study 输出 10 行。

## 耗时与一致性自检

```bash
python cost.py submission.csv pictures_100 pictures_5
```

按 batch=1 串行、100 张计时、3 轮取均值；与 `submission.csv` 按 4 位小数比对，不产生额外文件。

## 集成

6 个成员：EfficientNet-B0、DenseNet-121、DenseNet-169、ConvNeXt-Small ×2、EfficientNetV2-M。
Study 内先对图片概率取均值，再对成员等权平均；class 10（无异常）与其余 9 类互斥。
