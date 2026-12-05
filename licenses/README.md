# 预训练模型材料（规则第 1 条、第 10 条）

最终提交的推理链路共 3 个集成成员，只用到 3 种骨干的 ImageNet 预训练权重微调结果：
1 种来自 PyTorch 官方 `download.pytorch.org`（ImageNet-1k），2 种来自 timm / Hugging Face
（ImageNet-22k/21k → ImageNet-1k）。全部为自然图像数据集，未使用任何医学影像、医学文献
或医学数据库预训练/续训，也未对预训练权重做二次预训练或自监督续训。

| 成员 checkpoint | 骨干 |
|---|---|
| `d169_320_gs.pth` | DenseNet-169 |
| `cnx_s7_320_gs.pth` | ConvNeXt-Small |
| `effv2m_320_gs.pth` | EfficientNetV2-M |

## 一、torchvision 官方权重（ImageNet-1k）

| 骨干 | torchvision 枚举 | 权重文件 | SHA-256 |
|---|---|---|---|
| DenseNet-169 | `DenseNet169_Weights.IMAGENET1K_V1` | `densenet169-b2777c0a.pth` | `b2777c0a1f2af846bfb2cf1aa0a8985ad5fdb0baf04b1eb3671d3287558e748e` |

下载地址：https://download.pytorch.org/models/densenet169-b2777c0a.pth

## 二、timm / Hugging Face 权重（ImageNet-22k/21k → 1k）

| 骨干 | timm 模型名 | 模型卡地址 | 许可证 | SHA-256（safetensors） |
|---|---|---|---|---|
| ConvNeXt-Small | `convnext_small.fb_in22k_ft_in1k` | https://huggingface.co/timm/convnext_small.fb_in22k_ft_in1k | Apache-2.0 | `2457488bec2ffcb2061b9e3fdd63360114549615e3e35ef6dc5c5efe549cbbc9` |
| EfficientNetV2-M | `tf_efficientnetv2_m.in21k_ft_in1k` | https://huggingface.co/timm/tf_efficientnetv2_m.in21k_ft_in1k | Apache-2.0 | `89f0067e609fbbc103098d5b033fdd093a59076fb5ecb06bcbab63d1e9ccb64b` |

`evidence/pretrained/` 目录随包附带上述 3 个上游权重文件（另含 `SHA256SUMS.txt`），可直接
`sha256sum -c` 校验。按规则 ImageNet 类预训练权重不计入 500MB 模型体积。推理时不会
联网下载：`code/predict_and_cost.py` 在构建模型前把 `train.pretrained` 置为 `False`，
权重全部来自随包的 checkpoint。

## 上游训练数据

3 种骨干的预训练数据集均为 ImageNet 系列（自然图像）：ImageNet-1k 为 1,000 类、
约 128 万张训练图；ImageNet-22k/21k 为约 1,410 万张图、约 21,841 类。
全部不含医学影像、医学文献或医学数据库内容，不属于本规则所称“医学预训练”。

- DenseNet: Huang et al., "Densely Connected Convolutional Networks", CVPR 2017
- ConvNeXt: Liu et al., "A ConvNet for the 2020s", CVPR 2022
- EfficientNetV2: Tan & Le, "EfficientNetV2: Smaller Models and Faster Training", ICML 2021

## 许可证

- torchvision 权重由 PyTorch 官方分发，遵循 BSD-3-Clause，全文见
  `LICENSE_torchvision_BSD-3-Clause.txt`。
- 2 组 timm 权重为 Apache-2.0，全文见 `LICENSE_Apache-2.0.txt`。
- 均为公开可下载、允许再分发的许可证；无 NC（非商业）条款，无 gated 授权流程。

## 合规声明

- 未使用任何非赛方提供的医学数据做预训练、续训、自监督、伪标签或微调。
- 未对预训练权重做二次预训练；仅使用赛方 train 划分做有监督微调。
- 早期实验用过的其它骨干未进入最终提交，故不在本表申报。
- 哈希校验：`cd evidence/pretrained && sha256sum -c SHA256SUMS.txt`
