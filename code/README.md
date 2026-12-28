# 实验五 · 多模态情感分析

按 GUID 配对文本和图片，预测 positive、negative 或 neutral。研究图片能否纠正文本错误、门控能否识别可靠模态，以及提高 Neutral 召回需要付出多少误报代价。

冻结的 RoBERTa-base 提供有效词元及均值向量，CLIP ViT-B/32 提供 49 个图块及投影后的全局向量。E8 将局部特征投影至 64 维，双向计算缩放点积注意力，排除特殊词元与填充。两侧上下文分别加到全局投影，拼接后经 128 维隐藏层分类。E10_1 沿用 E8，只对主交叉熵按内部训练类别频率的倒数加权，辅助损失未加权。

## 环境

历史训练环境为 Windows、RTX 5060 Laptop 8 GB、CUDA 12.8、Python 3.10.20、PyTorch 2.12.0.dev20260408+cu128、torchvision 0.27.0.dev20260407+cu128。原数据审计使用 Python 3.12.14 和 Pillow 13.0.0，3.10 与 Pillow 12.1.1 也通过复核。

所有命令从本目录执行。使用独立 Python 3.10 环境，先准备相互兼容的 PyTorch 和 torchvision，训练需要 CUDA。依赖下限不保证其他构建逐位相同。不要使用 Python 的 -O 选项。

```powershell
$env:PYTHONUTF8 = "1"
python -m pip install -r requirements.txt
```

## 目录与入口

| 路径 | 内容 |
|---|---|
| [requirements.txt](requirements.txt) | 直接依赖。emoji 用于分词器兼容测试 |
| [src](src) | audit 与 review 实现审计、查重和交叉验证，features 与 local_features 提取全局和局部表示，fusion 定义网络，phase41 提供干预，prefix42 缓存冻结前缀 |
| [scripts](scripts) | 下列预处理、训练、统计、绘图、测试及推理入口。review42 是分析共享模块 |
| [configs](configs) | 划分、搜索空间、随机种子、模型版本及[冻结配置](configs/phase5.json) |
| [data/processed](data/processed) | 5 份 GUID 清单与分组表。外层清单为固定输入，请保留 |
| [results](results) | 各实验的 CSV 与 JSON。outputs 仅有验证图像哈希，analysis 为集成收益抽样记录。复训与原训练的六对预测分别保留，供恢复一致性测试独立比对 |
| [figures](figures) | 单模态、融合、机制验证、模型改进、独立评价及案例响应图 |
| [docs](docs) | [冻结协议](docs/phase5_freeze.md)、[预测摘要](docs/phase5_prediction_lock.json)、[完整指标与成本](docs/phase5_results.md) |
| [官方预测](../test_without_label.txt) | 作业总目录下的原始提交结果。离线复核需要保留这一相对位置 |

## 路线一 · 核查已有结果

```powershell
python scripts/offline.py
```

无需原包、模型权重、GPU 或 Git 历史。依赖含用于导入模型定义的 torch。脚本在临时目录恢复实验文件布局，执行融合预测、早停、干预、类别加权、数据隔离、概率集成、官方顺序和分组抽样等测试，并核对数值表和事后分析。不会训练或对留出集重新推理。

## 路线二 · 从原始数据完整复现

在独立副本执行。将教师原包原样命名为 `project5.zip` 放在 README 同级。包内应有 `project5/train.txt`、`project5/test_without_label.txt` 和 `project5/data/{guid}.jpg`、`project5/data/{guid}.txt`。保留原模板中的 null。脚本在本目录生成 data/raw、data/processed/utf8、outputs、cache 及各阶段结果目录，与 results 内已保存数据分离。各组命令须依次完成，失败时先检查输入和版本。

### 1. 审计与划分

按图像或规范化文本哈希连边，整组划分。模型读取转码后文本，查重规范化不进入模型。清单外 358 对不参与建模。

```powershell
python scripts/phase1.py
python scripts/check_repeat.py
python scripts/verify.py
```

### 2. 单模态、融合与门控对照

首次获取 E1、E3 需要联网，版本由 [模型配置](configs/phase2.json) 指定。已有完整对应版本时可省略下载。E0 为多数类，E2 因访问受限未纳入实验。E4–E9 依次为拼接、概率平均、高置信度选择、动态门控、双向注意力和注意力加门控。

```powershell
python scripts/download.py E1 E3
python scripts/phase2.py E0 E1 E3
python scripts/analyze_phase2.py
python scripts/plot_phase2.py
python scripts/test_phase2.py
python -m src.local_features
python scripts/phase3.py
python scripts/control_phase3.py
python scripts/analyze_phase3.py
python scripts/plot_phase3.py
python scripts/test_phase3.py
```

### 3. 恢复基线与机制验证

原融合训练只保留内存最佳状态，restore41 按相同配置重训 E8、E9 并校验原预测，再执行单侧屏蔽、置换、像素遮挡和均匀注意力对照。遮挡在 CLIP 裁剪坐标完成，重新编码图像。

```powershell
python scripts/restore41.py
python scripts/audit41.py
python scripts/intervene41.py
python scripts/restore41.py --uniform
python scripts/summary41.py
python scripts/extra41.py
python scripts/plot41.py
python scripts/examples41.py
python scripts/test41.py
```

### 4. 最终模型训练与比较

train42 中 E10 是加权训练，E11 为随机屏蔽，E12 分别解冻文本或视觉末块。E13 未达到组合条件。按种子 42 初筛，按验证 Macro-F1、Accuracy 降序及未加权主损失升序选模，最多 40 轮，耐心值 7。复验固定 17、73、101。最终模型取 E10_1 的三个最佳状态，原记录对应第 3、9、3 轮。

```powershell
python scripts/audit42.py
python -m src.prefix42
python scripts/train42.py E12-T E12-V E10 E11
python scripts/analyze42.py
python scripts/replay42.py
python scripts/robust42.py
python scripts/risk42.py
python scripts/plot42.py
python scripts/tables42.py
python scripts/test42.py
```

### 5. 恢复与独立复现预测

保留前述过程生成的缓存、训练记录和权重。E8 权重位于 cache/phase4_1，E10_1 位于 cache/phase4_2。先用 engine5 恢复六个状态并在内部验证集逐条校验，随后仅用 E10_1 预测官方清单。全局特征标准化只使用内部训练集。按 positive、negative、neutral 顺序以 float64 等权平均三个 Softmax 向量，再取 argmax。

```powershell
python scripts/engine5.py
python scripts/infer_test.py
```

新运行写入 `reproduced_test/test_without_label.txt`，目录已存在时停止。独立训练的权重、特征签名和输出不保证与原设备完全相同。原始检查点未随作业分发。历史 [盲推理](scripts/predict5.py) 和 [一次性评价](scripts/evaluate5.py) 保留原锁与 Git 顺序约束，独立复现不运行这两个历史入口。核查留出成绩请使用路线一。本次仅验证离线与数据流程，未重新训练、做模型推理或重开评价。

## 结果与解释

4,000 条标注数据划为 2,720 条训练、479 条内部验证和 801 条独立留出。只用内部验证调参。表中为三个检查点的概率集成，单侧输入在推理中屏蔽另一侧并绕过局部交互。

| 集合 | 模型与输入 | Accuracy | Macro-F1 | Neutral F1 |
|---|---|---:|---:|---:|
| 内部验证 | E10_1 图文 | 75.78% | 67.24% | 48.48% |
| 内部验证 | E10_1 仅文本 | 62.00% | 53.56% | 27.64% |
| 内部验证 | E10_1 仅图像 | 66.39% | 58.94% | 41.18% |
| 独立留出 | E8 图文 | 73.28% | 62.99% | 42.55% |
| 独立留出 | E10_1 图文 | 74.16% | 66.31% | 50.29% |

留出集按 770 个连通组做 5,000 次配对 Bootstrap。集成 Macro-F1 相差 +3.32 个百分点，95% 区间 [−0.04, +6.65] 包含零。Neutral 多判对 13 条，误报由 27 增至 44。事后计算的两模型集成收益差为 +3.16 个百分点，不能代替预设主比较。官方 511 条没有可用真值。

[超参数](figures/p2/sensitivity.png) · [融合比较](figures/p3/comparison.png) · [遮挡](figures/p41/occlusion.png) · [类别权重](figures/p42/weighting.png) · [最终消融](figures/p5/ablation.png)

## 论文与代码来源

- Liu 等，[RoBERTa](https://arxiv.org/abs/1907.11692)，2019。使用 [FacebookAI/roberta-base](https://huggingface.co/FacebookAI/roberta-base)。
- Radford 等，[CLIP](https://proceedings.mlr.press/v139/radford21a.html)，2021。使用 [openai/clip-vit-base-patch32](https://huggingface.co/openai/clip-vit-base-patch32)，参考 [OpenAI CLIP](https://github.com/openai/CLIP)。
- Vaswani 等，[Attention Is All You Need](https://arxiv.org/abs/1706.03762)，2017。双向交互基于缩放点积注意力。
- 实现依赖 [Transformers](https://github.com/huggingface/transformers)、[PyTorch](https://github.com/pytorch/pytorch) 和 [scikit-learn](https://github.com/scikit-learn/scikit-learn)。
