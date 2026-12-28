# 实验五　图文情感分析

给定配对图文，预测正面、负面或中性。研究图片何时纠正文本错误、门控能否辨别可靠模态，以及识别中性类的代价。

最终模型 **E10_1** 使用冻结的 RoBERTa-base 和 CLIP ViT-B/32，在双向交叉注意力上增加主损失逆频率加权。17、73、101 三个检查点按 positive、negative、neutral 顺序输出 Softmax 概率，以 float64 等权平均再取 argmax。独立留出 801 条的 Accuracy 为 **74.16%**，Macro-F1 为 **66.31%**。作业根目录的 [test_without_label.txt](../test_without_label.txt) 是按原顺序生成的 511 条官方预测，官方真值未知。报告为同级 report.pdf。

## A　快速离线复核

最低支持 Python 3.10，实测 3.10.20。只需 NumPy 和 scikit-learn 及其安装依赖。不需要 PyTorch、Transformers、GPU、原始数据、模型或 Git。首次安装缺少的包时需要网络或本地 wheel，执行测试本身全程离线。解压后打开含 code 与预测文件的目录，在 Python 3.10 已激活的 PowerShell 中运行以下命令。已有满足版本的环境可直接运行最后一行。请保留断言。

```powershell
$env:PYTHONUTF8 = "1"
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\code\requirements-offline.txt
.\.venv\Scripts\python.exe .\code\scripts\offline.py
```

也可以用现有 Python 在任意工作目录调用脚本的完整路径。若预测文件单独存放，用 `--prediction` 指定文件。脚本从自身位置解析工程，在临时目录恢复相对布局。依次检查 3 项融合、4 项干预、6 项改进、6 项最终评价测试，以及统计表、集成收益、亮度实验与成本阈值。成功末行应为：

```text
PASS: 19 offline tests, tables, prediction locks and paired statistics
```

保留原模型测试。纯统计版本 [test_saved.py](scripts/test_saved.py) 使用同样的逐条判定，把张量真值改为 NumPy 数组。训练期梯度、掩码、冻结和真实编码器测试随 C 路线运行。勿在空目录直接执行依赖前序结果的分析模块。



## B　直接加载最终头

以下 B、C 路线均在解压后的作业根目录打开新的 PowerShell，选用已配置 CUDA 的 Python 3.10。训练环境为 Windows 11、RTX 5060 Laptop 8 GB、CUDA 12.8、PyTorch 2.12.0.dev20260408+cu128、torchvision 0.27.0.dev20260407+cu128、Transformers 5.5.4。先安装匹配的 torch 和 torchvision，然后安装[完整依赖](requirements.txt)。将教师原包按原字节命名为 `project5.zip` 放进 code，与当前 README 同级。包内为 project5/train.txt、project5/test_without_label.txt、project5/data/{guid}.jpg 及同名文本。

```powershell
Set-Location .\code
$env:PYTHONUTF8 = "1"
python -m pip install -r requirements.txt
python scripts/frozen.py --check
python scripts/run.py audit
python scripts/download.py E1 E3
python scripts/frozen.py
Get-FileHash .\frozen_test\test_without_label.txt -Algorithm SHA256
```

提交 ZIP 内 heads 目录含三个融合头及四份训练统计向量，合计约 2.35 MiB。仅代码的 Git 副本从本次课程 ZIP 复制 heads 到 code 下，勿使用其他训练的同名文件。检查模式仅加载三个头，不需要编码器。正式推理从 cache/models 下读取锁定版本，已有完整文件可省略下载，否则需联网。输出在新的 frozen_test 目录，若目录已存在则停止，末尾比对原预测哈希。

| 键 | 模型及固定 revision |
|---|---|
| E1 | [FacebookAI/roberta-base](https://huggingface.co/FacebookAI/roberta-base) · e2da8e2f811d1448a5b465c236feacd80ffbac7b |
| E3 | [openai/clip-vit-base-patch32](https://huggingface.co/openai/clip-vit-base-patch32) · 3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268 |

## C　独立复现实验

使用独立副本，以 B 的公共环境、教师数据包及原版编码器为前置条件。在作业根目录开始。以下命令使用 [run.py](scripts/run.py) 将各阶段按依赖顺序展开。每步成功后再继续。预览行只显示命令。此路线会训练，勿指向已有研究工作区。

```powershell
Set-Location .\code
$env:PYTHONUTF8 = "1"
python -m pip install -r requirements.txt
python scripts/run.py --plan audit baseline fusion intervene improve restore evidence predict
python scripts/run.py audit
python scripts/download.py E1 E3
python scripts/run.py baseline
python scripts/run.py fusion
python scripts/run.py intervene
python scripts/run.py improve
python scripts/run.py restore
python scripts/run.py evidence
python scripts/run.py predict
```

| 步骤 | 输入、操作及输出 |
|---|---|
| audit | 原包与[外层清单](data/processed) → 数据审计、复跑和独立检查。生成 data/raw、data/processed/utf8、outputs。图像字节或规范化文本相同则整组划分。保留冲突标签。 |
| baseline | 转码文本、图像、两个编码器 → 全局缓存和 phase2_results。E0 多数类，E1 与 E3 独立训练。E2 访问受限未参与。 |
| fusion | 全局缓存与单模态预测 → 局部序列、E4–E9、匹配对照和 phase3_results。 |
| intervene | 前序配置和预测 → 复训并验证 E8/E9，保存 cache/phase4_1。置换、遮挡重编码、固定门与均匀注意力结果进入 phase4_1_results。 |
| improve | 冻结表示与末块前缀 → E10 类别加权、E11 模态屏蔽、E12 局部微调。生成 phase4_2_results 与 cache/phase4_2。E13 未达到组合条件。 |
| restore | 恢复本次 E8 和 E10_1 各三个头，以内部验证集核对预测并消融，输出 phase5_results/internal。 |
| evidence | 用随附 results 的盲预测、分离真值及分组复算原独立评价，核查官方文件。这是档案复算，和新训练结果分别保存。 |
| predict | 用本次训练的 E10_1 对官方清单推理，写入 reproduced_test/test_without_label.txt，打印摘要。跨硬件重新训练未必逐位一致。 |

若要另行复现补充增强实验，在 improve 后从 code 运行 `python scripts/run.py extra`，会写入独立的 brightness_results。历史 predict5.py 与 evaluate5.py 保留一次性 Git 封存顺序，避免重开留出评价。使用 B 的 frozen.py 或 C 的 predict 生成独立输出。

## 结果索引

仅使用 2,720 条训练、479 条验证。以 42 初筛，按 Macro-F1 和准确率降序、未加权主损失升序选择，连续 7 轮无改善则停止，最多 40 轮。原 E10_1 保留第 3、9、3 轮。表中使用概率集成，推理消融屏蔽缺失侧并绕过局部交互。

| 集合和输入 | Accuracy | Macro-F1 | 中性 F1 |
|---|---:|---:|---:|
| 验证集图文 | 75.78% | 67.24% | 48.48% |
| 验证集仅文本 | 62.00% | 53.56% | 27.64% |
| 验证集仅图片 | 66.39% | 58.94% | 41.18% |
| 留出 E8 图文 | 73.28% | 62.99% | 42.55% |
| 留出 E10_1 图文 | 74.16% | 66.31% | 50.29% |

留出集按 770 组配对抽样 5,000 次，Macro-F1 差为 +3.32 个百分点，95% 区间 [−0.04,+6.65]。中性漏判减少 13 条，误报增加 17 条。按中性对其余两类的成本比较，漏判单价高于误报单价的 17/13 倍时加权集成成本更低。补充亮度实验使用内部验证集，三种子平均 Macro-F1 差为 +0.24 [−0.86,+1.38] 个百分点，未参与选模。

- [src](src) 包括审计、全局与局部特征、双向注意力、干预和末块接口。[scripts](scripts) 包括训练、分析、绘图和测试。[configs](configs) 固定划分、超参数和版本。[docs](docs) 保存协议与数值表。
- [results](results) 按实验保存逐条预测、训练历史与成本。[超参数](figures/p2/sensitivity.png) · [融合对照](figures/p3/comparison.png) · [遮挡](figures/p41/occlusion.png) · [类别权重](figures/p42/weighting.png) · [消融](figures/p5/ablation.png) · [亮度配对统计](results/brightness_results/paired.json) · [中性成本](results/analysis/neutral_cost.json) · [冻结记录](docs/phase5_freeze.md)
- 本次使用没有 torch 和 transformers 的独立 Python 3.10 环境复核 A。另从三个头和四份统计量恢复模型，重新编码内部验证 479 条，各种子与集成的最大概率误差均为零。原包审计、补充实验已实跑。未重新联网安装、下载编码器、重跑完整训练或再次生成官方预测。B、C 的官方输出命令提供复现方法，未作为本次实测结果。

## 参考资料

Liu 等的 [RoBERTa](https://arxiv.org/abs/1907.11692)、Radford 等的 [CLIP](https://proceedings.mlr.press/v139/radford21a.html)、Vaswani 等的 [Attention Is All You Need](https://arxiv.org/abs/1706.03762)。使用 [Transformers](https://github.com/huggingface/transformers)、[PyTorch](https://github.com/pytorch/pytorch)、[scikit-learn](https://github.com/scikit-learn/scikit-learn)，参考 [OpenAI CLIP](https://github.com/openai/CLIP)。
