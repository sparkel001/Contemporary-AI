# Multi30k 德英机器翻译

数据来源为 Hugging Face 的 bentrevett/multi30k，固定修订 4589883f3d09d4ef6361784e03f0ead219836469。每条原始记录包含 de、en，train/validation/test 分别为 29,000、1,014、1,000。首次运行需要下载原始数据及评价模型，数据和权重由程序在本地生成。

## 环境

Python 3.10.20；实验使用 RTX 5060 Laptop GPU、CUDA 12.8 版 PyTorch、FP32。requirements.txt 锁定实测版本。torch 是开发构建，需从已有环境或与平台匹配的官方 cu128 wheel 安装相同版本；若当前索引已清理旧 wheel，需要使用留存的 wheel。其他构建的数值、性能和复现结果可能变化。

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --extra-index-url https://download.pytorch.org/whl/nightly/cu128 -r requirements.txt
```

## 预处理与模型

共享 BPE 仅拟合完整训练集，词表大小 8,000；PAD/BOS/EOS/UNK 为 0/1/2/3。训练双语长度第 99.5 百分位决定截断上限，保留 EOS，按批动态补齐。可将固定修订的 train.jsonl、val.jsonl、test.jsonl 放在 data/raw/ 使用离线缓存；本地读取时校验文件 SHA-256。

E1 和 E6 是双层 GRU/LSTM 编解码器，隐维分别为 336/286。E3 在 GRU 上增加加性注意力并屏蔽源端补齐。E2 使用 nn.Transformer。E4/E7 手写 Post-LN/Pre-LN，编码器和解码器各两层、4 头、d_model=256、FFN=512、正弦位置编码。所有模型使用 256 维共享嵌入，输出投影与词嵌入绑定。

|模型|可训练参数|学习率|batch|dropout|标签平滑|冻结 beam / α|
|---|---:|---:|---:|---:|---:|---:|
|E1|4,698,560|0.001|64|0.1|0.1|8 / 1|
|E2|4,692,800|0.001|64|0.1|0.0|8 / 1|
|E3|5,264,049|0.001|64|0.1|0.1|8 / 1|
|E4|4,692,800|0.001|64|0.1|0.0|4 / 1|
|E6|4,687,456|0.001|64|0.1|0.1|8 / 0|
|E7|4,692,800|0.001|64|0.1|0.0|4 / 1|

## 从头复现

以下 Linux shell 命令顺序执行六种模型，每次使用独立的模型、种子和配置目录。训练使用 AdamW、裁剪前全局梯度范数、1.0 梯度裁剪；最多 50 轮，验证 BLEU-4 同分时取较低验证 CE，耐心 8。相同命令从最近已提交的 epoch 恢复。E1/E3/E6 使用原生 CUDA 循环网络。训练结束后用随附 JSON 中的冻结策略独立评价。

```bash
for model in E1 E2 E3 E4 E6 E7; do
  for seed in 42 123 2026; do
    python code/reproduce.py train --model "$model" --seed "$seed" || exit 1
  done
done
for model in E1 E2 E3 E4 E6 E7; do
  for seed in 42 123 2026; do
    python code/reproduce.py evaluate --model "$model" --seed "$seed" || exit 1
  done
done
```

训练和测试结果位于 results/reproduction/。评分采用 SacreBLEU 语料级 13a 分词、指数平滑，ROUGE-L 逐句 F1 宏平均，microsoft/deberta-large-mnli 默认层、batch 8 的 BERTScore 平均 F1。生成得分为累积 log 概率除以 ((5+L)/6)^α。测试集不参与任何配置选择。报告所述种子间标准差使用样本标准差。

## 验证消融与绘图

在解压目录运行以下命令。每个模型与种子只读自己的最佳权重，validate 保存十种配置的验证译文与指标，plot 从同一目录读取历史和消融结果。分析脚本可同时读取多个复现实验目录。

```bash
python code/reproduce.py validate --model E1 --seed 42
python code/reproduce.py plot --model E1 --seed 42
python code/analyze.py results/reproduction/E*-* --out results/figures
python -m unittest discover -s code/tests
```

Windows 可通过 .venv\Scripts\python.exe 运行上述 Python 入口。若已保留精确版本的 wheel，可先用 python -m pip install 安装该本地文件，再安装 requirements.txt；原实验环境也可直接复用。

基线分阶段搜索入口为 `python code/tune.py pilot`。生成全部模型的训练曲线、验证样本 0 的真实候选轨迹及可用的注意力图，可在训练完成后执行：

```bash
for m in E1 E2 E3 E4 E6 E7; do
  for s in 42 123 2026; do
    python code/reproduce.py plot --model "$m" --seed "$s" || exit 1
  done
done
python code/analyze.py results/reproduction/E*-* --out results/figures
```

测试速度图使用同步后的解码时长，分组指标沿用训练数据生成的 stats.json 长度边界。
