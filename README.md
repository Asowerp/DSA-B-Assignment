# DSA B Assignment

这是一个基于 Hugging Face Transformers 的英文文本摘要项目，任务是对 XSum 数据集进行微调，并在训练后生成摘要结果。当前训练入口使用 `facebook/bart-base` 作为预训练模型，配合 `Seq2SeqTrainer` 完成训练、评估与模型保存。

## 项目目标

- 使用 XSum 数据集训练一个新闻摘要模型。
- 支持从缓存 CSV 读取数据，减少重复下载时间。
- 支持继续训练已有 checkpoint，并在训练后评估测试集。
- 支持从最新 checkpoint 加载模型并对单段英文文本生成摘要。

## 目录结构

```text
.
├── main.py                # 训练入口
├── load.py                # 加载已训练 checkpoint 并生成摘要
├── test.py                # 查看本地环境中的 torch / CUDA 信息
├── requirements.txt       # Python 依赖
├── src/
│   ├── data_loader.py     # 数据集加载与缓存
│   ├── train.py           # 训练、评估与保存逻辑
│   ├── config.py          # 预留配置文件
│   └── utils.py           # 预留工具文件
├── data/
│   ├── cache/             # XSum 原始 split 的缓存 CSV
│   └── processed/         # 处理后的数据
├── results/               # 训练输出 checkpoint
└── results.backup/        # 备份的训练结果
```

## 环境依赖

项目主要依赖如下：

- `torch`
- `transformers`
- `datasets`
- `evaluate`
- `pandas`
- `numpy`
- `accelerate`
- `rouge_score`

完整依赖请以 [requirements.txt](requirements.txt) 为准。

## 数据来源

数据来自 Hugging Face 的 `EdinburghNLP/xsum` 数据集。

首次运行时，`src/data_loader.py` 会自动下载数据并缓存到 `data/cache/`；之后再次运行会优先读取缓存文件。

## 训练流程

训练入口在 [main.py](main.py) 中，流程如下：

1. 加载 `train`、`validation` 和 `test` 三个 split。
2. 使用 `facebook/bart-base` 初始化 tokenizer 和模型。
3. 对文本进行分词，并构建 `Seq2SeqTrainer`。
4. 从已有 checkpoint 继续训练。
5. 在测试集上做评估并保存模型到 `results/`。

当前默认的样本规模设置为：

- `train`: 50000
- `validation`: 2000
- `test`: 2000

如果需要完整训练集，可以修改 [main.py](main.py) 中的 `sample_size` 参数。

## 运行方式

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 开始训练

```bash
python main.py
```

训练过程中如果检测到 CUDA，会自动启用 `fp16`。

### 3. 加载 checkpoint 并生成摘要

```bash
python load.py
```

默认会自动寻找 `results/` 下最新的 `checkpoint-*` 目录。你也可以手动指定：

```bash
python load.py --checkpoint results/checkpoint-12500 --text "Your article text here"
```

### 4. 查看本地 PyTorch / CUDA 状态

```bash
python test.py
```

## 关键实现说明

- `src/data_loader.py` 负责把 XSum split 转成 `pandas.DataFrame`，并支持 CSV 缓存。
- `src/train.py` 负责模型加载、tokenize、Trainer 构建、ROUGE 计算和模型保存。
- `load.py` 会从最新 checkpoint 加载 tokenizer 和模型，然后对输入英文文本生成摘要。

## 输出内容

训练完成后，模型和 tokenizer 会保存到 `results/`，并产生多个 `checkpoint-*` 子目录。`results.backup/` 中保存了一份历史备份，可以用于恢复或对比实验结果。

## 备注

- `src/config.py` 和 `src/utils.py` 目前为空，属于预留扩展位置。
- `load.py` 里的帮助文本写的是 T5，但实际代码使用的是通用的 `AutoModelForSeq2SeqLM`，因此更适合把它理解为“加载任意已微调的 seq2seq checkpoint”。
