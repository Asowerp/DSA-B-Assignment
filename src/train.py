from pathlib import Path
import pandas as pd
import evaluate
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, DataCollatorForSeq2Seq
from src.data_loader import load_xsum_split

"""
load_model_and_tokenizer(...)
preprocess_function(...)
tokenize_datasets(...)
get_training_args(...)
compute_metrics(...)
build_trainer(...)
train()
save_model(...)
"""


def load_model_and_tokenizer(model_name: str):
    """
    加载预训练模型和对应的分词器。
    Args:
        - model_name : 预训练模型的名称或路径，例如 "bert-base-uncased"。
    Returns:
        - tokenizer : 加载的分词器对象。
        - model : 加载的预训练模型对象。
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    return tokenizer, model


def preprocess_function(examples, tokenizer):
    """
    对输入文本进行预处理和分词。
    Args:
        - examples : 包含输入文本的字典，通常来自 Hugging Face 数据集。
        - tokenizer : 用于分词的分词器对象。
    Returns:
        - tokenized_inputs : 包含分词结果的字典，适用于模型输入。
    """
    inputs = [doc if doc is not None else "" for doc in examples["document"]]

    targets = examples["summary"]
    tokenized_inputs = tokenizer(
        inputs, truncation=True, padding="max_length", max_length=512
    )
    tokenized_inputs["labels"] = tokenizer(
        targets, truncation=True, padding=False, max_length=128
    )["input_ids"]
    return tokenized_inputs


def tokenize_datasets(datasets, tokenizer):
    """
    对整个数据集进行分词处理。
    Args:
        - datasets : 包含多个 split 的数据集字典，例如 {"train": df_train, "validation": df_val}。
        - tokenizer : 用于分词的分词器对象。
    Returns:
        - tokenized_datasets : 包含分词结果的数据集字典，适用于模型输入。
    """
    from datasets import Dataset

    tokenized_datasets = {}
    for split, df in datasets.items():
        hf_dataset = Dataset.from_pandas(df)
        tokenized_datasets[split] = hf_dataset.map(
            lambda examples: preprocess_function(examples, tokenizer),
            batched=True,
            remove_columns=hf_dataset.column_names,
        )
    return tokenized_datasets


def get_training_args(output_dir: str):
    """
    获取训练参数配置。
    Args:
        - output_dir : 模型和训练结果的输出目录。
    Returns:
        - training_args : 包含训练参数的 Seq2SeqTrainingArguments 对象。
    """
    from transformers import Seq2SeqTrainingArguments

    training_args = Seq2SeqTrainingArguments(
        output_dir=output_dir,
        num_train_epochs=10,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_dir=f"{output_dir}/logs",
        logging_steps=10,
        predict_with_generate=True,
        load_best_model_at_end=True,
        save_total_limit=2,
        generation_max_length=128,
        generation_num_beams=4,
        fp16=torch.cuda.is_available(),
    )
    return training_args


rouge = evaluate.load("rouge")


def compute_metrics(eval_pred, tokenizer):
    """
    计算评估指标，例如 ROUGE 分数。
    Args:
        - eval_pred : 包含模型预测和真实标签的元组 (predictions, labels)。
        - tokenizer : 用于解码预测和标签的分词器对象。
    Returns:
        - metrics : 包含计算结果的字典，例如 {"rouge1": 0.5, "rouge2": 0.3}。
    """
    predictions, labels = eval_pred
    if isinstance(predictions, tuple):
        predictions = predictions[0]

    predictions = np.where(predictions < 0, tokenizer.pad_token_id or 0, predictions)
    labels = np.where(labels != -100, labels, tokenizer.pad_token_id or 0)

    decoded_preds = tokenizer.batch_decode(predictions, skip_special_tokens=True)
    decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
    result = rouge.compute(predictions=decoded_preds, references=decoded_labels)
    return result


def build_trainer(model, tokenizer, training_args, tokenized_datasets):
    """
    构建 Trainer 对象。
    Args:
        - model : 预训练模型对象。
        - tokenizer : 用于分词的分词器对象。
        - training_args : 包含训练参数的 Seq2SeqTrainingArguments 对象。
        - tokenized_datasets : 包含分词结果的数据集字典，适用于模型输入。
    Returns:
        - trainer : 构建好的 Trainer 对象。
    """
    data_collator = DataCollatorForSeq2Seq(
        tokenizer, model=model, label_pad_token_id=-100
    )

    from transformers import Seq2SeqTrainer

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets["validation"],
        compute_metrics=lambda p: compute_metrics(p, tokenizer),
        data_collator=data_collator,
    )
    return trainer


def train(trainer):
    """
    执行模型训练。
    Args:
        - trainer : 已构建好的 Trainer 对象。
    Returns:
        - trainer : 训练完成后的 Trainer 对象，包含训练结果和模型状态。
    """
    trainer.train()
    return trainer


def save_model(trainer, tokenizer, output_dir: str):
    """
    保存训练好的模型和分词器。
    Args:
        - trainer : 已训练好的 Trainer 对象。
        - tokenizer : 分词器对象。
        - output_dir : 模型和分词器的输出目录。
    """
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
