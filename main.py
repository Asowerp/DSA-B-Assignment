from src.data_loader import load_xsum_splits
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
)
import evaluate
from pathlib import Path
import pandas as pd

from src.train import (
    load_model_and_tokenizer,
    preprocess_function,
    get_training_args,
    build_trainer,
    compute_metrics,
    save_model,
    tokenize_datasets,
)


def main():
    # 加载数据集
    datasets = load_xsum_splits(
        splits=["train", "validation", "test"],
        use_cache=True,
        sample_size=[50000, 2000, 2000],
    )

    # 加载模型和分词器
    model_name = "facebook/bart-base"
    tokenizer, model = load_model_and_tokenizer(model_name)

    # 对数据集进行分词处理
    tokenized_datasets = tokenize_datasets(datasets, tokenizer)
    # 获取训练参数
    output_dir = "./results"
    training_args = get_training_args(output_dir)

    # 构建 Trainer 并开始训练
    trainer = build_trainer(model, tokenizer, training_args, tokenized_datasets)
    trainer.train(resume_from_checkpoint=True)
    test_metrics = trainer.evaluate(
        eval_dataset=tokenized_datasets["test"],
        metric_key_prefix="test",
    )

    print(test_metrics)

    # 保存模型
    save_model(trainer, tokenizer, output_dir)


if __name__ == "__main__":
    main()
