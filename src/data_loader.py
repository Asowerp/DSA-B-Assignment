from datasets import load_dataset
from pathlib import Path
import pandas as pd

RANDOM_SEED = 42


def load_xsum_split(
    split: str, use_cache: bool = True, sample_size: int = None
) -> pd.DataFrame:
    """
    Args:
        - split : 要加载的数据集 split，必须是 "train"、"validation" 或 "test" 之一。
        - use_cache : 是否使用缓存文件（默认为 True）。如果为 True，函数会先检查是否存在缓存的 CSV 文件，如果存在则直接加载；如果不存在则从 Hugging Face 加载数据并保存到缓存。
        - sample_size : 可选的整数，指定要随机抽取的样本数量。如果为 None（默认），则返回整个 split 的数据；如果为一个整数，则从加载的数据中随机抽取指定数量的样本返回。

    Usage:
        df_train = load_xsum_split("train", use_cache=True, sample_size=1000)
    """
    if use_cache:
        cache_path = Path(f"./data/cache/xsum_{split}.csv")
        if cache_path.exists():
            print(f"Loading {split} split from cache...")
            df = pd.read_csv(cache_path)
            if sample_size is not None:
                sample_size = min(sample_size, len(df))
                df = df.sample(n=sample_size, random_state=RANDOM_SEED)
            return df
        else:
            print(f"No cache found for {split} split. Loading from Hugging Face...")
            ds = load_dataset("EdinburghNLP/xsum", split=split)
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            df = ds.to_pandas()
            df.to_csv(cache_path, index=False)
            if sample_size is not None:
                sample_size = min(sample_size, len(df))
                df = df.sample(n=sample_size, random_state=RANDOM_SEED)
            return df
    else:
        print(f"Loading {split} split from Hugging Face...")
        ds = load_dataset("EdinburghNLP/xsum", split=split)
        df = ds.to_pandas()
        if sample_size is not None:
            sample_size = min(sample_size, len(df))
            df = df.sample(n=sample_size, random_state=RANDOM_SEED)
        return df


def load_xsum_splits(
    splits: list[str] = ["train", "validation", "test"],
    use_cache: bool = True,
    sample_size: list[int] | int = None,
) -> dict[str, pd.DataFrame]:
    """
    Args:
        - splits : 要加载的数据集 split 列表，默认是 ["train", "validation", "test"]。
        - use_cache : 是否使用缓存文件（默认为 True）。
        - sample_size : 可选的整数列表，指定每个 split 要随机抽取的样本数量。如果为 None（默认），则返回每个 split 的整个数据；如果为一个整数列表，则从每个加载的数据中随机抽取指定数量的样本返回。
    """
    if sample_size is None:
        sample_size = [None] * len(splits)
    elif isinstance(sample_size, int):
        sample_size = [sample_size] * len(splits)
    return {
        split: load_xsum_split(split, use_cache, ss)
        for split, ss in zip(splits, sample_size)
    }
