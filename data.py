import os
from typing import Dict, Tuple

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset


class SeqDataset(Dataset):
    def __init__(self, dataframe: pd.DataFrame):
        required_columns = {"seq", "len_seq", "next"}
        missing = required_columns.difference(dataframe.columns)
        if missing:
            raise ValueError(f"Missing required columns: {sorted(missing)}")

        self.seq_data = [torch.tensor(seq, dtype=torch.long) for seq in dataframe["seq"]]
        self.len_seq_data = [torch.tensor(length, dtype=torch.long) for length in dataframe["len_seq"]]
        self.next_data = [torch.tensor(target, dtype=torch.long) for target in dataframe["next"]]

    def __len__(self) -> int:
        return len(self.seq_data)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "seq": self.seq_data[idx],
            "len_seq": self.len_seq_data[idx],
            "next": self.next_data[idx],
        }


def load_split(dataset_dir: str, split_name: str) -> pd.DataFrame:
    split_path = os.path.join(dataset_dir, f"{split_name}_data.df")
    if not os.path.exists(split_path):
        raise FileNotFoundError(f"Cannot find split file: {split_path}")
    return pd.read_pickle(split_path)


def infer_dataset_stats(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame) -> Tuple[int, int]:
    seq_len = len(train_df.iloc[0]["seq"])

    max_next = max(
        int(train_df["next"].max()),
        int(val_df["next"].max()),
        int(test_df["next"].max()),
    )
    item_num = max_next + 1
    return item_num, seq_len


def get_dataloaders(dataset_dir: str, batch_size: int) -> Tuple[DataLoader, DataLoader, DataLoader, Dict[str, int]]:
    train_df = load_split(dataset_dir, "train")
    val_df = load_split(dataset_dir, "val")
    test_df = load_split(dataset_dir, "test")

    item_num, seq_len = infer_dataset_stats(train_df, val_df, test_df)

    train_loader = DataLoader(SeqDataset(train_df), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(SeqDataset(val_df), batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(SeqDataset(test_df), batch_size=batch_size, shuffle=False)

    stats = {"item_num": item_num, "seq_len": seq_len}
    return train_loader, val_loader, test_loader, stats
