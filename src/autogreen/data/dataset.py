from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase


DEFAULT_ACTION_COLS = [
    "energy_saving",
    "emission_reduction",
    "clean_production",
    "green_rd",
    "green_supply_chain",
    "battery_recycling",
    "green_products_services",
    "environmental_compliance",
    "environmental_management_investment",
]


@dataclass
class LabelColumns:
    text_col: str = "text"
    main_label_col: str = "main_label"
    mixed_col: str = "mixed_flag"
    action_cols: list[str] | None = None

    def __post_init__(self) -> None:
        if self.action_cols is None:
            self.action_cols = DEFAULT_ACTION_COLS


class GreenSentenceDataset(Dataset):
    """Dataset for multi-task sentence classification."""

    def __init__(
        self,
        dataframe: pd.DataFrame,
        tokenizer: PreTrainedTokenizerBase,
        max_length: int = 128,
        label_cols: LabelColumns | None = None,
        has_labels: bool = True,
    ) -> None:
        self.df = dataframe.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.label_cols = label_cols or LabelColumns()
        self.has_labels = has_labels

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        row = self.df.iloc[idx]
        text = str(row[self.label_cols.text_col])

        encoded = self.tokenizer(
            text,
            max_length=self.max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        item = {k: v.squeeze(0) for k, v in encoded.items()}

        if self.has_labels:
            item["main_labels"] = torch.tensor(
                int(row[self.label_cols.main_label_col]), dtype=torch.long
            )
            item["mixed_labels"] = torch.tensor(
                float(row[self.label_cols.mixed_col]), dtype=torch.float
            )
            action_values = row[self.label_cols.action_cols].astype(float).values
            item["action_labels"] = torch.tensor(action_values, dtype=torch.float)

        return item
