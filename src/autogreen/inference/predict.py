from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer

from autogreen.data.dataset import GreenSentenceDataset, LabelColumns
from autogreen.models.multitask_macbert import AutoGreenMacBERT


ACTION_COLS = [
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

MAIN_LABEL_NAMES = ["non_green", "symbolic_green", "substantive_green"]


class AutoGreenPredictor:
    def __init__(
        self,
        model_dir: str,
        max_length: int = 128,
        action_threshold: float = 0.5,
        device: str | None = None,
    ) -> None:
        self.model_dir = model_dir
        self.max_length = max_length
        self.action_threshold = action_threshold
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoGreenMacBERT.load(model_dir).to(self.device)
        self.model.eval()

    def predict_dataframe(self, df: pd.DataFrame, batch_size: int = 32) -> pd.DataFrame:
        label_cols = LabelColumns(action_cols=ACTION_COLS)
        ds = GreenSentenceDataset(
            df,
            self.tokenizer,
            max_length=self.max_length,
            label_cols=label_cols,
            has_labels=False,
        )
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False)

        rows: list[pd.DataFrame] = []
        with torch.no_grad():
            offset = 0
            for batch in tqdm(loader, desc="Predicting"):
                batch = {k: v.to(self.device) for k, v in batch.items()}
                out = self.model(**batch)

                main_prob = torch.softmax(out.main_logits, dim=-1).cpu()
                mixed_prob = torch.sigmoid(out.mixed_logits).cpu()
                action_prob = torch.sigmoid(out.action_logits).cpu()

                size = main_prob.shape[0]
                part = df.iloc[offset:offset + size].reset_index(drop=True).copy()
                offset += size

                pred_label = main_prob.argmax(dim=-1).numpy()
                part["pred_label"] = pred_label
                part["pred_label_name"] = [MAIN_LABEL_NAMES[i] for i in pred_label]
                for i, name in enumerate(MAIN_LABEL_NAMES):
                    part[f"prob_{name}"] = main_prob[:, i].numpy()

                part["mixed_prob"] = mixed_prob.numpy()
                part["mixed_pred"] = (mixed_prob.numpy() >= self.action_threshold).astype(int)

                for j, col in enumerate(ACTION_COLS):
                    part[f"{col}_prob"] = action_prob[:, j].numpy()
                    part[f"{col}_pred"] = (action_prob[:, j].numpy() >= self.action_threshold).astype(int)

                rows.append(part)

        return pd.concat(rows, ignore_index=True) if rows else df.copy()


def predict_file(
    input_path: str,
    model_dir: str,
    output_path: str,
    batch_size: int = 32,
    max_length: int = 128,
    action_threshold: float = 0.5,
) -> None:
    df = pd.read_csv(input_path)
    predictor = AutoGreenPredictor(
        model_dir=model_dir,
        max_length=max_length,
        action_threshold=action_threshold,
    )
    pred = predictor.predict_dataframe(df, batch_size=batch_size)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    pred.to_csv(output_path, index=False, encoding="utf-8-sig")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--action-threshold", type=float, default=0.5)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    predict_file(
        input_path=args.input,
        model_dir=args.model_dir,
        output_path=args.output,
        batch_size=args.batch_size,
        max_length=args.max_length,
        action_threshold=args.action_threshold,
    )
