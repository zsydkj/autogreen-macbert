from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup
from tqdm import tqdm

from autogreen.data.dataset import GreenSentenceDataset, LabelColumns
from autogreen.models.multitask_macbert import AutoGreenMacBERT
from autogreen.training.evaluate import evaluate_multitask
from autogreen.utils.seed import set_seed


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


def compute_class_weights(labels: pd.Series, num_labels: int = 3) -> torch.Tensor:
    counts = labels.value_counts().reindex(range(num_labels), fill_value=0).values.astype(float)
    weights = counts.sum() / np.maximum(counts, 1.0)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float)


def train(
    train_path: str,
    valid_path: str,
    model_name: str,
    output_dir: str,
    epochs: int = 10,
    batch_size: int = 32,
    max_length: int = 128,
    lr: float = 5e-5,
    weight_decay: float = 0.01,
    lambda_mixed: float = 0.3,
    lambda_action: float = 0.5,
    seed: int = 42,
) -> None:
    set_seed(seed)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_df = pd.read_csv(train_path)
    valid_df = pd.read_csv(valid_path)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.save_pretrained(output)

    label_cols = LabelColumns(action_cols=ACTION_COLS)
    train_ds = GreenSentenceDataset(train_df, tokenizer, max_length, label_cols, has_labels=True)
    valid_ds = GreenSentenceDataset(valid_df, tokenizer, max_length, label_cols, has_labels=True)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    valid_loader = DataLoader(valid_ds, batch_size=batch_size, shuffle=False)

    class_weights = compute_class_weights(train_df["main_label"]).to(device)
    model = AutoGreenMacBERT(
        model_name_or_path=model_name,
        lambda_mixed=lambda_mixed,
        lambda_action=lambda_action,
        class_weights=class_weights,
    ).to(device)

    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = max(len(train_loader) * epochs, 1)
    warmup_steps = int(total_steps * 0.1)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    best_f1 = -1.0
    history: list[dict] = []

    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0

        for batch in tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}"):
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad()
            out = model(**batch)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            running += float(out.loss.item())

        metrics = evaluate_multitask(model, valid_loader, device=device)
        metrics["epoch"] = epoch
        metrics["train_loss"] = running / max(len(train_loader), 1)
        history.append(metrics)

        print(json.dumps(metrics, ensure_ascii=False, indent=2))

        if metrics["macro_f1"] > best_f1:
            best_f1 = metrics["macro_f1"]
            torch.save(model.state_dict(), output / "pytorch_model.bin")
            model.encoder_config.save_pretrained(output)

    (output / "training_history.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output / "label_schema.json").write_text(
        json.dumps({"main_labels": {"0": "non_green", "1": "symbolic_green", "2": "substantive_green"}, "action_labels": ACTION_COLS}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True)
    parser.add_argument("--valid", required=True)
    parser.add_argument("--model-name", default="hfl/chinese-macbert-base")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--lambda-mixed", type=float, default=0.3)
    parser.add_argument("--lambda-action", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(
        train_path=args.train,
        valid_path=args.valid,
        model_name=args.model_name,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        max_length=args.max_length,
        lr=args.lr,
        weight_decay=args.weight_decay,
        lambda_mixed=args.lambda_mixed,
        lambda_action=args.lambda_action,
        seed=args.seed,
    )
