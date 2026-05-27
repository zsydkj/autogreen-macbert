from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    f1_score,
    precision_recall_fscore_support,
)
from tqdm import tqdm


def evaluate_multitask(model, dataloader, device: str = "cuda", action_threshold: float = 0.5) -> dict:
    model.eval()
    y_true, y_pred = [], []
    action_true, action_pred = [], []

    total_loss = 0.0
    n_batches = 0

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating", leave=False):
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            if out.loss is not None:
                total_loss += float(out.loss.item())
                n_batches += 1

            main_probs = torch.softmax(out.main_logits, dim=-1)
            y_true.extend(batch["main_labels"].cpu().numpy().tolist())
            y_pred.extend(main_probs.argmax(dim=-1).cpu().numpy().tolist())

            if "action_labels" in batch:
                probs = torch.sigmoid(out.action_logits)
                action_true.append(batch["action_labels"].cpu().numpy())
                action_pred.append((probs.cpu().numpy() >= action_threshold).astype(int))

    precision, recall, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    metrics = {
        "loss": total_loss / max(n_batches, 1),
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_precision": precision,
        "macro_recall": recall,
        "macro_f1": macro_f1,
        "kappa": cohen_kappa_score(y_true, y_pred),
    }

    if action_true:
        at = np.vstack(action_true)
        ap = np.vstack(action_pred)
        metrics["action_micro_f1"] = f1_score(at, ap, average="micro", zero_division=0)
        metrics["action_macro_f1"] = f1_score(at, ap, average="macro", zero_division=0)

    return metrics
