from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix


def plot_confusion_matrix(
    y_true,
    y_pred,
    labels: list[str],
    output_path: str | None = None,
):
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, values_format="d")
    ax.set_title("AutoGreen-MacBERT Confusion Matrix")
    fig.tight_layout()
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=300)
    return fig


def plot_tgso_trend(
    tgso: pd.DataFrame,
    firm_id: str,
    firm_col: str = "firm_id",
    year_col: str = "year",
    output_path: str | None = None,
):
    data = tgso[tgso[firm_col].astype(str) == str(firm_id)].sort_values(year_col)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(data[year_col], data["TGSO"], marker="o")
    ax.set_xlabel("Year")
    ax.set_ylabel("TGSO")
    ax.set_title(f"TGSO Trend: {firm_id}")
    fig.tight_layout()
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=300)
    return fig
