from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from autogreen.index.tgso import build_tgso


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--method", choices=["pca", "equal"], default="pca")
    parser.add_argument("--firm-col", default="firm_id")
    parser.add_argument("--year-col", default="year")
    parser.add_argument("--label-col", default="pred_label")
    parser.add_argument("--min-action-sentences", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pred = pd.read_csv(args.predictions)
    tgso = build_tgso(
        pred,
        method=args.method,
        firm_col=args.firm_col,
        year_col=args.year_col,
        label_col=args.label_col,
        min_action_sentences=args.min_action_sentences,
    )
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    tgso.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(f"Saved TGSO firm-year index to {args.output}")


if __name__ == "__main__":
    main()
