from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from autogreen.data.preprocess import build_candidate_sentences, load_green_dictionary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--text-col", default="text")
    parser.add_argument("--firm-col", default="firm_id")
    parser.add_argument("--year-col", default="year")
    parser.add_argument("--dictionary", default="data/green_dictionary.txt")
    parser.add_argument("--output", required=True)
    parser.add_argument("--min-hits", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.input)
    terms = load_green_dictionary(args.dictionary)
    candidates = build_candidate_sentences(
        df=df,
        text_col=args.text_col,
        terms=terms,
        firm_col=args.firm_col,
        year_col=args.year_col,
        min_hits=args.min_hits,
    )
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    candidates.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(f"Saved {len(candidates)} candidate sentences to {args.output}")


if __name__ == "__main__":
    main()
