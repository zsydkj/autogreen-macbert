from __future__ import annotations

import argparse

import pandas as pd


def run_two_way_fe(
    df: pd.DataFrame,
    dependent: str,
    treatment: str,
    controls: list[str],
    firm_col: str = "firm_id",
    year_col: str = "year",
):
    """Run two-way fixed-effect regression.

    Preferred backend: linearmodels.PanelOLS with firm-clustered errors.
    Fallback backend: statsmodels OLS with firm/year dummies.
    """
    cols = [dependent, treatment, firm_col, year_col] + controls
    data = df[cols].dropna().copy()

    try:
        from linearmodels.panel import PanelOLS
        data = data.set_index([firm_col, year_col])
        y = data[dependent]
        x = data[[treatment] + controls]
        model = PanelOLS(y, x, entity_effects=True, time_effects=True)
        return model.fit(cov_type="clustered", cluster_entity=True)
    except Exception:
        import statsmodels.formula.api as smf
        rhs = " + ".join([treatment] + controls)
        formula = f"{dependent} ~ {rhs} + C({firm_col}) + C({year_col})"
        model = smf.ols(formula, data=data)
        return model.fit(cov_type="cluster", cov_kwds={"groups": data[firm_col]})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--panel", required=True)
    parser.add_argument("--dependent", required=True)
    parser.add_argument("--treatment", required=True)
    parser.add_argument("--controls", nargs="*", default=[])
    parser.add_argument("--firm-col", default="firm_id")
    parser.add_argument("--year-col", default="year")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.panel)
    result = run_two_way_fe(
        df=df,
        dependent=args.dependent,
        treatment=args.treatment,
        controls=args.controls,
        firm_col=args.firm_col,
        year_col=args.year_col,
    )
    print(result.summary)


if __name__ == "__main__":
    main()
