from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


DEFAULT_ACTION_PRED_COLS = [
    "energy_saving_pred",
    "emission_reduction_pred",
    "clean_production_pred",
    "green_rd_pred",
    "green_supply_chain_pred",
    "battery_recycling_pred",
    "green_products_services_pred",
    "environmental_compliance_pred",
    "environmental_management_investment_pred",
]


def construct_components(
    predictions: pd.DataFrame,
    firm_col: str = "firm_id",
    year_col: str = "year",
    label_col: str = "pred_label",
    action_cols: list[str] | None = None,
    min_action_sentences: int = 1,
) -> pd.DataFrame:
    """Construct GPR, SGS, SYM, and ACT from sentence-level predictions.

    Label convention:
    - 0: non-green
    - 1: symbolic green
    - 2: substantive green
    """
    action_cols = action_cols or DEFAULT_ACTION_PRED_COLS
    required = [firm_col, year_col, label_col]
    missing = [c for c in required if c not in predictions.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    rows = []
    for (firm, year), g in predictions.groupby([firm_col, year_col], dropna=False):
        n = len(g)
        if n == 0:
            continue

        green = g[label_col].isin([1, 2]).sum()
        substantive = (g[label_col] == 2).sum()
        symbolic = (g[label_col] == 1).sum()

        available_actions = [c for c in action_cols if c in g.columns]
        if available_actions:
            covered = [(g[c].sum() >= min_action_sentences) for c in available_actions]
            act = float(np.mean(covered))
        else:
            act = np.nan

        rows.append({
            firm_col: firm,
            year_col: year,
            "n_candidate_sentences": n,
            "n_green_sentences": int(green),
            "n_substantive_sentences": int(substantive),
            "n_symbolic_sentences": int(symbolic),
            "GPR": green / n,
            "SGS": substantive / n,
            "SYM": symbolic / n,
            "ACT": act,
        })

    return pd.DataFrame(rows)


def add_tgso_index(
    components: pd.DataFrame,
    method: str = "pca",
    positive_cols: tuple[str, ...] = ("GPR", "SGS", "ACT"),
    negative_cols: tuple[str, ...] = ("SYM",),
) -> pd.DataFrame:
    """Add PCA-based or equal-weight TGSO to component dataframe."""
    df = components.copy()
    feature_cols = list(positive_cols + negative_cols)
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing TGSO component columns: {missing}")

    x = df[feature_cols].astype(float).fillna(0.0).copy()
    for c in negative_cols:
        x[c] = -x[c]

    z = StandardScaler().fit_transform(x.values)

    if method == "pca":
        if len(df) < 2:
            df["TGSO"] = z.mean(axis=1)
            df["TGSO_method"] = "equal_fallback_single_row"
            return df
        pca = PCA(n_components=1)
        score = pca.fit_transform(z).ravel()
        # Align direction so higher GPR/SGS/ACT usually means higher TGSO.
        if np.corrcoef(score, x[list(positive_cols)].mean(axis=1))[0, 1] < 0:
            score = -score
        df["TGSO"] = score
        df["TGSO_pca_explained_variance"] = float(pca.explained_variance_ratio_[0])
        df["TGSO_method"] = "pca"
    elif method == "equal":
        df["TGSO"] = z.mean(axis=1)
        df["TGSO_method"] = "equal"
    else:
        raise ValueError("method must be 'pca' or 'equal'")

    return df


def build_tgso(
    predictions: pd.DataFrame,
    method: str = "pca",
    firm_col: str = "firm_id",
    year_col: str = "year",
    label_col: str = "pred_label",
    action_cols: list[str] | None = None,
    min_action_sentences: int = 1,
) -> pd.DataFrame:
    comp = construct_components(
        predictions=predictions,
        firm_col=firm_col,
        year_col=year_col,
        label_col=label_col,
        action_cols=action_cols,
        min_action_sentences=min_action_sentences,
    )
    return add_tgso_index(comp, method=method)
