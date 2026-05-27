import pandas as pd

from autogreen.index.tgso import build_tgso


def test_build_tgso_equal():
    df = pd.DataFrame({
        "firm_id": ["A", "A", "B", "B"],
        "year": [2023, 2023, 2023, 2023],
        "pred_label": [2, 1, 0, 2],
        "energy_saving_pred": [1, 0, 0, 1],
        "emission_reduction_pred": [1, 0, 0, 0],
    })
    out = build_tgso(df, method="equal")
    assert {"GPR", "SGS", "SYM", "ACT", "TGSO"}.issubset(out.columns)
    assert len(out) == 2
