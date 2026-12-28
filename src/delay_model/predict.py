"""Score open orders with the saved model.

    python -m delay_model.predict --input open_orders.csv --output scored.csv

The input has the same columns as the SCMS file; delivery dates may be empty.
Supplier history features are computed from the delivery log stored with the model.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

from delay_model.data import clean, load_raw
from delay_model.features import FEATURE_SETS, build_features

DEFAULT_MODEL = Path(__file__).resolve().parents[2] / "models" / "late_delivery_model.joblib"


def score(orders: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    history = bundle["history"].loc[~bundle["history"]["id"].isin(orders["id"])]
    combined = (
        pd.concat([history.assign(_open=False), orders.assign(_open=True)], ignore_index=True)
        .sort_values("scheduled_delivery_date", kind="stable")
        .reset_index(drop=True)
    )
    for col in orders.columns.difference(combined.columns):
        combined[col] = pd.NA
    X = build_features(combined)
    cats, nums = FEATURE_SETS[bundle["spec"]["features"]]

    mask = combined["_open"].to_numpy()
    proba = bundle["model"].predict_proba(X.loc[mask, cats + nums])[:, 1]
    out = combined.loc[mask, ["id", "vendor", "product_group", "shipment_mode", "country", "scheduled_delivery_date"]].copy()
    out["late_risk_score"] = proba.round(4)
    out["flag_late"] = (proba >= bundle["threshold"]).astype(int)
    return out.sort_values("late_risk_score", ascending=False).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args()

    bundle = joblib.load(args.model)
    orders = clean(load_raw(args.input), labelled=False)
    scored = score(orders, bundle)
    scored.to_csv(args.output, index=False)
    print(f"scored {len(scored)} orders, {scored['flag_late'].sum()} flagged as likely late -> {args.output}")


if __name__ == "__main__":
    main()
