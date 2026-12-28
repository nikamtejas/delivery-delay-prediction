"""Features known when the order is reviewed: supplier, material and planned lead time.

Everything that is only known after shipping (delivered date, actual weight,
freight and insurance cost) is left out to avoid target leakage.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from delay_model.history import add_history_features, history_feature_names

VENDOR_FEATURES = ["vendor", "fulfill_via", "vendor_inco_term", "manufacturing_site"]
MATERIAL_FEATURES = [
    "product_group",
    "sub_classification",
    "dosage_form",
    "brand",
    "first_line_designation",
]
LOGISTICS_FEATURES = ["shipment_mode", "country", "managed_by"]

CATEGORICAL = VENDOR_FEATURES + MATERIAL_FEATURES + LOGISTICS_FEATURES
LEAD_TIME_FEATURES = ["planned_lead_time_days", "quote_lead_time_days"]
ORDER_FEATURES = ["log_quantity", "log_line_value", "unit_price", "units_per_pack"]
CALENDAR_FEATURES = ["scheduled_month", "scheduled_weekday"]
NUMERIC = LEAD_TIME_FEATURES + ORDER_FEATURES + CALENDAR_FEATURES
HISTORY = history_feature_names()

CORE_CATEGORICAL = ["vendor", "shipment_mode", "product_group", "sub_classification", "country"]
CORE_NUMERIC = LEAD_TIME_FEATURES + ORDER_FEATURES

# (categorical, numeric) per candidate feature set
FEATURE_SETS: dict[str, tuple[list[str], list[str]]] = {
    "all": (CATEGORICAL, NUMERIC),
    "core": (CORE_CATEGORICAL, CORE_NUMERIC),
    "core+history": (CORE_CATEGORICAL, CORE_NUMERIC + HISTORY),
    "all+history": (CATEGORICAL, NUMERIC + HISTORY),
}

LEAKY_COLUMNS = [
    "delivered_to_client_date",
    "delivery_recorded_date",
    "weight_kilograms",
    "freight_cost_usd",
    "line_item_insurance_usd",
    "delay_days",
]

TARGET = "is_late"


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """All candidate features, row-aligned with df. History needs df sorted by schedule date."""
    sched = df["scheduled_delivery_date"]
    X = pd.DataFrame(index=df.index)
    for col in CATEGORICAL:
        X[col] = df[col].astype("string").fillna("missing").astype(object)

    # PO date only exists for direct drops; PQ date is available more often.
    X["planned_lead_time_days"] = (sched - df["po_sent_to_vendor_date"]).dt.days
    X["quote_lead_time_days"] = (sched - df["pq_first_sent_to_client_date"]).dt.days
    X["log_quantity"] = np.log1p(df["line_item_quantity"].clip(lower=0))
    X["log_line_value"] = np.log1p(df["line_item_value"].clip(lower=0))
    X["unit_price"] = df["unit_price"]
    X["units_per_pack"] = df["unit_of_measure_per_pack"]
    X["scheduled_month"] = sched.dt.month
    X["scheduled_weekday"] = sched.dt.day_of_week
    X[NUMERIC] = X[NUMERIC].astype(float)

    hist = add_history_features(df, X[[]].reset_index(drop=True))
    hist.index = X.index
    return pd.concat([X, hist], axis=1)


def year_folds(df: pd.DataFrame, years: list[int]):
    """Rolling origin: for each year, train on everything scheduled before it."""
    year = df["scheduled_delivery_date"].dt.year
    for y in years:
        yield y, df.index[year < y], df.index[year == y]
