"""Load and clean the SCMS delivery history file."""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

RAW_FILE = Path(__file__).resolve().parents[2] / "data" / "raw" / "SCMS_Delivery_History_Dataset.csv"

DATE_COLUMNS = [
    "pq_first_sent_to_client_date",
    "po_sent_to_vendor_date",
    "scheduled_delivery_date",
    "delivered_to_client_date",
    "delivery_recorded_date",
]
NUMERIC_COLUMNS = [
    "unit_of_measure_per_pack",
    "line_item_quantity",
    "line_item_value",
    "pack_price",
    "unit_price",
    "weight_kilograms",
    "freight_cost_usd",
    "line_item_insurance_usd",
]
# The file mixes two date styles: "2-Jun-06" for delivery dates, "6/2/06" for PQ/PO dates.
DATE_FORMATS = ["%d-%b-%y", "%m/%d/%y"]


def to_snake_case(name: str) -> str:
    return re.sub(r"[^0-9a-zA-Z]+", "_", name.strip()).strip("_").lower()


def parse_dates(s: pd.Series) -> pd.Series:
    """Parse any of the known formats; text like 'Pre-PQ Process' becomes NaT."""
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    for fmt in DATE_FORMATS:
        missing = out.isna()
        out[missing] = pd.to_datetime(s[missing], format=fmt, errors="coerce")
    return out


def load_raw(path: str | Path = RAW_FILE) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig", dtype=str)
    df.columns = [to_snake_case(c) for c in df.columns]
    return df


def clean(raw: pd.DataFrame, labelled: bool = True) -> pd.DataFrame:
    """Type and deduplicate. With labelled=False rows without a delivery date are kept (open orders)."""
    df = raw.copy()
    for col in df.columns:
        df[col] = df[col].str.strip().replace("", pd.NA)
    for col in DATE_COLUMNS:
        df[col] = parse_dates(df[col])
    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col].str.replace(",", "", regex=False), errors="coerce")
    df["id"] = pd.to_numeric(df["id"], errors="coerce").astype("Int64")

    required = ["id", "scheduled_delivery_date"] + (["delivered_to_client_date"] if labelled else [])
    df = df.dropna(subset=required)
    df = df.drop_duplicates(subset="id", keep="last")

    df["delay_days"] = (df["delivered_to_client_date"] - df["scheduled_delivery_date"]).dt.days
    df["is_late"] = (df["delay_days"] > 0).astype("Int64").where(df["delay_days"].notna())
    return df.sort_values("scheduled_delivery_date").reset_index(drop=True)


def load_dataset(path: str | Path = RAW_FILE) -> pd.DataFrame:
    return clean(load_raw(path))
