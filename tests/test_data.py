import pandas as pd

from delay_model.data import clean, load_raw, parse_dates, to_snake_case


def test_parse_both_date_formats_and_text():
    s = pd.Series(["2-Jun-06", "6/2/06", "Pre-PQ Process", "N/A - From RDC", None])
    out = parse_dates(s)
    assert out.iloc[0] == pd.Timestamp("2006-06-02")
    assert out.iloc[1] == pd.Timestamp("2006-06-02")
    assert out.iloc[2:].isna().all()


def test_snake_case():
    assert to_snake_case("PO / SO #") == "po_so"
    assert to_snake_case("Weight (Kilograms)") == "weight_kilograms"


def test_target_and_text_in_numeric_columns(dataset):
    assert set(dataset["is_late"].unique()) <= {0, 1}
    assert (dataset.loc[dataset["is_late"] == 1, "delay_days"] > 0).all()
    assert dataset["weight_kilograms"].isna().all()  # "Weight Captured Separately"
    assert dataset["scheduled_delivery_date"].is_monotonic_increasing


def test_open_orders_kept_when_unlabelled(raw_csv):
    raw = load_raw(raw_csv)
    raw.loc[:9, "delivered_to_client_date"] = ""
    assert len(clean(raw)) == len(raw) - 10
    unlabelled = clean(raw, labelled=False)
    assert len(unlabelled) == len(raw)
    assert unlabelled["is_late"].isna().sum() == 10
