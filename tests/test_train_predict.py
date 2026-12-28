import json

import joblib

from delay_model import train
from delay_model.data import clean, load_raw
from delay_model.predict import score


def test_end_to_end(raw_csv, tmp_path):
    grid = [{"learning_rate": 0.05, "max_leaf_nodes": 7, "min_samples_leaf": 20, "max_iter": 50}]
    summary = train.run(raw_csv, tmp_path / "reports", tmp_path / "models", gbm_grid=grid)

    assert summary["selected_model"] in {"logistic_regression", "gradient_boosting"}
    assert (tmp_path / "reports" / "results.md").exists()
    assert json.loads((tmp_path / "reports" / "metrics.json").read_text())["test_year"] == 2015
    # vendor drives lateness in the synthetic data, so the model must beat always-on-time
    assert summary["test"][summary["selected_model"]]["pr_auc"] > summary["test"]["majority_baseline"]["pr_auc"]

    bundle = joblib.load(tmp_path / "models" / "late_delivery_model.joblib")
    raw = load_raw(raw_csv).tail(20).copy()
    raw["delivered_to_client_date"] = ""
    scored = score(clean(raw, labelled=False), bundle)
    assert len(scored) == 20
    assert scored["late_risk_score"].between(0, 1).all()
