"""Compare baselines and models with a yearly rolling backtest, then report on a held-out year.

Protocol
  1. Backtest 2011-2014: for every year, train on all earlier years and score that year.
     Feature set and hyperparameters are chosen on the mean backtest PR-AUC only.
  2. Decision threshold: best F1 on the 2014 backtest fold.
  3. Final check: train on everything before 2015, evaluate once on 2015.

    python -m delay_model.train
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    PrecisionRecallDisplay,
    RocCurveDisplay,
    average_precision_score,
    roc_auc_score,
)

from delay_model.baselines import HistoricalRateBaseline, MajorityBaseline  # noqa: E402
from delay_model.data import RAW_FILE, load_dataset  # noqa: E402
from delay_model.evaluate import (  # noqa: E402
    best_f1_threshold,
    bootstrap_ci,
    bootstrap_diff_ci,
    classification_metrics,
)
from delay_model.features import FEATURE_SETS, TARGET, build_features, year_folds  # noqa: E402
from delay_model.models import GBM_GRID, gradient_boosting, logistic_regression  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
BACKTEST_YEARS = [2011, 2012, 2013, 2014]
TEST_YEAR = 2015
HISTORY_COLUMNS = [
    "id", "vendor", "shipment_mode", "country",
    "scheduled_delivery_date", "delivered_to_client_date", "is_late",
]
COLORS = {
    "majority_baseline": "#9e9e9e",
    "historical_rate_baseline": "#e07b39",
    "logistic_regression": "#4c9a5f",
    "gradient_boosting": "#3b6ea8",
}
log = logging.getLogger("delay_model")


def make_model(spec: dict):
    kind = spec["kind"]
    if kind == "majority":
        return MajorityBaseline()
    if kind == "historical_rate":
        return HistoricalRateBaseline()
    cats, nums = FEATURE_SETS[spec["features"]]
    if kind == "logistic_regression":
        return logistic_regression(cats, nums)
    return gradient_boosting(cats, nums, **spec.get("params", {}))


def backtest(spec: dict, X: pd.DataFrame, y: np.ndarray, df: pd.DataFrame) -> dict:
    per_year, preds = {}, {}
    for year, tr, te in year_folds(df, BACKTEST_YEARS):
        proba = make_model(spec).fit(X.loc[tr], y[tr]).predict_proba(X.loc[te])[:, 1]
        per_year[year] = {
            "roc_auc": round(roc_auc_score(y[te], proba), 4),
            "pr_auc": round(average_precision_score(y[te], proba), 4),
            "late_rate": round(float(y[te].mean()), 4),
        }
        preds[year] = (te, proba)
    return {
        "spec": spec,
        "per_year": per_year,
        "mean_roc_auc": round(float(np.mean([v["roc_auc"] for v in per_year.values()])), 4),
        "mean_pr_auc": round(float(np.mean([v["pr_auc"] for v in per_year.values()])), 4),
        "_preds": preds,
    }


def run(data_path: Path, out_dir: Path, model_dir: Path, gbm_grid: list[dict] = GBM_GRID) -> dict:
    df = load_dataset(data_path)
    X = build_features(df)
    y = df[TARGET].to_numpy(dtype=int)
    log.info("rows=%d late_rate=%.3f", len(df), y.mean())

    # 1) feature sets, default hyperparameters
    specs = [{"kind": "majority"}, {"kind": "historical_rate"}]
    for fs in FEATURE_SETS:
        specs += [{"kind": "logistic_regression", "features": fs}, {"kind": "gradient_boosting", "features": fs}]
    runs = {label(s): backtest(s, X, y, df) for s in specs}
    for name, r in runs.items():
        log.info("backtest %-40s roc %.3f pr %.3f", name, r["mean_roc_auc"], r["mean_pr_auc"])

    # 2) tune gradient boosting on its best feature set
    best_fs = max(
        (r for r in runs.values() if r["spec"]["kind"] == "gradient_boosting"),
        key=lambda r: r["mean_pr_auc"],
    )["spec"]["features"]
    for params in gbm_grid:
        spec = {"kind": "gradient_boosting", "features": best_fs, "params": params}
        runs[label(spec)] = backtest(spec, X, y, df)
        log.info("tuning %s -> pr %.3f", params, runs[label(spec)]["mean_pr_auc"])

    def best_of(kind):
        return max((r for r in runs.values() if r["spec"]["kind"] == kind), key=lambda r: r["mean_pr_auc"])

    finalists = {
        "majority_baseline": runs[label({"kind": "majority"})],
        "historical_rate_baseline": runs[label({"kind": "historical_rate"})],
        "logistic_regression": best_of("logistic_regression"),
        "gradient_boosting": best_of("gradient_boosting"),
    }
    selected = max(["logistic_regression", "gradient_boosting"], key=lambda n: finalists[n]["mean_pr_auc"])

    # 3) hold-out year
    year = df["scheduled_delivery_date"].dt.year
    tr, te = df.index[year < TEST_YEAR], df.index[year == TEST_YEAR]
    test_results, test_scores, fitted = {}, {}, {}
    for name, r in finalists.items():
        idx_2014, p_2014 = r["_preds"][BACKTEST_YEARS[-1]]
        threshold = 0.5 if name == "majority_baseline" else best_f1_threshold(y[idx_2014], p_2014)
        model = make_model(r["spec"]).fit(X.loc[tr], y[tr])
        proba = model.predict_proba(X.loc[te])[:, 1]
        fitted[name], test_scores[name] = model, proba
        test_results[name] = classification_metrics(y[te], proba, threshold)
        if name != "majority_baseline":
            test_results[name]["roc_auc_ci95"] = bootstrap_ci(y[te], proba)
            test_results[name]["pr_auc_ci95"] = bootstrap_ci(y[te], proba, average_precision_score)
        log.info("test %s: %s", name, test_results[name])

    base = test_scores["historical_rate_baseline"]
    lift = {
        name: {
            "pr_auc_diff_ci95": bootstrap_diff_ci(y[te], test_scores[name], base, average_precision_score),
            "roc_auc_diff_ci95": bootstrap_diff_ci(y[te], test_scores[name], base, roc_auc_score),
        }
        for name in ("logistic_regression", "gradient_boosting")
    }

    importance = feature_importance(fitted[selected], finalists[selected]["spec"], X.loc[te], y[te])

    summary = {
        "data": {
            "rows": len(df),
            "late_rate": round(float(y.mean()), 4),
            "period": f"{df.scheduled_delivery_date.min():%Y-%m-%d} .. {df.scheduled_delivery_date.max():%Y-%m-%d}",
            "rows_per_year": year.value_counts().sort_index().to_dict(),
            "late_rate_per_year": df.groupby(year)[TARGET].mean().round(4).to_dict(),
        },
        "backtest_years": BACKTEST_YEARS,
        "test_year": TEST_YEAR,
        "backtest": {n: strip(r) for n, r in sorted(runs.items(), key=lambda kv: -kv[1]["mean_pr_auc"])},
        "finalists": {n: r["spec"] for n, r in finalists.items()},
        "selected_model": selected,
        "test": test_results,
        "test_vs_historical_baseline": lift,
        "permutation_importance_test": importance,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2, default=str))
    (out_dir / "results.md").write_text(render_markdown(summary, finalists))
    plot_curves(y[te], test_scores, fig_dir / "test_curves.png")
    plot_backtest(finalists, fig_dir / "backtest_pr_auc.png")
    plot_importance(importance, fig_dir / "feature_importance.png")

    # production artifact: selected model on all labelled data + history log for scoring
    spec = finalists[selected]["spec"]
    idx_2014, p_2014 = finalists[selected]["_preds"][BACKTEST_YEARS[-1]]
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": make_model(spec).fit(X, y),
            "spec": spec,
            "threshold": best_f1_threshold(y[idx_2014], p_2014),
            "history": df[HISTORY_COLUMNS],
        },
        model_dir / "late_delivery_model.joblib",
    )
    return summary


def label(spec: dict) -> str:
    parts = [spec["kind"]]
    if "features" in spec:
        parts.append(spec["features"])
    if "params" in spec:
        parts.append(",".join(f"{k}={v}" for k, v in spec["params"].items()))
    return " | ".join(parts)


def strip(r: dict) -> dict:
    return {k: v for k, v in r.items() if not k.startswith("_")}


def feature_importance(model, spec: dict, X: pd.DataFrame, y, n_repeats: int = 10) -> dict:
    cats, nums = FEATURE_SETS[spec["features"]]
    cols = cats + nums
    res = permutation_importance(
        model, X[cols], y, scoring="average_precision", n_repeats=n_repeats, random_state=42
    )
    order = np.argsort(res.importances_mean)[::-1]
    return {cols[i]: round(float(res.importances_mean[i]), 4) for i in order}


def plot_curves(y_test, scores: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    shown = [n for n in scores if n != "majority_baseline"]
    for ax in axes:
        ax.set_prop_cycle(color=[COLORS[n] for n in shown])
    for name in shown:
        label = name.replace("_", " ")
        PrecisionRecallDisplay.from_predictions(y_test, scores[name], name=label, ax=axes[0])
        RocCurveDisplay.from_predictions(y_test, scores[name], name=label, ax=axes[1])
    axes[0].axhline(np.mean(y_test), color="grey", linestyle=":", label="late rate")
    axes[0].set_title(f"Precision-recall, test {TEST_YEAR}")
    axes[1].plot([0, 1], [0, 1], "k--", linewidth=0.8)
    axes[1].set_title(f"ROC, test {TEST_YEAR}")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_backtest(finalists: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, r in finalists.items():
        years = sorted(r["per_year"])
        ax.plot(years, [r["per_year"][yr]["pr_auc"] for yr in years], marker="o", color=COLORS[name], label=name.replace("_", " "))
    ax.set_xticks(BACKTEST_YEARS)
    ax.set_ylabel("PR-AUC")
    ax.set_title("Rolling backtest (train on all earlier years)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_importance(importance: dict, path: Path, top: int = 12) -> None:
    items = list(importance.items())[:top][::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh([k for k, _ in items], [v for _, v in items], color="#3b6ea8")
    ax.set_xlabel("drop in PR-AUC when shuffled")
    ax.set_title(f"Permutation importance (test {TEST_YEAR})")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def render_markdown(summary: dict, finalists: dict) -> str:
    d = summary["data"]
    out = [
        "# Results",
        "",
        f"{d['rows']} delivered shipment lines ({d['period']}), {d['late_rate']:.1%} late.",
        "",
        "## Rolling backtest 2011-2014",
        "",
        "Each year is scored by a model trained on all earlier years. Model choice uses only these numbers.",
        "",
        "| model | config | " + " | ".join(f"PR-AUC {y}" for y in summary["backtest_years"]) + " | mean PR-AUC | mean ROC-AUC |",
        "|---|---|" + "---:|" * (len(summary["backtest_years"]) + 2),
    ]
    for name, r in finalists.items():
        cfg = label(r["spec"]).split(" | ", 1)[1].replace(" | ", "; ") if " | " in label(r["spec"]) else "-"
        cells = " | ".join(f"{r['per_year'][y]['pr_auc']:.3f}" for y in summary["backtest_years"])
        out.append(f"| {name.replace('_', ' ')} | {cfg} | {cells} | **{r['mean_pr_auc']:.3f}** | {r['mean_roc_auc']:.3f} |")
    out += [
        "",
        f"## Hold-out year {summary['test_year']}",
        "",
        "Trained on all years before, threshold = best F1 on the 2014 backtest fold. 95 % bootstrap intervals in brackets.",
        "",
        "| model | ROC-AUC | PR-AUC | precision | recall | F1 | flagged |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, t in summary["test"].items():
        auc = f"{t['roc_auc']:.3f}" + (" [{:.3f}, {:.3f}]".format(*t["roc_auc_ci95"]) if "roc_auc_ci95" in t else "")
        pr = f"{t['pr_auc']:.3f}" + (" [{:.3f}, {:.3f}]".format(*t["pr_auc_ci95"]) if "pr_auc_ci95" in t else "")
        out.append(
            f"| {name.replace('_', ' ')} | {auc} | {pr} | {t['precision']:.3f} | {t['recall']:.3f} | "
            f"{t['f1']:.3f} | {t['flagged_share']:.1%} |"
        )
    out += ["", "Difference to the historical-rate baseline on the hold-out year (paired bootstrap, 95 %):", ""]
    for name, diff in summary["test_vs_historical_baseline"].items():
        out.append(
            f"- {name.replace('_', ' ')}: PR-AUC {diff['pr_auc_diff_ci95'][0]:+.3f} [{diff['pr_auc_diff_ci95'][1]:+.3f}, {diff['pr_auc_diff_ci95'][2]:+.3f}], "
            f"ROC-AUC {diff['roc_auc_diff_ci95'][0]:+.3f} [{diff['roc_auc_diff_ci95'][1]:+.3f}, {diff['roc_auc_diff_ci95'][2]:+.3f}]"
        )
    out += [
        "",
        f"Selected model: **{summary['selected_model'].replace('_', ' ')}**",
        "",
        "## Permutation importance (hold-out year, top 10)",
        "",
        "| feature | PR-AUC drop |",
        "|---|---:|",
    ]
    for feat, val in list(summary["permutation_importance_test"].items())[:10]:
        out.append(f"| {feat} | {val:.4f} |")
    return "\n".join(out) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=RAW_FILE)
    parser.add_argument("--reports", type=Path, default=ROOT / "reports")
    parser.add_argument("--models", type=Path, default=ROOT / "models")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(args.data, args.reports, args.models)


if __name__ == "__main__":
    main()
