"""Model bakeoff, invisible primes, and realized-return investment evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
OUTPUTS = ROOT / "outputs"
CHARTS = OUTPUTS / "charts"

NUMERIC_BORROWER = [
    "fico_range_low",
    "dti",
    "annual_inc",
    "revol_util",
    "revol_bal",
    "total_acc",
    "open_acc",
    "pub_rec",
    "pub_rec_bankruptcies",
    "mort_acc",
    "emp_length_years",
    "loan_amnt",
    "loan_to_income",
    "credit_history_months",
    "term_months",
]
CATEGORICAL = [
    "home_ownership",
    "purpose",
    "verification_status",
    "application_type",
]
PRICING = ["sub_grade_number", "int_rate"]
TARGET = "is_default"


def build_pipeline(model_name: str, include_pricing: bool) -> Pipeline:
    numeric = NUMERIC_BORROWER + (PRICING if include_pricing else [])
    pre = ColumnTransformer(
        [
            (
                "num",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                numeric,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        (
                            "oh",
                            OneHotEncoder(
                                handle_unknown="ignore",
                                min_frequency=50,
                                sparse_output=False,
                            ),
                        ),
                    ]
                ),
                CATEGORICAL,
            ),
        ]
    )
    if model_name == "logistic":
        clf = LogisticRegression(max_iter=2000, class_weight="balanced")
    elif model_name == "random_forest":
        clf = RandomForestClassifier(
            n_estimators=120,
            max_depth=12,
            min_samples_leaf=50,
            max_samples=0.5,
            n_jobs=-1,
            random_state=0,
            class_weight="balanced_subsample",
        )
    elif model_name == "hist_gradient_boosting":
        clf = HistGradientBoostingClassifier(
            learning_rate=0.05,
            max_iter=400,
            random_state=0,
        )
    else:
        raise ValueError(model_name)
    return Pipeline([("pre", pre), ("model", clf)])


def feature_frame(df: pd.DataFrame, include_pricing: bool) -> pd.DataFrame:
    cols = NUMERIC_BORROWER + CATEGORICAL + (PRICING if include_pricing else [])
    return df[cols]


def within_grade_auc(y: pd.Series, score: np.ndarray, grade: pd.Series) -> float:
    score_s = pd.Series(score, index=y.index)
    values = []
    for _, idx in grade.groupby(grade).groups.items():
        y_g = y.loc[idx]
        if y_g.nunique() < 2:
            continue
        values.append(roc_auc_score(y_g, score_s.loc[idx]))
    return float(np.mean(values)) if values else float("nan")


def evaluate(y: pd.Series, score: np.ndarray, grade: pd.Series) -> dict:
    return {
        "roc_auc": float(roc_auc_score(y, score)),
        "pr_auc": float(average_precision_score(y, score)),
        "within_grade_roc_auc": within_grade_auc(y, score, grade),
    }


def choose_threshold(y: pd.Series, score: np.ndarray, grade: pd.Series, target_rate: float) -> float:
    """Pick D-G score threshold whose validation default rate is closest to target_rate."""
    mask = grade.isin(list("DEFG")).to_numpy()
    y_sub = y.to_numpy()[mask]
    s_sub = score[mask]
    candidates = np.unique(np.quantile(s_sub, np.linspace(0.01, 0.50, 50)))
    best_thr = float(np.quantile(s_sub, 0.10))
    best_gap = float("inf")
    for thr in candidates:
        flagged = s_sub <= thr
        n = int(flagged.sum())
        if n < 300:
            continue
        rate = float(y_sub[flagged].mean())
        gap = abs(rate - target_rate)
        # Prefer rates at or below target when gaps are close; require enough volume
        score_gap = gap - (0.002 if rate <= target_rate else 0.0)
        if score_gap < best_gap:
            best_gap = score_gap
            best_thr = float(thr)
    return best_thr


def group_stats(df: pd.DataFrame, mask: pd.Series, name: str) -> dict:
    subset = df.loc[mask]
    return {
        "group": name,
        "loans": int(len(subset)),
        "actual_default_rate": float(subset[TARGET].mean()) if len(subset) else np.nan,
        "average_int_rate": float(subset["int_rate"].mean()) if len(subset) else np.nan,
        "average_fico": float(subset["fico_range_low"].mean()) if len(subset) else np.nan,
        "median_dti": float(subset["dti"].median()) if len(subset) else np.nan,
        "median_loan_to_income": float(subset["loan_to_income"].median()) if len(subset) else np.nan,
        "realized_return": float(subset["realized_return"].mean()) if len(subset) else np.nan,
    }


def main() -> None:
    sns.set_theme(style="whitegrid")
    CHARTS.mkdir(parents=True, exist_ok=True)
    OUTPUTS.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(PROCESSED / "analysis_loans.parquet")
    train = df[df["split"] == "train"].copy()
    valid = df[df["split"] == "validation"].copy()
    test = df[df["split"] == "test"].copy()

    # Grade-only baseline from train sub-grade default rates
    grade_rate = train.groupby("sub_grade")[TARGET].mean()
    valid["risk_grade_only"] = valid["sub_grade"].map(grade_rate)
    test["risk_grade_only"] = test["sub_grade"].map(grade_rate)

    specs = [
        ("grade_only", None, False),
        ("logistic_borrower", "logistic", False),
        ("logistic_buyer", "logistic", True),
        ("random_forest_borrower", "random_forest", False),
        ("random_forest_buyer", "random_forest", True),
        ("hgb_borrower", "hist_gradient_boosting", False),
        ("hgb_buyer", "hist_gradient_boosting", True),
    ]

    bakeoff_rows = []
    models = {}
    for name, model_name, include_pricing in specs:
        if name == "grade_only":
            valid_score = valid["risk_grade_only"].to_numpy()
            test_score = test["risk_grade_only"].to_numpy()
        else:
            pipe = build_pipeline(model_name, include_pricing)
            x_train = feature_frame(train, include_pricing)
            pipe.fit(x_train, train[TARGET])
            valid_score = pipe.predict_proba(feature_frame(valid, include_pricing))[:, 1]
            test_score = pipe.predict_proba(feature_frame(test, include_pricing))[:, 1]
            models[name] = pipe
            valid[f"risk_{name}"] = valid_score
            test[f"risk_{name}"] = test_score

        row = {"model": name}
        row.update({f"valid_{k}": v for k, v in evaluate(valid[TARGET], valid_score, valid["grade_letter"]).items()})
        row.update({f"test_{k}": v for k, v in evaluate(test[TARGET], test_score, test["grade_letter"]).items()})
        bakeoff_rows.append(row)
        print(name, row)

    bakeoff = pd.DataFrame(bakeoff_rows).sort_values("valid_within_grade_roc_auc", ascending=False)
    bakeoff.to_csv(OUTPUTS / "model_bakeoff.csv", index=False)

    # Choose winner among ML models (exclude grade_only) by validation within-grade AUC, then ROC-AUC
    ml = bakeoff[bakeoff["model"] != "grade_only"].copy()
    winner = ml.sort_values(
        ["valid_within_grade_roc_auc", "valid_roc_auc"], ascending=False
    ).iloc[0]["model"]
    print("Winner:", winner)

    score_col = "risk_grade_only" if winner == "grade_only" else f"risk_{winner}"
    if score_col not in valid.columns:
        # ensure scores exist for winner
        pass

    # Grade B default rate on validation as target band for invisible primes
    grade_b_rate = float(valid.loc[valid["grade_letter"] == "B", TARGET].mean())
    thr = choose_threshold(
        valid[TARGET],
        valid[score_col].to_numpy(),
        valid["grade_letter"],
        target_rate=max(grade_b_rate * 1.15, grade_b_rate + 0.01),
    )
    print(f"Validation grade B default rate={grade_b_rate:.3f}; chosen threshold={thr:.4f}")

    test["invisible_prime"] = test["grade_letter"].isin(list("DEFG")) & (
        test[score_col] <= thr
    )
    subprime = test["grade_letter"].isin(list("DEFG"))
    prime = test["grade_letter"].isin(list("AB"))

    # Grade-only comparison picks: lowest grade-only risk among D-G, same count
    n_flag = int(test["invisible_prime"].sum())
    grade_only_rank = test.loc[subprime, "risk_grade_only"]
    cutoff = grade_only_rank.nsmallest(max(n_flag, 1)).max()
    test["grade_only_pick"] = subprime & (test["risk_grade_only"] <= cutoff)

    groups = [
        group_stats(test, prime, "Prime A-B"),
        group_stats(test, test["grade_letter"] == "B", "Grade B"),
        group_stats(test, test["invisible_prime"], "Invisible primes"),
        group_stats(test, subprime & ~test["invisible_prime"], "Other D-G"),
        group_stats(test, subprime, "All D-G"),
        group_stats(test, test["grade_only_pick"], "Grade-only D-G picks"),
    ]
    groups_df = pd.DataFrame(groups)
    groups_df.to_csv(OUTPUTS / "invisible_primes_groups.csv", index=False)
    print(groups_df)

    # Charts
    fig, ax = plt.subplots(figsize=(9, 4))
    plot_df = groups_df[groups_df["group"].isin(["Prime A-B", "Grade B", "Invisible primes", "Other D-G"])]
    colors = ["#bbbbbb", "#bbbbbb", "#2a9d8f", "#999999"]
    ax.barh(plot_df["group"][::-1], 100 * plot_df["actual_default_rate"][::-1], color=colors[::-1])
    ax.set_xlabel("Actual default rate (%)")
    ax.set_title("Invisible primes default like prime borrowers")
    fig.tight_layout()
    fig.savefig(CHARTS / "default_rates_by_group.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4))
    ret = groups_df[groups_df["group"].isin(["Invisible primes", "Other D-G", "All D-G", "Prime A-B", "Grade-only D-G picks"])]
    ax.barh(ret["group"][::-1], 100 * ret["realized_return"][::-1], color="#2a9d8f")
    ax.set_xlabel("Average realized return (%)")
    ax.set_title("Investment proof: realized cash returns by group")
    fig.tight_layout()
    fig.savefig(CHARTS / "realized_returns_by_group.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.barh(bakeoff["model"][::-1], bakeoff["valid_within_grade_roc_auc"][::-1], color="#457b9d")
    ax.set_xlabel("Validation within-grade ROC-AUC")
    ax.set_title("Model bakeoff")
    fig.tight_layout()
    fig.savefig(CHARTS / "model_bakeoff.png", dpi=150)
    plt.close(fig)

    summary = {
        "winner_model": winner,
        "threshold": thr,
        "validation_grade_b_default_rate": grade_b_rate,
        "invisible_prime_count": n_flag,
        "groups": groups,
        "bakeoff": bakeoff.to_dict(orient="records"),
    }
    (OUTPUTS / "results_summary.json").write_text(json.dumps(summary, indent=2))
    print("Wrote outputs to", OUTPUTS)


if __name__ == "__main__":
    main()
