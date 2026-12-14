"""Generate the explanatory graphics used in the slides, briefing, and README.

Run after scripts/prep_full_lendingclub.py and scripts/run_model_bakeoff.py, because
several charts read data/processed/analysis_loans.parquet and the CSVs in outputs/.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
CH = ROOT / "outputs" / "charts"
CH.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"font.family": "DejaVu Sans", "axes.titlesize": 13, "axes.labelsize": 11})


def box(ax, x, y, w, h, text, color):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.03,rounding_size=0.15",
        facecolor=color, edgecolor="#333", lw=1.2,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=10, wrap=True)


def grade_ladder_and_return_split(df: pd.DataFrame) -> None:
    train = df[df.split == "train"]
    g = (
        train.groupby("grade_letter")
        .agg(default=("is_default", "mean"), rate=("int_rate", "mean"))
        .reindex(list("ABCDEFG"))
    )
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(g.index, 100 * g["default"], color="#457b9d")
    ax.set_ylabel("Default rate (%)")
    ax.set_xlabel("LendingClub grade")
    ax.set_title("Default risk rises sharply by grade (training period)")
    for i, (_, row) in enumerate(g.iterrows()):
        ax.text(i, 100 * row["default"] + 1.2, f"{100 * row['default']:.0f}%\n@{row['rate']:.0f}% APR",
                ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(CH / "grade_default_ladder.png", dpi=150)
    plt.close(fig)

    test = df[df.split == "test"]
    vals = [
        test.loc[test.is_default == 0, "realized_return"].mean() * 100,
        test.loc[test.is_default == 1, "realized_return"].mean() * 100,
        test["realized_return"].mean() * 100,
    ]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(["Fully paid\n(~78% of test)", "Defaulted\n(~22% of test)", "All test loans"],
           vals, color=["#2a9d8f", "#e76f51", "#999999"])
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("Average realized return (%)")
    ax.set_title("Why group averages can be negative")
    for i, v in enumerate(vals):
        ax.text(i, v + (2 if v >= 0 else -4), f"{v:.1f}%", ha="center")
    fig.tight_layout()
    fig.savefig(CH / "why_returns_negative.png", dpi=150)
    plt.close(fig)


def lgd_graphic() -> None:
    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")
    ax.set_title("How we measure loss given default (LGD) from real cash — not an assumption", pad=12, fontweight="bold")
    box(ax, 0.3, 3.8, 2.8, 1.4, "Lend $10,000\n(loan_amnt)", "#dbeafe")
    box(ax, 3.6, 3.8, 3.0, 1.4, "Default / charge-off\nborrower stops paying", "#fee2e2")
    box(ax, 7.1, 3.8, 2.6, 1.4, "Cash still received:\nprincipal paid before default\n+ interest + recoveries\n− collection fees", "#dcfce7")
    box(ax, 1.5, 1.5, 7, 1.6,
        "Example from our TEST defaults (averages):\nCash back ≈ $5,687 on a ~$15,684 loan  →  return ≈ −62%\n"
        "Observed LGD ≈ 62%   |   Midterm assumption was 60% (close, but now measured)", "#f8fafc")
    for xy, xytext in [((3.5, 4.5), (3.2, 4.5)), ((7.0, 4.5), (6.7, 4.5)), ((5, 3.1), (5, 3.7))]:
        ax.annotate("", xy=xy, xytext=xytext, arrowprops=dict(arrowstyle="->", lw=2))
    fig.tight_layout()
    fig.savefig(CH / "lgd_explained.png", dpi=160)
    plt.close(fig)


def return_formula_graphic() -> None:
    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.axis("off")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5)
    ax.set_title("Realized return formula (includes prepayments automatically)", fontweight="bold", pad=10)
    ax.text(5, 4.1, "cash received = principal repaid + interest repaid + late fees + recoveries − collection fees",
            ha="center", fontsize=12, bbox=dict(boxstyle="round", facecolor="#ecfeff", edgecolor="#0e7490"))
    ax.text(5, 2.9, "realized return = cash received / loan amount  −  1", ha="center", fontsize=13, fontweight="bold",
            bbox=dict(boxstyle="round", facecolor="#fef9c3", edgecolor="#a16207"))
    ax.text(2.2, 1.4, "Fully paid example\nGet back more than lent\n→ positive return\n(TEST avg ≈ +10%)",
            ha="center", fontsize=10, bbox=dict(boxstyle="round", facecolor="#dcfce7", edgecolor="#166534"))
    ax.text(7.8, 1.4, "Default example\nGet back much less\n→ large negative return\n(TEST avg ≈ −62%)",
            ha="center", fontsize=10, bbox=dict(boxstyle="round", facecolor="#fee2e2", edgecolor="#991b1b"))
    ax.text(5, 0.35,
            "Prepayment: early payoff → less interest in the tape → lower return than full schedule (no invented remaining interest)",
            ha="center", fontsize=9, color="#444")
    fig.tight_layout()
    fig.savefig(CH / "return_formula.png", dpi=160)
    plt.close(fig)


def algorithms_graphic() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6))
    titles = ["Logistic Regression", "Random Forest", "Gradient Boosting"]
    descs = [
        "One weighted score:\nfeatures → linear combo\n→ probability of default.\n\nPros: simple, stable,\ninterpretable weights.\nCons: weak on complex\ninteractions.",
        "Many decision trees\nvote / average.\nEach tree sees a\nrandom subset of data.\n\nPros: nonlinear patterns.\nCons: less precise than\nboosting on this task.",
        "Trees built in sequence.\nEach new tree fixes\nmistakes of earlier ones.\n\nPros: best tabular fit.\nWinner here (buyer version).\nCons: less transparent.",
    ]
    colors = ["#93c5fd", "#86efac", "#2a9d8f"]
    for ax, t, d, c in zip(axes, titles, descs, colors):
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        ax.add_patch(FancyBboxPatch((0.05, 0.05), 0.9, 0.9, boxstyle="round,pad=0.03,rounding_size=0.05",
                                    facecolor=c, edgecolor="#222", alpha=0.35))
        ax.text(0.5, 0.88, t, ha="center", va="top", fontsize=12, fontweight="bold")
        ax.text(0.5, 0.72, d, ha="center", va="top", fontsize=9)
    fig.suptitle("The three ML algorithms we compared", fontweight="bold", y=0.98)
    fig.tight_layout()
    fig.savefig(CH / "ml_algorithms_explained.png", dpi=160)
    plt.close(fig)


def bakeoff_annotated() -> None:
    bake = pd.read_csv(ROOT / "outputs" / "model_bakeoff.csv").sort_values("valid_within_grade_roc_auc")
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ["#2a9d8f" if m == "hgb_buyer" else ("#94a3b8" if m == "grade_only" else "#457b9d") for m in bake.model]
    ax.barh(bake.model, bake.valid_within_grade_roc_auc, color=colors)
    ax.axvline(0.5, color="red", ls="--", lw=1, label="Chance (0.50)")
    ax.set_xlabel("Validation within-grade ROC-AUC (higher = better ranking inside same grade)")
    ax.set_title("Model bakeoff — winner chosen on VALIDATION before looking at test")
    ax.legend(loc="lower right")
    for y, v in enumerate(bake.valid_within_grade_roc_auc):
        ax.text(v + 0.003, y, f"{v:.3f}", va="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(CH / "bakeoff_annotated.png", dpi=160)
    plt.close(fig)


def why_invisible_primes_graphic() -> None:
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")
    ax.set_title("Why can a loan be graded poorly but still repay well?", fontweight="bold", pad=8)
    box(ax, 0.3, 3.6, 3, 1.8, "LendingClub grade\nuses many signals +\nsets a high rate for\nD–G risk buckets", "#fee2e2")
    box(ax, 3.6, 3.6, 3, 1.8, "But some D–G borrowers\nhave low DTI and tiny\nloans vs income\n(easy loans to repay)", "#dcfce7")
    box(ax, 6.9, 3.6, 2.9, 1.8, "Result: high “risky”\ninterest rate, but\ndefault rate closer\nto grade B", "#dbeafe")
    box(ax, 1.2, 0.7, 7.6, 2.2,
        "In our invisible primes vs other D–G (test medians):\n• FICO almost the same (~692 vs ~685) — score does NOT explain it\n"
        "• DTI much lower (~12.6 vs ~20.6)\n• Loan / income much lower (~4% vs ~25%)\n"
        "So the grade overweights “risky bucket” while underweighting low leverage.", "#f8fafc")
    fig.tight_layout()
    fig.savefig(CH / "why_invisible_primes.png", dpi=160)
    plt.close(fig)


def validation_protocol_graphic() -> None:
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 4)
    ax.axis("off")
    ax.set_title("Validation-first protocol (how we avoid picking the threshold on the final exam)", fontweight="bold")
    box(ax, 0.3, 1.3, 3.5, 2, "TRAIN 2014–2015\nFit all models", "#dbeafe")
    box(ax, 4.2, 1.3, 3.5, 2, "VALIDATION H1 2016\nPick winner model\nPick IP threshold", "#fef9c3")
    box(ax, 8.1, 1.3, 3.5, 2, "TEST mid-2016–2018\nReport once\n(frozen rules)", "#dcfce7")
    ax.annotate("", xy=(4.1, 2.3), xytext=(3.9, 2.3), arrowprops=dict(arrowstyle="->", lw=2))
    ax.annotate("", xy=(8.0, 2.3), xytext=(7.8, 2.3), arrowprops=dict(arrowstyle="->", lw=2))
    fig.tight_layout()
    fig.savefig(CH / "validation_protocol.png", dpi=160)
    plt.close(fig)


def profile_comparison() -> None:
    groups = pd.read_csv(ROOT / "outputs" / "invisible_primes_groups.csv")
    ip = groups[groups.group == "Invisible primes"].iloc[0]
    other = groups[groups.group == "Other D-G"].iloc[0]
    fig, axes = plt.subplots(1, 3, figsize=(11, 4))
    for ax, key, label, scale in [
        (axes[0], "median_dti", "Median DTI", 1),
        (axes[1], "median_loan_to_income", "Median loan / income", 100),
        (axes[2], "average_fico", "Average FICO", 1),
    ]:
        vals = [ip[key] * scale, other[key] * scale]
        ax.bar(["Invisible\nprimes", "Other\nD–G"], vals, color=["#2a9d8f", "#94a3b8"])
        ax.set_title(label)
        for i, v in enumerate(vals):
            ax.text(i, v * 1.02, f"{v:.1f}{'%' if scale == 100 else ''}", ha="center")
    fig.suptitle("Invisible primes vs other D–G — what differs?", fontweight="bold")
    fig.tight_layout()
    fig.savefig(CH / "profile_comparison.png", dpi=160)
    plt.close(fig)


def metrics_graphic() -> None:
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.axis("off")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5)
    ax.set_title("Validation metrics we care about", fontweight="bold")
    ax.text(1.7, 3.5, "ROC-AUC\nOverall ranking of\nrisky vs safe loans\n0.5=chance, 1=perfect\nWinner test ≈ 0.70",
            ha="center", va="center", fontsize=10, bbox=dict(boxstyle="round", facecolor="#dbeafe", edgecolor="#1d4ed8"))
    ax.text(5, 3.5, "Within-grade ROC-AUC\nRanking INSIDE same grade\nKey for invisible primes\nWinner valid ≈ 0.618\nGrade-only ≈ 0.545",
            ha="center", va="center", fontsize=10, bbox=dict(boxstyle="round", facecolor="#dcfce7", edgecolor="#166534"))
    ax.text(8.3, 3.5, "PR-AUC\nFocus when defaults\nare uncommon\nWinner valid ≈ 0.43",
            ha="center", va="center", fontsize=10, bbox=dict(boxstyle="round", facecolor="#fef9c3", edgecolor="#a16207"))
    ax.text(5, 1.2,
            "We do NOT optimize accuracy — always predicting “paid” looks accurate when ~20% default, but catches almost nobody.",
            ha="center", fontsize=10, bbox=dict(boxstyle="round", facecolor="#fee2e2", edgecolor="#991b1b"))
    fig.tight_layout()
    fig.savefig(CH / "metrics_explained.png", dpi=160)
    plt.close(fig)


def main() -> None:
    df = pd.read_parquet(ROOT / "data" / "processed" / "analysis_loans.parquet")
    grade_ladder_and_return_split(df)
    lgd_graphic()
    return_formula_graphic()
    algorithms_graphic()
    bakeoff_annotated()
    why_invisible_primes_graphic()
    validation_protocol_graphic()
    profile_comparison()
    metrics_graphic()
    print("Explainer charts written to", CH)


if __name__ == "__main__":
    main()
