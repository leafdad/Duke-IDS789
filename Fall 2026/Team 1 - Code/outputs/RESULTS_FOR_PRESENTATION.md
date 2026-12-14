# Results ready for presentation

Generated from the full LendingClub accepted tape with validation-first protocol.

## Scope answer (feedback)

- **One model:** credit default — histogram gradient boosting, buyer version (`hgb_buyer`).
- **Pricing angle:** evaluation-only realized cash returns on flagged loans — not a second model.

## Missing targets

- Full tape: 2,260,701 loans.
- Dropped unresolved (Current / Late / In Grace / missing): 912,602.
- Analysis set after time filters: 1,117,393 resolved loans (train 598,649 / validation 174,883 / test 343,861).
- Justification: cannot train or evaluate without a final outcome.

## Model bakeoff (validation within-grade ROC-AUC)

| Model | Valid ROC-AUC | Valid within-grade | Test ROC-AUC |
|---|---:|---:|---:|
| **hgb_buyer (winner)** | 0.729 | 0.618 | 0.700 |
| random_forest_buyer | 0.726 | 0.612 | 0.697 |
| hgb_borrower | 0.708 | 0.611 | 0.685 |
| logistic_buyer | 0.722 | 0.606 | 0.693 |
| random_forest_borrower | 0.700 | 0.603 | 0.678 |
| logistic_borrower | 0.697 | 0.598 | 0.674 |
| grade_only baseline | 0.706 | 0.545 | 0.677 |

Winner and invisible-prime threshold chosen on validation; test reported once.

## Invisible primes (test)

Threshold frozen from validation: predicted default ≤ **0.136**.

| Group | Loans | Default rate | Avg interest | Realized return |
|---|---:|---:|---:|---:|
| Prime A–B | 151,103 | 12.5% | 9.4% | −1.4% |
| Grade B | 98,424 | 15.6% | 10.6% | −2.4% |
| **Invisible primes** | **1,699** | **15.6%** | **19.3%** | **−1.2%** |
| Other D–G | 82,121 | 37.5% | 21.6% | −14.0% |
| Grade-only D–G picks | 12,476 | 31.8% | 17.1% | −11.0% |

**Default story:** flagged D–G loans default at the same rate as grade B (15.6%), far below other D–G (37.5%), while paying ~19% interest.

**Investment story:** their realized cash return (−1.2%) matches/beats prime A–B (−1.4%) and is far better than buying D–G blindly (−14.0%). Absolute returns are pulled down because the test set only includes resolved loans (early payoffs + defaults over-represented); emphasize **relative** comparisons.

## Charts

- `outputs/charts/model_bakeoff.png`
- `outputs/charts/default_rates_by_group.png`
- `outputs/charts/realized_returns_by_group.png`

## How to re-run

```bash
python scripts/prep_full_lendingclub.py
python scripts/run_model_bakeoff.py
```
