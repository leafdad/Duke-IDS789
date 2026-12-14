# Technical notes (for presentation)

## Scope

- **One ML product:** credit default model for finding invisible primes.
- **Pricing / investment story:** evaluation-only using real payments and recoveries on the loans we flag. Not a second trained pricing model.

## Missing targets

On the full LendingClub accepted tape we **drop unresolved loans** (Current, Late, In Grace Period, missing status).

- Reason: no known final outcome for supervised training or honest evaluation.
- Kept labels: Fully Paid / Charged Off / Default (including rare credit-policy variants).
- Bias: resolved loans over-represent earlier outcomes, especially 60-month terms.

## Baselines

1. LendingClub sub-grade historical default rate from the training period (seller’s view).
2. Logistic regression on borrower features only.

## Expanded models compared

- Logistic regression
- Random forest
- Histogram gradient boosting

Each is trained in a **borrower-only** version and a **buyer** version (adds sub-grade number and interest rate). Winner is chosen on the validation split using within-grade ROC-AUC and ROC-AUC.

## Time splits

| Split | Issue dates | Use |
|---|---|---|
| Train | 2014-01 to 2015-12 | Fit |
| Validation | 2016-01 to 2016-06 | Choose model + threshold |
| Test | 2016-07 to 2018-12 resolved | Final report once |

## Investment evaluation formula

```
net_received = total_rec_prncp + total_rec_int + total_rec_late_fee + recoveries - collection_recovery_fee
realized_return = net_received / loan_amnt - 1
```

Payment fields are never used as model inputs.
