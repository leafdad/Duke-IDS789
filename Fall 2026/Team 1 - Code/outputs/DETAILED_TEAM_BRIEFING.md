# Invisible Primes — Teammate Write-Up (Get Up to Speed)

This is the **detailed onboarding document** for the team.  
The **slides** (`Invisible_Primes_Draft_Slides.pptx` / `Invisible_Primes_Presentation.pdf`) are the near-presentation-ready talk track.  
This markdown is the deep explanation behind every claim.

**Repo:** https://github.com/gastonrgrant/Invisible_Primes_Project  

**Charts folder:** `outputs/charts/` (all images referenced below live there)

---

## 0. What you should walk away understanding

1. What an “invisible prime” is  
2. Why we built **one default model** (not a separate pricing model)  
3. How we compute default risk, LGD, and realized returns from real cash  
4. Which ML models we tried, how each works, and why boosting won  
5. The test results (defaults + cash)  
6. **Why** poorly graded borrowers can still repay well  
7. What we must not overclaim  

---

## 1. Project motivation (from zero)

### The market intuition

When a bank or platform originates a loan, it assigns:

- a **risk label** (on LendingClub: grade A–G / sub-grade A1–G5)
- a **price of risk** (interest rate)

Those loans can later be held or bought by someone else. If the seller’s label is sometimes wrong, a buyer who can detect that can prefer loans that still pay a **high interest rate** but have **lower true default risk** than the grade implies.

That is the “buy the mislabeled subprime loan” idea.

### What “invisible prime” means here

A borrower who is:

- graded **D–G** (risky on paper), but  
- has model-predicted (and later observed) default risk closer to **grade B / prime-ish** behavior

### Scope decision (midterm feedback)

Instructors pushed us to pick one track and go deep.

| We do | We don’t |
|---|---|
| Train a **credit default** model | Train a second model whose target is price/return |
| Evaluate whether picks look like good investments using **real cash** | Pretend cash evaluation is a full “pricing model” |

Punchline we want: *we flagged low-grade loans as good buys — and payments/recoveries say they were, relative to other D–G.*

---

## 2. Finance concepts (from zero)

### Loan mechanics

- **Principal (`loan_amnt`)**: dollars lent  
- **Interest rate (`int_rate`)**: yearly rate used to set payments  
- **Installment**: monthly payment  
- **Term**: 36 or 60 months typically  
- **Origination / `issue_d`**: when the loan starts — only info known then is fair as model input  

### Grades vs FICO

- **FICO**: credit score  
- **LendingClub grade**: platform risk bucket for the loan  

In this dataset, **grades separate default risk much more than FICO**. Average FICO barely moves from B→G while default rates explode. So “subprime on paper” in this project means **grades D–G**, not “FICO 520 rejects.” Everyone in the accepted tape was already approved (FICO generally ≥ ~660).

![Grade ladder](charts/grade_default_ladder.png)

### Default / charge-off

Borrower stops paying; lender eventually writes the loan off.  
Our target:

- `is_default = 1` → Charged Off / Default  
- `is_default = 0` → Fully Paid  

### Realized return (includes prepayments)

![Return formula](charts/return_formula.png)

```text
cash received = total_rec_prncp + total_rec_int + total_rec_late_fee + recoveries − collection_recovery_fee
realized return = cash received / loan_amnt − 1
```

- If someone **prepays**, interest received is lower than the full schedule. That is already in `total_rec_int`. We do **not** invent remaining scheduled interest.  
- This is a **simple cash multiple** for comparing groups — not a duration-matched IRR/NPV.

### LGD (loss given default) — measured, not assumed

![LGD explained](charts/lgd_explained.png)

- **LGD** = fraction of the loan economically lost when default happens  
- Midterm shortcut: assume 60%  
- Now: use real cash  

On our **test defaults**:

| Quantity | Approx value |
|---|---:|
| Avg return on defaulted loans | ≈ **−62%** |
| Observed LGD | ≈ **62%** |
| Avg `recoveries` / loan amount | ≈ **6.7%** |

So most loss is unpaid principal/interest; post-charge-off recoveries are small.

---

## 3. Data & protocol

### Midterm vs current

| | Midterm course CSVs | Current full tape |
|---|---|---|
| Rows | ~237k train / ~95k test | ~2.26M accepted historically |
| Payments/recoveries | No | Yes |
| Status detail | mostly binary | Fully Paid / Charged Off / Current / Late / … |

Raw file ~1.6GB is gitignored. See `data/SOURCES.md`.

### Missing / unresolved outcomes

We **drop** Current / Late / In Grace / missing (~912,602 loans).

**Why:** no known final label → cannot supervise or honestly evaluate.

**Bias:** resolved-only evaluation overweights early defaults and early payoffs. Absolute average returns look worse than a live book. Always emphasize **relative** comparisons.

### Time splits

![Validation protocol](charts/validation_protocol.png)

| Split | Dates | Use |
|---|---|---|
| Train | 2014–2015 | Fit |
| Validation | H1 2016 | Choose model + IP threshold |
| Test | mid-2016–2018 resolved | Final report once |

This is how we avoid picking the cutoff after seeing the final exam.

### Features

**Allowed (origination):** FICO, DTI, income, revolving util/bal, accounts, public records, bankruptcies, mortgages, emp length, loan amount, loan-to-income, term, credit history length, homeownership, purpose, verification, application type.  
**Buyer versions also get:** sub-grade number + interest rate.  

**Forbidden as predictors (leakage):** payments, recoveries, last payment, last FICO, outstanding principal, hardship/settlement. Those are evaluation-only.

---

## 4. Machine learning — what we tried and how each works

![Algorithms](charts/ml_algorithms_explained.png)

### Logistic regression

- Computes a weighted sum of features, then squashes it into a probability of default.  
- **Strengths:** stable, interpretable coefficients, strong baseline.  
- **Weaknesses:** mostly linear. If risk depends on **combinations** (e.g., grade D *but* tiny loan/income *and* low DTI), logistic underfits.  

### Random forest

- Builds many decision trees on random subsets of data/features; averages their votes.  
- **Strengths:** captures nonlinear interactions; harder to overfit than one deep tree.  
- **Weaknesses:** on this task, usually less precise than boosting for ranking within grade.  

### Histogram gradient boosting (`HistGradientBoosting`)

- Builds trees **sequentially**. Each new tree focuses on examples previous trees got wrong.  
- **Strengths:** usually best on tabular credit data; excellent at interaction patterns.  
- **Weaknesses:** less transparent than logistic; needs careful validation.  

### Two flavors each

- **Borrower-only:** never sees grade/rate  
- **Buyer:** sees borrower features + grade number + interest rate (what a real buyer knows)

### Baselines

1. **Grade-only:** map sub-grade → historical train default rate  
2. **Logistic borrower-only**

---

## 5. Validation metrics & bakeoff results

![Metrics](charts/metrics_explained.png)

| Metric | Meaning |
|---|---|
| ROC-AUC | Overall ranking of risky vs safe (0.5 = chance) |
| Within-grade ROC-AUC | Ranking **inside the same letter grade** — thesis metric |
| PR-AUC | Ranking with rare defaults in mind |
| Accuracy | **Not used** — misleading when defaults are ~15–25% |

![Bakeoff](charts/bakeoff_annotated.png)

**Winner (chosen on validation):** `hgb_buyer`

| | Validation | Test |
|---|---:|---:|
| ROC-AUC | ~0.729 | ~0.700 |
| Within-grade ROC-AUC | ~0.618 | ~0.603 |
| PR-AUC | ~0.430 | ~0.390 |

Grade-only within-grade ≈ **0.545** (barely above chance inside a letter).

### Why these results make sense for these models

1. **Within-grade signal exists** → opportunity for invisible primes is real enough to measure.  
2. **Boosting wins** because the edge is interaction-heavy (risky grade + low leverage). Logistic can’t express that well; forest helps; boosting fits it best.  
3. **Buyer > borrower-only** overall → LendingClub’s grade still has information; the right move is to **condition on it and refine**, not throw it away.  
4. Midterm lesson still holds: a model that mainly rediscovers `int_rate` isn’t “finding invisible primes”; within-grade evaluation is the honest test.

---

## 6. Invisible prime definition

1. Restrict to grades **D–G**  
2. On validation, choose the predicted-default threshold so the flagged D–G loans’ actual default rate lands near 1.15 × grade B’s validation default rate (about 17.8%), among thresholds that flag at least 300 loans  
3. Freeze threshold (~**0.136**)  
4. Apply once on test  

---

## 7. Results — defaults

![Default rates](charts/default_rates_by_group.png)

| Group | Loans | Default rate | Avg interest |
|---|---:|---:|---:|
| Prime A–B | 151,103 | 12.5% | 9.4% |
| Grade B | 98,424 | 15.6% | 10.6% |
| **Invisible primes** | **1,699** | **15.6%** | **19.3%** |
| Other D–G | 82,121 | 37.5% | 21.6% |

**Plain English:** 100 other D–G loans → ~38 defaults. 100 invisible primes → ~16 defaults (like grade B), while paying ~19% interest.  
**Niche:** ~2% of D–G — not “most subprime is secretly fine.”

---

## 8. WHY are they rated poorly but default much less?

This is the conceptual heart of the project.

![Why IP](charts/why_invisible_primes.png)

![Profile comparison](charts/profile_comparison.png)

### What does *not* explain it

- **FICO is almost the same** as other D–G (~692 vs ~685). They are not “secret high-score borrowers.”

### What does explain it

| Trait | Invisible primes | Other D–G |
|---|---:|---:|
| Median DTI | ~12.6 | ~20.6 |
| Median loan / income | ~4% | ~25% |
| Avg interest | ~19.3% | ~21.6% |

**Story:**

1. LendingClub still places them in a **D–G risk bucket** (and prices a high rate). That bucket is influenced by many underwriting signals and marketplace pricing rules — not only “can this person repay this specific small loan?”  
2. These borrowers take on **much less leverage**: lower debt burden and tiny loan size relative to income.  
3. A small, affordable loan is mechanically easier to repay even if the borrower sits in a “risky” grade.  
4. The model detects that combination (especially once grade/rate are visible and can be refined). Logistic alone is weaker at this; boosting thrives on it.  

So they are “rated poorly” because of **grade/pricing buckets**, and they “default less” because of **low leverage / easy loan size** — not because they magically have elite FICO.

**Caveat for teammates:** part of the effect may be the loan, not the person. A matched loan-size analysis is future work.

---

## 9. Results — investment evaluation (not a pricing model)

![Returns](charts/realized_returns_by_group.png)

| Group | Avg realized return |
|---|---:|
| Invisible primes | **−1.2%** |
| Prime A–B | −1.4% |
| Grade B | −2.4% |
| Other D–G | −14.0% |

**Relative claim (lead with this):** flagged loans ≈ prime on cash; vastly better than buying D–G blindly.

### Why absolute returns are often negative

![Why negative](charts/why_returns_negative.png)

| Outcome | Share of test | Avg return |
|---|---:|---:|
| Fully paid | ~78% | +10% |
| Defaulted | ~22% | −62% |

Defaults are expensive; prepays cap upside; resolved-only sampling excludes many still-current loans. So averages can sit slightly below zero even for relatively excellent subgroups.

---

## 10. Limitations & anti-overclaim list

1. Resolved-only bias on absolute returns  
2. One macro window (2016–2018)  
3. Small selected set (~1.7k)  
4. Loan-size confound  
5. No rejected applicants  
6. Simple cash multiple ≠ full IRR  
7. Fairness concerns for production lending  
8. Threshold is a modeling choice  

| Don’t say | Do say |
|---|---|
| Bad-credit people are secretly prime | Among approved D–G, a subset defaults like grade B |
| We built a pricing model | We evaluate default-model picks with realized cash |
| −1.2% proves live losses | Absolute levels biased; relative gap vs other D–G is large |
| Only boosting is valid | Three families compared; boosting buyer won on validation |

---

## 11. Repo map & reproduce

| Path | Role |
|---|---|
| `01_*` / `02_*` | Midterm / earlier notebooks |
| `03_*.ipynb` + `scripts/prep_full_lendingclub.py` | Full-tape prep |
| `04_*.ipynb` + `scripts/run_model_bakeoff.py` | Bakeoff + IP + cash eval |
| `scripts/build_presentation.py` | Rebuild slides/PDF |
| `outputs/` | Charts, tables, slides, this write-up |
| `docs/TECHNICAL_NOTES.md` | Short technical notes |

```bash
# after placing accepted_2007_to_2018Q4.csv in data/raw/
python scripts/prep_full_lendingclub.py
python scripts/run_model_bakeoff.py
python scripts/build_presentation.py
```

---

## 12. Bottom line

We built a **credit default model** that finds LendingClub **D–G** loans behaving like **grade B** on defaults (15.6%) while paying **~19%** interest, versus **37.5%** defaults for other D–G. Using **actual payments, prepayments, and recoveries**, their cash outcomes are close to prime A–B and far better than buying D–G blindly. They look poorly graded because of **risk buckets/pricing**, but repay better largely because of **low leverage** (not higher FICO). Absolute returns are pulled down by resolved-only evaluation — emphasize **relative** results. Pricing usefulness is **evaluation-only**.
