# Invisible Primes

**Finding creditworthy borrowers who are hidden inside subprime LendingClub loan grades, and checking whether those loans were actually good investments.**

Invisible Primes is a machine learning project built on public LendingClub personal-loan data. It asks a simple question with a practical edge: when a lender labels a loan as risky and charges a high interest rate for it, is the label sometimes wrong? If it is, a buyer who can spot the mistake could hold loans that pay a risky borrower's interest rate while carrying much less default risk than the label implies.

We train a credit default model, use it to flag loans graded D through G that look safer than their grade suggests, and then test those flags on later loans the model never saw, using the real cash that came back, including early payoffs and recoveries after default.

![Default rates by group](outputs/charts/default_rates_by_group.png)

---

## Contents

1. [Headline results](#1-headline-results)
2. [Motivation](#2-motivation)
3. [Key concepts for newcomers](#3-key-concepts-for-newcomers)
4. [Research questions and scope](#4-research-questions-and-scope)
5. [The data](#5-the-data)
6. [Methodology](#6-methodology)
7. [Results in detail](#7-results-in-detail)
8. [Why do invisible primes exist?](#8-why-do-invisible-primes-exist)
9. [Limitations and honest caveats](#9-limitations-and-honest-caveats)
10. [Potential uses and stakeholders](#10-potential-uses-and-stakeholders)
11. [Repository guide, file by file](#11-repository-guide-file-by-file)
12. [How to reproduce everything](#12-how-to-reproduce-everything)
13. [Future work](#13-future-work)
14. [Notes on data, licensing, and responsible use](#14-notes-on-data-licensing-and-responsible-use)

---

## 1. Headline results

All numbers below come from the **test set**: resolved loans issued between July 2016 and December 2018. The model, the winning algorithm, and the invisible-prime cutoff were all chosen on earlier data and frozen before the test set was scored.

| Group | Loans | Actual default rate | Average interest rate | Average realized return |
|---|---:|---:|---:|---:|
| Prime on paper (grades A and B) | 151,103 | 12.5% | 9.4% | −1.4% |
| Grade B | 98,424 | 15.6% | 10.6% | −2.4% |
| **Invisible primes** (grades D–G, flagged by the model) | **1,699** | **15.6%** | **19.3%** | **−1.2%** |
| All other D–G loans | 82,121 | 37.5% | 21.6% | −14.0% |

In words:

- The model found 1,699 loans that LendingClub graded D, E, F, or G but that defaulted at the same rate as grade B loans, 15.6%, while still paying about 19.3% interest. That is nearly double the 10.6% that grade B borrowers paid.
- The remaining 82,121 D through G loans defaulted 37.5% of the time, more than twice as often.
- Using actual cash flows, the flagged loans lost about 1.2% on average, which is close to prime (A and B) loans and far better than the roughly 14% average loss on the other D through G loans.
- Absolute returns are negative across the board because of how the test sample is built (explained in [Section 7.5](#75-why-the-average-returns-are-negative) and [Section 9](#9-limitations-and-honest-caveats)). The comparison between groups is the meaningful part, not the absolute level.
- The invisible primes are a niche. They are about 2% of all D through G loans in the test period, not evidence that most subprime lending is mispriced.

---

## 2. Motivation

### The bank-buying analogy

Banks and other lenders routinely buy loans from one another. The seller has already assigned each loan a risk label and a price. If the seller labels a borrower "subprime," the loan is cheap to buy relative to its face value because the market assumes it is risky. A buyer who has a better way of judging that borrower can come out ahead. They pay a subprime price for a borrower who, in reality, behaves more like a prime one.

This project reproduces that situation with public data:

- **LendingClub plays the seller.** Its grade (A through G, with sub-grades A1 through G5) is the seller's opinion of the borrower's risk, and its interest rate is the price of that risk.
- **We play the buyer.** We build our own estimate of each borrower's real chance of default and compare it with the seller's opinion.
- **The opportunity is the gap.** A loan that the seller grades D but that we estimate to be about as safe as grade B is attractive, because it still carries a D-grade interest rate.

### Why this is more than a modeling exercise

Credit pricing mistakes cost real money on both sides. A borrower who is overcharged pays more than they should. An investor who cannot tell a safe loan from a risky one in the same grade cannot price either properly. Understanding where grades overstate risk is relevant to lenders, loan buyers, risk managers, and regulators, and [Section 10](#10-potential-uses-and-stakeholders) walks through each of those audiences.

### What this project is not claiming

It is easy to over-read the idea, so it is worth being direct about the limits. The data contains only loans that LendingClub already approved, and nearly every borrower has a FICO score of 660 or higher. We are not showing that people with truly poor credit are secretly safe, and we cannot say anything about applicants who were turned down. The finding is narrower: among approved loans that were graded as risky, a subset is considerably safer than its grade implies.

---

## 3. Key concepts for newcomers

This section assumes no background in lending or machine learning. If you already know the terms, skip ahead.

**Principal, interest, and term.** The principal is the amount borrowed. Interest is the extra amount the borrower pays for the privilege, and the interest rate is how that extra amount is calculated. The term is how many months the borrower has to repay, which is 36 or 60 months in this data. The installment is the monthly payment.

**LendingClub grade and sub-grade.** LendingClub assigns every loan a letter grade from A (safest) to G (riskiest), and a number from 1 to 5 within each letter, so the full scale runs from A1 to G5. Riskier grades get higher interest rates. In this project, **"prime on paper" means grades A and B** and **"subprime on paper" means grades D through G**. Grade C is the middle ground and is kept out of both labels.

**FICO score.** A number summarizing a person's credit history, where higher usually means safer. In this dataset, FICO scores average only slightly lower in grade G than in grade B, while default rates are many times higher. LendingClub's grade clearly uses information beyond FICO, which is why we define "risky on paper" by grade and not by score.

**Default and charge-off.** A borrower defaults when they stop paying. After enough missed payments the lender writes the loan off, called a charge-off. In this project a loan counts as a default if its final status is Charged Off or Default, and as repaid if it is Fully Paid.

**Recovery and loss given default.** After a charge-off, the lender can sometimes collect a little money through collections. Loss given default, usually shortened to LGD, is the share of the loan that is ultimately lost when a default happens. If you lend $10,000 and ultimately collect $3,800, your LGD is 62%.

**Prepayment.** A borrower pays the loan off early, perhaps by refinancing. The lender gets the principal back sooner but collects less interest than the original schedule promised.

**Realized return.** A simple measure of how a loan actually turned out: cash that came back divided by the amount lent, minus one. If you lend $10,000 and receive $11,000 in total, the realized return is +10%. If you receive $8,800, it is −12%.

**Supervised classification.** A machine learning setup in which a model studies many past examples with known answers, here loans labeled "defaulted" or "repaid," and learns which patterns predict the answer for a new example. The model outputs a probability of default between 0 and 1.

**Out-of-time validation.** Instead of shuffling the data randomly, we split it by date. The model learns from older loans and is judged on newer ones. This mirrors how a real buyer would use the model, since they can only learn from the past, and it avoids letting information about the future leak into training.

---

## 4. Research questions and scope

We try to answer three connected questions.

1. **Default question.** Among loans graded D through G, can we identify a subset whose actual default rate is close to grade B?
2. **Investment question.** For that subset, using the cash that actually came back, were these loans better investments than the rest of D through G, and how do they compare with prime loans?
3. **Method question.** Can a model rank loans inside the same letter grade better than the grade alone? This matters because if everyone in a grade is genuinely alike, there is nothing to find.

### Scope decision: one model, not two

We chose one modeling track and went deep, rather than building both a default model and a separate pricing model. We chose the default model. The investment and pricing angle is kept as an **evaluation** of that model's picks, using real payments and recoveries. We do not train a second model whose target is price or expected return.

This keeps the project coherent while preserving what makes it interesting from a business standpoint: the claim that loans the model likes, despite their low grade, really did pay off.

### Other design decisions

| Question | What we did |
|---|---|
| How are missing outcomes handled? | Loans without a final outcome are dropped, with the reasoning and its bias documented in [Section 6.2](#62-outcomes-and-missing-targets). |
| Which baselines are used? | Two baselines: LendingClub's grade-based historical default rate, and logistic regression on borrower information alone. |
| Why more than one algorithm? | We compare logistic regression, random forest, and gradient boosting, and select the winner on validation data. |

---

## 5. The data

### 5.1 Two datasets

The repository holds the original course files and the full LendingClub tape. The final analysis uses the full tape.

| | Course files | Full LendingClub tape |
|---|---|---|
| Location | `22121477/train_lending_club.csv`, `22121477/test_lending_club.csv` | `data/raw/accepted_2007_to_2018Q4.csv` (not in Git) |
| Size | about 237,000 train and 95,000 test loans | about 2.26 million accepted loans |
| Outcome | a simple 0/1 `loan_status` | detailed statuses such as Fully Paid, Charged Off, Current, Late |
| Payment and recovery detail | none | yes |
| Used by | notebooks `01_*` and `02_*` | notebooks `03_*` and `04_*` and everything in `scripts/` |

The full tape is what lets us measure real returns, including prepayments and recoveries, instead of assuming them.

### 5.2 Where to get the full tape

The file is about 1.6 GB, so it is not stored in this repository (it is listed in `.gitignore`). Download it from either source:

- **Hugging Face mirror (what we used, no login needed):** <https://huggingface.co/datasets/codesignal/lending-club-loan-accepted>
- **Direct download:** <https://huggingface.co/datasets/codesignal/lending-club-loan-accepted/resolve/main/accepted_2007_to_2018Q4.csv>
- **Original Kaggle card:** <https://www.kaggle.com/datasets/wordsforthewise/lending-club>

Save it as `data/raw/accepted_2007_to_2018Q4.csv`. The file has about 2,260,701 rows and 151 columns, and the data is released as CC0 (public domain). More detail is in [`data/SOURCES.md`](data/SOURCES.md).

### 5.3 What is in each loan record

We load 36 of the 151 columns. They fall into four groups.

- **Borrower information known at the time the loan was issued:** FICO range, debt-to-income ratio (DTI), annual income, revolving credit balance and utilization, number of open and total accounts, public records and bankruptcies, mortgage accounts, employment length, home ownership, and when the borrower's credit history began.
- **Loan terms:** amount, term (36 or 60 months), purpose, application type, and verification status.
- **LendingClub's own judgment:** grade, sub-grade, and interest rate.
- **What happened afterward:** final loan status, total principal and interest received, late fees, post-charge-off recoveries, collection fees, and last-payment details.

The last group is deliberately kept apart from the model's inputs. See [Section 6.4](#64-features-and-leakage-rules).

### 5.4 How the full tape shrinks to the analysis set

| Step | Loans |
|---|---:|
| Full accepted tape | 2,260,701 |
| Loans with a known final outcome (Fully Paid, Charged Off, Default) | 1,348,099 |
| Loans still Current, Late, In Grace Period, or missing a status (dropped) | 912,602 |
| Resolved loans issued 2014 through 2018, used in the analysis | 1,117,393 |
| of which training set (2014 to 2015) | 598,649 |
| of which validation set (January to June 2016) | 174,883 |
| of which test set (July 2016 to 2018) | 343,861 |

The gap between 1,348,099 and 1,117,393 consists of resolved loans issued before 2014, which fall outside the time windows we use.

Default rates differ across the three periods, and that is worth knowing when you read the results.

| Period | Resolved loans | Default rate |
|---|---:|---:|
| Train (2014 to 2015) | 598,649 | 19.5% |
| Validation (H1 2016) | 174,883 | 22.2% |
| Test (July 2016 to 2018) | 343,861 | 22.6% |

### 5.5 The grade ladder

Default risk climbs steeply from grade A to grade G in the training period, and interest rates climb with it. This is why grade is such a strong baseline, and also why grades D through G are what we call risky on paper.

![Default rate by grade](outputs/charts/grade_default_ladder.png)

On the test set, the same pattern holds, and so do the average cash outcomes.

| Grade | Test loans | Default rate | Average interest rate | Average realized return |
|---|---:|---:|---:|---:|
| A | 52,679 | 6.7% | 7.1% | +0.4% |
| B | 98,424 | 15.6% | 10.6% | −2.4% |
| C | 108,938 | 25.3% | 14.2% | −7.2% |
| D | 53,293 | 33.4% | 18.9% | −11.9% |
| E | 20,457 | 40.3% | 24.6% | −14.9% |
| F | 7,022 | 48.9% | 28.9% | −20.1% |
| G | 3,048 | 51.9% | 30.6% | −24.1% |

---

## 6. Methodology

The pipeline has four stages: prepare the data, compare models, define and flag invisible primes, and evaluate the flagged loans with real cash. Each stage lives in a script in `scripts/`.

### 6.1 The overall flow

```mermaid
flowchart LR
    raw["Full LendingClub tape<br/>2.26M loans, 151 columns"] --> filter["Keep loans with a final outcome<br/>Fully Paid or Charged Off"]
    filter --> split["Split by issue date<br/>train, validation, test"]
    split --> models["Train and compare models<br/>logistic, random forest, boosting"]
    models --> pick["Pick winner and cutoff<br/>on validation only"]
    pick --> flag["Flag D-G loans below cutoff<br/>on the test set"]
    flag --> defaults["Check actual default rates"]
    flag --> cash["Check realized cash returns"]
```

### 6.2 Outcomes and missing targets

Many loans in the full tape have not finished: they are Current, Late, In Grace Period, or have no status recorded. We drop all of them (912,602 loans) and keep only loans that ended as Fully Paid or as Charged Off or Default, including the two rare credit-policy variants of those labels.

We drop them for two reasons. A supervised model cannot learn from a loan whose answer is unknown, and a fair evaluation of cash returns requires a finished cash path.

This choice has a cost that we state openly. Loans that are still being paid on schedule are excluded, so the remaining sample over-represents loans that ended early, either by defaulting or by being paid off ahead of schedule. This pushes the average realized returns downward. We come back to this in [Section 9](#9-limitations-and-honest-caveats).

### 6.3 Time splits

![Validation protocol](outputs/charts/validation_protocol.png)

We split by the loan's issue date and never shuffle.

| Split | Issue dates | Purpose |
|---|---|---|
| Train | January 2014 to December 2015 | Fit every model |
| Validation | January to June 2016 | Choose the winning model and the invisible-prime cutoff |
| Test | July 2016 to December 2018 (resolved loans only) | Report final results once, with everything frozen |

The reason for a separate validation period is to choose the model and cutoff without looking at the final test period, so the test results are a clean check.

### 6.4 Features and leakage rules

**Inputs the model may use** are things a buyer could know at the moment the loan is issued:

- Borrower: FICO, DTI, annual income, revolving balance and utilization, total and open accounts, public records, bankruptcies, mortgage accounts, employment length, and length of credit history.
- Loan: loan amount, loan amount relative to income, term, home ownership, purpose, verification status, and application type.

**The "buyer" version of each model** also sees LendingClub's own judgment: the sub-grade as a number from 1 (A1) to 35 (G5), and the interest rate. A real buyer would see both, so these models represent what a realistic buyer could do.

**Inputs the model may never use** are anything that happens after the loan starts, because it would let the model peek at the answer. That includes total payments received, principal and interest received, late fees, recoveries, collection fees, and the last payment date and amount. Location (`addr_state`) is loaded but deliberately left out of the models. These fields are used only after predictions are made, to measure how the flagged loans actually performed.

### 6.5 The algorithms we compared

![The three algorithms](outputs/charts/ml_algorithms_explained.png)

**Logistic regression.** The simplest of the three. It assigns each input a weight, adds up the weighted values into one score, and converts the score into a probability of default. It is stable and easy to explain, since each weight says how much that input pushes risk up or down. Its weakness is that it treats inputs mostly independently, so it struggles when risk depends on combinations, for example a loan that is risky because it has a high grade bucket and low income and a large balance at the same time.

**Random forest.** Builds a large number of decision trees, each trained on a random portion of the data, and averages their answers. A single decision tree asks a series of yes-or-no questions about a loan ("is DTI under 15? is the loan under 10% of income?") and ends at a probability. Averaging many such trees smooths out the quirks of any one tree. Forests capture nonlinear patterns and interactions well, and they are hard to overfit, but they typically rank loans less precisely than boosting on tabular data like this.

**Histogram gradient boosting.** Also built from decision trees, but sequentially instead of independently. The first tree makes a rough prediction, the second tree is trained to correct the first tree's mistakes, the third corrects what is still wrong, and so on, for hundreds of rounds. This relentless focus on the hard cases tends to give the best accuracy on tabular data. The tradeoff is that the final model is harder to interpret than logistic regression.

We trained each algorithm twice: a **borrower-only** version that never sees grade or interest rate, and a **buyer** version that does. Including both lets us measure how much of the signal is LendingClub's own judgment and how much is information the grade is missing.

Key settings are in [`scripts/run_model_bakeoff.py`](scripts/run_model_bakeoff.py): logistic regression with class balancing, a random forest of 120 trees with depth capped at 12 and a 50% sample per tree, and gradient boosting with a 0.05 learning rate and 400 rounds.

**Two baselines for comparison:**

1. **Grade only.** Each loan's risk is simply the historical training-period default rate of its sub-grade. This is the seller's view of risk.
2. **Logistic regression on borrower features only.** The simplest machine learning approach, and a step up from the course-file baseline in notebook `01_baseline_model.ipynb`.

### 6.6 How we score the models

![Metrics](outputs/charts/metrics_explained.png)

- **ROC-AUC** measures how well a model ranks risky loans above safer ones overall. A score of 0.5 is no better than a coin flip and 1.0 is perfect.
- **PR-AUC** is similar but pays more attention to how well the model finds the defaults when they are the less common outcome.
- **Within-grade ROC-AUC** is the most important metric for this project. We compute ROC-AUC separately inside each letter grade and take a simple average across the grades. It answers the question that matters for our thesis: among loans that LendingClub gave the same grade, can the model still tell which will default? If this number were near 0.5, same-grade loans would be indistinguishable and there would be nothing to buy cheaply.
- **Accuracy is deliberately not used.** Roughly 20% of loans default, so a model that predicts "repaid" for everything would score about 80% accuracy while catching no defaults at all.

The winning model is chosen on the **validation** period by within-grade ROC-AUC, using overall ROC-AUC to break ties.

### 6.7 How an invisible prime is defined

A loan is flagged as an invisible prime if both of these are true:

1. LendingClub graded it D, E, F, or G.
2. The winning model's predicted probability of default is at or below a cutoff.

The cutoff is chosen on the validation period. Among D through G loans in validation, we search for the cutoff whose flagged loans have an actual default rate closest to 1.15 times grade B's validation default rate (about 17.8%, since grade B's validation rate was 15.4%), requiring at least 300 flagged loans. That produced a cutoff of about **0.136**, meaning the model puts the flagged loans' chance of default at about 13.6% or lower. The cutoff is then frozen and applied once to the test set.

The 15% allowance above grade B is a judgment call, not a law of nature. A tighter target gives a smaller, safer group, and a looser one gives a larger group with more defaults.

### 6.8 How realized return and loss given default are calculated

![Return formula](outputs/charts/return_formula.png)

For every resolved loan in the analysis set, we compute the cash that actually came back:

```text
cash received = principal repaid + interest repaid + late fees + recoveries - collection fees
realized return = cash received / loan amount - 1
```

Three points about this calculation are worth understanding.

- **Prepayments are included automatically.** If a borrower pays early, the interest recorded is smaller than the full schedule would have produced, and we do not invent the missing interest. Only money that was actually received counts.
- **Loss given default is measured, not assumed.** A common simplification assumes that a default loses 60% of the loan. With the full tape we read the loss directly from the cash.
- **It is a simple cash multiple, not an annualized return.** It is well suited to comparing groups of loans but it does not account for the timing of payments the way a bank's internal rate of return would.

![LGD explained](outputs/charts/lgd_explained.png)

On test-set defaults, the average realized return is about **−62%**, so observed loss given default is roughly **62%**, close to the 60% we had assumed. Post-charge-off recoveries on their own average only about **6.7%** of the loan amount. In other words, most of the loss comes from principal and interest that were never paid in the first place, not from weak collections afterward.

---

## 7. Results in detail

### 7.1 Model comparison

![Bakeoff](outputs/charts/bakeoff_annotated.png)

All seven approaches, ordered by validation within-grade ROC-AUC (the selection metric):

| Model | Sees grade and rate? | Validation ROC-AUC | Validation within-grade | Test ROC-AUC | Test within-grade |
|---|---|---:|---:|---:|---:|
| **Gradient boosting (buyer), winner** | Yes | **0.729** | **0.618** | 0.700 | 0.603 |
| Random forest (buyer) | Yes | 0.726 | 0.612 | 0.697 | 0.602 |
| Gradient boosting (borrower only) | No | 0.708 | 0.611 | 0.685 | 0.607 |
| Logistic regression (buyer) | Yes | 0.722 | 0.606 | 0.693 | 0.596 |
| Random forest (borrower only) | No | 0.700 | 0.603 | 0.678 | 0.598 |
| Logistic regression (borrower only) | No | 0.697 | 0.598 | 0.674 | 0.592 |
| Grade only (baseline) | n/a | 0.706 | 0.545 | 0.677 | 0.535 |

What the comparison shows:

- **There is signal inside grades.** The grade-only baseline barely ranks loans inside a letter grade, with a within-grade score of 0.545 on validation and 0.535 on test. Every machine learning model does noticeably better, reaching 0.59 to 0.62. This is the necessary condition for the whole project.
- **The winner beats the grade at the overall level too, but modestly.** On test, the winning model's overall ROC-AUC is 0.700 against 0.677 for the grade alone.
- **Models that see the grade beat models that ignore it.** On validation, every buyer model has a higher overall ROC-AUC than its borrower-only counterpart. The seller's grade still carries useful information, so the best strategy is to refine it, not discard it.
- **The top models are close.** The gap between the winner and the next two models is a few thousandths to a hundredth on within-grade ROC-AUC, and on the test set the borrower-only boosting model actually edges out the winner on that metric (0.607 versus 0.603). The winner was selected by the validation rule we fixed in advance, and the numbers do not support a claim that boosting is decisively better than the alternatives.

### 7.2 Why gradient boosting came out on top

The invisible-prime pattern is mostly an interaction effect. A loan is a good candidate when it sits in a risky grade bucket and the borrower has low debt-to-income and a small loan relative to income, all at once. Logistic regression handles combinations like that poorly, which is consistent with its lower within-grade score. A random forest can represent those combinations and gets close, but boosting's step-by-step correction of its own mistakes is particularly well suited to the hard cases that distinguish same-grade loans from one another. We offer this as the most plausible explanation, not a proven one, since we have not run ablations that isolate it.

### 7.3 Default results

![Default rates by group](outputs/charts/default_rates_by_group.png)

| Group | Loans | Default rate | Average interest rate | Average FICO | Median DTI | Median loan / income |
|---|---:|---:|---:|---:|---:|---:|
| Prime A and B | 151,103 | 12.5% | 9.4% | 713 | 15.8 | 15.1% |
| Grade B | 98,424 | 15.6% | 10.6% | 701 | 16.5 | 16.0% |
| **Invisible primes** | **1,699** | **15.6%** | **19.3%** | **692** | **12.6** | **4.0%** |
| Other D through G | 82,121 | 37.5% | 21.6% | 685 | 20.6 | 25.0% |
| All D through G | 83,820 | 37.1% | 21.5% | 685 | 20.4 | 24.6% |
| D through G picked by grade alone (same count, lowest-risk sub-grades) | 12,476 | 31.8% | 17.1% | 687 | 19.6 | 22.1% |

A simple way to picture it: out of every 100 ordinary D through G loans, about 38 defaulted. Out of every 100 invisible primes, about 16 did, the same as grade B, while the interest rate stayed near 19%.

The last row shows what happens if you try to be selective using only the grade, by taking the lowest-risk D through G sub-grades. Those loans still default 31.8% of the time, so the model finds something that simply picking better sub-grades does not.

### 7.4 Investment results using real cash

![Realized returns](outputs/charts/realized_returns_by_group.png)

| Group | Average realized return |
|---|---:|
| Grade A | +0.4% |
| **Invisible primes** | **−1.2%** |
| Prime A and B | −1.4% |
| Grade B | −2.4% |
| Grade C | −7.2% |
| D through G picked by grade alone | −11.0% |
| All D through G | −13.8% |
| Other D through G | −14.0% |

The invisible primes land between grade A and grade B, even though their stated grade is D through G. They return about 13 percentage points more than the other D through G loans. That is the investment check: the loans the model liked despite their low grade turned out to be far better than the rest of that grade bucket.

One caution on precision. The difference between the invisible primes (−1.2%) and the combined A and B group (−1.4%) is small and the invisible-prime group has only 1,699 loans. We have not computed confidence intervals, so that particular gap should not be read as meaningful. The gap to the other D through G loans is large enough that it is not in question.

### 7.5 Why the average returns are negative

A negative average return sounds alarming, so it deserves an explanation.

![Why returns are negative](outputs/charts/why_returns_negative.png)

On the test set, fully paid loans (about 78%) averaged roughly **+10%**, and defaulted loans (about 22%) averaged roughly **−62%**. Blending those two (0.78 × 10% plus 0.22 × −62%) gives an overall average of about −6%. Even though most loans are repaid, the losses on defaults are large enough to pull the average below zero.

Two features of our sample push the averages lower than they would be for a real portfolio.

1. **Early payoffs shrink the upside.** Many borrowers pay off early, so fully paid loans earn about 10% instead of the full scheduled interest.
2. **Only finished loans are included.** Because Current loans are dropped, the test set over-represents loans that ended early, including early defaults and early payoffs. Loans quietly paying on schedule are absent.

For both reasons, please read the returns as a comparison between groups under identical conditions, not as the return an investor would have earned.

---

## 8. Why do invisible primes exist?

This is the central question behind the project: why would a loan be rated poorly yet default so much less than its rating implies?

![Why invisible primes exist](outputs/charts/why_invisible_primes.png)

![Profile comparison](outputs/charts/profile_comparison.png)

### What does not explain it

**Credit score.** The invisible primes have an average FICO of about 692, against about 685 for other D through G borrowers. That difference is small. They are not hidden high-score borrowers.

### What does explain it

| Trait | Invisible primes | Other D through G |
|---|---:|---:|
| Median debt-to-income ratio | 12.6 | 20.6 |
| Median loan amount relative to income | 4.0% | 25.0% |
| Average FICO | 692 | 685 |

The flagged borrowers carry much less debt relative to their earnings, and they borrowed a much smaller amount relative to their income. A small loan against a healthy income is simply easier to repay than a large one, regardless of which grade bucket the loan landed in.

### Our interpretation

LendingClub's grade and interest rate come from a broad underwriting and pricing process. A loan can end up in a D through G bucket for reasons that apply to the bucket as a whole, and the resulting interest rate is high for everyone in it. The model, which can see how low the borrower's leverage is, recognizes that the particular loan is a comfortable one. So the grade says "risky," while the borrower's real circumstances say "easy to repay."

This is an explanation consistent with the evidence, not a proven cause. In particular, part of what looks like borrower quality may simply be the effect of a small loan, and a matched comparison of borrowers taking similar loan sizes would help separate the two (see [Future work](#13-future-work)).

---

## 9. Limitations and honest caveats

We would rather you hear these from us than discover them.

1. **Resolved-only evaluation biases absolute returns downward.** Dropping unfinished loans over-represents early defaults and early payoffs, so average returns look worse than a live portfolio. Compare groups, not absolute levels.
2. **One economic window.** The test period, 2016 to 2018, was a fairly healthy stretch for credit. Nothing here shows how the pattern would behave in a recession.
3. **A small selected group.** The 1,699 invisible primes are about 2% of D through G loans. This is a niche, not proof that the subprime bucket is broadly mispriced.
4. **Loan size may be doing part of the work.** The flagged loans are small compared with income. Some of their safety may come from the loan, not from hidden borrower quality. We have not yet run a matched loan-size comparison.
5. **No rejected applicants.** The data only includes loans LendingClub approved, with FICO scores mostly 660 and up. We cannot extend any conclusion to people who were declined or who have poor credit.
6. **Modest model lift, no statistical tests.** Within-grade ROC-AUC of about 0.60 to 0.62 is a real improvement over the grade's 0.54, but it is not dramatic. The top models are close together, and we did not compute confidence intervals or significance tests for any gap.
7. **A simple return measure.** Realized return is a total-cash multiple. It does not discount for timing or annualize, and it should not be compared with a bank's reported returns.
8. **The cutoff is a judgment call.** Allowing the flagged group to default at about 1.15 times grade B's rate is a modeling choice, and different choices give different group sizes and default rates.
9. **Fairness is unexamined.** The model uses features such as home ownership, loan purpose, employment length, and income. Variables like these can act as proxies for protected characteristics, and we have not tested for that. Any real lending use would need a fairness review.
10. **Predicted probabilities are for ranking.** We have not calibrated the model, so a predicted 13.6% should not be read as a precise probability of default. It is better understood as a position in a ranking.

### Things we ask teammates not to say

| Please avoid | Say this instead |
|---|---|
| "People with bad credit are secretly prime." | "Among approved loans graded D through G, a subset defaults at roughly grade B levels." |
| "We built a pricing model." | "We evaluated a default model's picks using realized cash returns." |
| "The −1.2% return means this strategy loses money." | "Absolute returns are biased by the resolved-only sample. The gap versus other D through G loans is the finding." |
| "Gradient boosting is the best algorithm." | "We compared three families, and boosting with grade and rate won on validation by a small margin." |

---

## 10. Potential uses and stakeholders

The project is a research prototype, not a production system, but the idea it demonstrates has several natural audiences. For each, we note both the opportunity and the caution.

### Loan investors and portfolio buyers

Banks, funds, and individual investors who buy loans or loan pools, including on secondary markets, could use a model like this to screen purchases, favoring loans that look safer than their grade suggests. *Caution:* the edge we measured is small in scale, comes from one period, and would likely shrink once many buyers pursue it. Prices adjust.

### Marketplace lenders and originators

A platform like LendingClub could use the same analysis to audit its own grading, looking for segments where grades systematically overstate risk. That could lead to more accurate pricing, fewer lost borrowers, and better loan performance. *Caution:* changing a grading policy affects many borrowers and needs careful testing.

### Credit risk and model risk teams

Risk teams could use the within-grade evaluation as a template for testing whether a grading scheme leaves useful information unused, and the validation-first protocol as an example of keeping model selection separate from final testing.

### Borrowers

If grades overcharge low-leverage borrowers, then better pricing could translate into lower rates for people who are being asked to pay more than their real risk warrants. *Caution:* this is a possible benefit, not something this project delivers. It only becomes real if a lender acts on it.

### Regulators and consumer advocates

Fair lending and model governance regulators care about both sides of this work. A model that finds overpriced borrowers is promising, but one that relies on proxies for protected characteristics is a concern. The fairness caveat in [Section 9](#9-limitations-and-honest-caveats) matters most for this audience.

### Students, researchers, and instructors

The repository doubles as a worked example of out-of-time validation, avoiding leakage, comparing models honestly, and turning a statistical result into a business question. The data is public, and the pipeline is fully scripted.

### A note on responsible use

Nothing here is investment advice or lending policy. The results describe one historical dataset and one test window.

---

## 11. Repository guide, file by file

```text
Invisible_Primes_Project/
├── README.md
├── 01_exploration_invisible_primes_model.ipynb
├── 01_baseline_model.ipynb
├── 01_expanded_model.ipynb
├── 02_invisible_primes_default_and_pricing.ipynb
├── 03_data_prep_full_lendingclub.ipynb
├── 04_model_bakeoff_and_invisible_primes.ipynb
├── scripts/
│   ├── prep_full_lendingclub.py
│   ├── run_model_bakeoff.py
│   ├── make_explainer_charts.py
│   └── build_presentation.py
├── data/
│   ├── SOURCES.md
│   ├── raw/                      (not in Git: the 1.6 GB tape goes here)
│   └── processed/                (not in Git: generated parquet extract)
├── outputs/
│   ├── charts/
│   ├── results_summary.json
│   ├── model_bakeoff.csv
│   ├── invisible_primes_groups.csv
│   ├── RESULTS_FOR_PRESENTATION.md
│   ├── DETAILED_TEAM_BRIEFING.md
│   ├── Invisible_Primes_Draft_Slides.pptx
│   ├── Invisible_Primes_Presentation.pdf
│   ├── Invisible_Primes_Team_Briefing.pdf
│   └── Invisible_Primes_Team_Briefing.html
├── docs/
│   └── TECHNICAL_NOTES.md
├── 22121477/
│   ├── train_lending_club.csv
│   └── test_lending_club.csv
├── .chart1.png
├── .chart2.png
└── .gitignore
```

### Notebooks

| File | What it does |
|---|---|
| `01_exploration_invisible_primes_model.ipynb` | Early exploration of the course-file data: missing values, the overall default rate (16.84% in the training file), and how repayment varies across FICO, DTI, and interest-rate bands, including a grid of FICO band by interest-rate band. |
| `01_baseline_model.ipynb` | Logistic regression on ten borrower features, using the course files, without interest rate. ROC-AUC about 0.70. At the default 0.5 threshold it reaches 84% accuracy but catches under 1% of defaults, which shows why accuracy is misleading here. |
| `01_expanded_model.ipynb` | The same model with interest rate added. ROC-AUC rises to about 0.81 because the interest rate carries LendingClub's own risk judgment. Includes confusion matrices and a threshold table. |
| `02_invisible_primes_default_and_pricing.ipynb` | Invisible-prime analysis on the course-file data, including an estimated-return calculation that assumed a 60% loss on default. Superseded by notebooks 03 and 04 and kept for reference. |
| `03_data_prep_full_lendingclub.ipynb` | A narrative wrapper around `scripts/prep_full_lendingclub.py`. Explains the outcome rule, the dropped loans, and the time splits, and shows summary tables. |
| `04_model_bakeoff_and_invisible_primes.ipynb` | A narrative wrapper that loads the outputs of `scripts/run_model_bakeoff.py` and displays the bakeoff, the invisible-prime table, and the return charts. |

### Scripts

| File | What it does |
|---|---|
| `scripts/prep_full_lendingclub.py` | Reads the 36 needed columns from the full tape, keeps loans with a final outcome, builds features (loan-to-income, term in months, credit history length, grade number), computes net cash received and realized return, assigns the train, validation, and test split, and writes `data/processed/analysis_loans.parquet` and `prep_summary.json`. |
| `scripts/run_model_bakeoff.py` | Trains the grade-only baseline and all six models, scores them on validation and test, selects the winner on validation, chooses the invisible-prime cutoff on validation, applies it to test, builds the group comparison tables, and writes the CSV and JSON results and three charts. |
| `scripts/make_explainer_charts.py` | Generates the explanatory graphics: grade ladder, return formula, LGD diagram, algorithm summary, annotated bakeoff, validation protocol, why-invisible-primes diagram, profile comparison, metric summary, and the returns-are-negative chart. Run it after the two scripts above, since several charts read their outputs. |
| `scripts/build_presentation.py` | Builds the slide deck and its PDF companion from the charts in `outputs/charts/`. |

### Outputs

| File | What it contains |
|---|---|
| `outputs/results_summary.json` | The winner, the frozen cutoff, grade B's validation default rate, the invisible-prime count, and all group and model tables in one file. |
| `outputs/model_bakeoff.csv` | Validation and test ROC-AUC, PR-AUC, and within-grade ROC-AUC for all seven approaches. |
| `outputs/invisible_primes_groups.csv` | Loans, default rate, interest rate, FICO, median DTI, median loan-to-income, and realized return for each comparison group. |
| `outputs/RESULTS_FOR_PRESENTATION.md` | A short results sheet with the key tables. |
| `outputs/DETAILED_TEAM_BRIEFING.md` | A long onboarding document written for teammates. |
| `outputs/Invisible_Primes_Draft_Slides.pptx` | The 21-slide presentation. |
| `outputs/Invisible_Primes_Presentation.pdf` | A PDF version of the slides, for when PowerPoint or Keynote will not open the `.pptx`. |
| `outputs/Invisible_Primes_Team_Briefing.pdf` and `.html` | An earlier, more compressed export of the team briefing, superseded by the markdown briefing and the slides. |
| `outputs/charts/` | All images used in this README, the slides, and the briefing. |

### Data and documentation

| File | What it contains |
|---|---|
| `data/SOURCES.md` | Where the full tape comes from, what it should look like, and how to download it. |
| `data/raw/` | Where you place `accepted_2007_to_2018Q4.csv`. Ignored by Git. |
| `data/processed/` | The generated analysis extract. Ignored by Git. |
| `docs/TECHNICAL_NOTES.md` | A short summary of scope, missing-target handling, baselines, models, splits, and the return formula. |
| `22121477/` | The two course-file CSVs used by notebooks 01 and 02. |
| `.chart1.png`, `.chart2.png` | Charts from the early course-file analysis. |

---

## 12. How to reproduce everything

### Requirements

Python 3 with the packages below. The results in this README were produced with Python 3.14, pandas 3.0, and scikit-learn 1.9, so older versions may give slightly different numbers.

```text
pandas, numpy, scikit-learn, pyarrow, matplotlib, seaborn,
python-pptx, reportlab, jupyter
```

Install them with `pip install pandas numpy scikit-learn pyarrow matplotlib seaborn python-pptx reportlab jupyter` or with the equivalent `conda install` command.

### Steps

```bash
# 1. Clone the repository
git clone https://github.com/gastonrgrant/Invisible_Primes_Project.git
cd Invisible_Primes_Project

# 2. Download the full tape (about 1.6 GB) into data/raw/
mkdir -p data/raw
curl -L -o data/raw/accepted_2007_to_2018Q4.csv \
  https://huggingface.co/datasets/codesignal/lending-club-loan-accepted/resolve/main/accepted_2007_to_2018Q4.csv

# 3. Prepare the analysis extract (reads the 1.6 GB file, so allow a few minutes)
python scripts/prep_full_lendingclub.py

# 4. Train the models and evaluate (also a few minutes)
python scripts/run_model_bakeoff.py

# 5. Regenerate the explanatory charts
python scripts/make_explainer_charts.py

# 6. Rebuild the slides and PDF
python scripts/build_presentation.py
```

You can then open `04_model_bakeoff_and_invisible_primes.ipynb` to browse the results with commentary. Step 3 loads only the 36 columns it needs, but it still has to scan the whole file, so a laptop with several gigabytes of free memory is advisable.

The random forest and boosting models use a fixed random seed, and logistic regression is deterministic, so your numbers should closely match the ones in this README. Small differences are possible across library versions.

---

## 13. Future work

Roughly in order of how much each would strengthen the case.

1. **Matched loan-size comparison.** Compare invisible primes with other D through G borrowers who took similar-sized loans, to separate "better borrower" from "smaller loan."
2. **Confidence intervals and significance tests** for the model comparison and for the return gaps between groups.
3. **A simple-rule baseline.** Test a hand-written rule such as "grade D with low DTI and low loan-to-income" against the model, to see how much machine learning adds beyond common sense.
4. **More time windows and a stress test.** Repeat the evaluation across several issue periods, and look at how the pattern behaved in weaker credit conditions.
5. **Explainability.** Use feature importance or SHAP values to show, loan by loan, why the model flags a borrower.
6. **Probability calibration**, so predicted default probabilities can be read as probabilities and not only as rankings.
7. **A time-aware return measure**, such as an annualized or internal-rate-of-return style figure.
8. **A fairness review** of every input, removing or justifying features that could proxy for protected characteristics.

---

## 14. Notes on data, licensing, and responsible use

- **Data.** The LendingClub accepted-loan data is distributed as CC0 (public domain). We do not redistribute the 1.6 GB tape in this repository. The two smaller course files in `22121477/` are included so notebooks 01 and 02 run.
- **Code.** This repository does not yet include a software license. If you plan to reuse the code beyond this project, add one first.
- **Use.** This is an academic project. It is not financial advice, an underwriting policy, or a product recommendation.
