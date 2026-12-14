# IDS 789 · Reproducing the biotech experiment

Open **Tech_Analysis.ipynb** with the adjacent **data/** directory. The question is whether weekly public clinical trial registrations add information about a stock’s next 20 trading sessions of total return relative to XBI. Four models use identical company-weeks. A and B use ordinary least squares. C and D use a small neural network. B and D add the verified 90-day registration count. A zero-excess-return forecast tests whether the estimated forecasts improve on a simple benchmark.

## Run the submission

Extract the entire package. Open a terminal in the folder containing the notebook. On a Mac or Linux computer with Python 3.12, run:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyter lab Tech_Analysis.ipynb
```

Select **Restart Kernel and Run All Cells**. After installing dependencies, the default notebook runs offline with the included files. It has saved outputs for readers who want to inspect the tables and figures immediately. The notebook was executed in a clean working directory with Python 3.12.15, NumPy 2.5.3, pandas 3.0.6 and Matplotlib 3.11.2.

| Step | What the default notebook computes |
|---|---|
| Sample and feature coverage | Company-week counts, confirmed positives and dated trial coverage from the annual aggregates. A positive count represents at least that many verified registrations. |
| Linear estimation | Fits A and B on the actual pooled training cross-products, then calculates validation and test RMSE from independent split cross-products. For OLS these matrices preserve the squared-error objective exactly. |
| Forecast comparisons | Reconstructs pooled RMSE/MAE and mean weekly rank correlations from week-level loss and rank summaries for the original forecasts. Computes paired circular eight-week block intervals with 4,000 draws. |
| Financial sensitivities | Reconstructs the longer financial training-history comparison on the same test observations. Displays the separately archived 2022 validation-only results for as-filed balance sheets and runway. |
| Economic replay | Reconstructs net returns from each window’s gross return and traded notional, compounds 33 nonoverlapping windows, calculates a window-end drawdown and tests how single-window omissions affect the result. |
| Endpoint feasibility | Recounts the reviewed Q2 2021 SEC releases, distinct trials and primary issuers. Checks the deterministic audit sample below the ranking cutoff. The original accession links are included. |

The main historical split contains 25,048 company-weeks for fitting (2018–21), 7,404 for validation (2022) and 20,121 for historical testing (2023–25). The last period had previously been examined under earlier specifications. Weekly forecasts overlap in their 20-session targets. The dollar illustration instead uses nonoverlapping holdings and deducts 10 basis points on each side.

A useful independent check is the historical test RMSE. The zero forecast gives 20.360 percentage points, the financial MLP 20.428, and the model adding registrations 20.431. The clinical MLP’s cash replay produces a cumulative 76.71% net gain across the 33 windows, versus 73.99% for the financial MLP and 41.73% for matched-window XBI. The return illustration and the forecast error measure different quantities.

## Included data

| Files under data/ | Contents and units |
|---|---|
| coverage.csv, registry_facts.json | Registry audit and eligible cohort summaries. Distinct trials in neighbouring windows can overlap. |
| clinical_first_versions.csv, registry_queue_by_year.csv | Partial first-version evidence for 1,946 unique NCT IDs, including ambiguous and excluded candidates, with posting dates, public sponsors, and source links. The yearly queue counts describe audit intake. The supplement spans 2020-10-12 to 2025-12-23. |
| validation_matched_control.csv, pretrade_portfolio.csv | Additional archived summaries of the zero-input clinical control and the portfolio universe reconstructed before execution outcomes. |
| ols_crossproducts.csv | By model and split, the sums of all pairwise products of standardized predictors, intercept, missingness indicators and target. Target returns are in decimal units. |
| weekly_forecast_errors.csv, weekly_long_history_errors.csv | Per week/model sample size, sum of squared errors, sum of absolute errors, and within-week Spearman correlation. Errors use decimal returns. |
| validation_metrics.csv, test_metrics.csv, test_intervals.csv, long_history.csv, long_history_intervals.csv | Historical reference values against which the notebook checks its results. RMSE and MAE in these tables are percentage points. |
| financial_validation_metrics.csv, financial_validation_intervals.csv | Separate as-filed/runway experiment. The tables contain archived validation scores and paired differences. |
| portfolio_windows.csv, portfolio_calendar.csv, xbi_passive_years.csv, cash_replay.csv | Strategy/window returns in decimal units, transaction notionals as fractions of opening wealth, dated holding windows, passive benchmark components, and reference cash metrics. |
| q2_filing_review.csv | The 888 SEC candidate filings, ranking scores and 92 review decisions. One announcement can name several trials or repeat a trial reported by a second issuer. |

The default files preserve the information needed to reproduce the reported metrics. Training the MLP requires individual company-weeks, which the WRDS-derived source tables contain. The following path runs the actual estimator, including refitting OLS, training each MLP seed, selection on validation and scoring on the designated historical test set.

## Full issuer-level rerun using authorized local inputs

Use a separate Python 3.12 environment for the pinned modeling dependencies. The first argument is the original team input directory containing **data/** and the frozen clinical audit files. [source_manifest.csv](retrain/source_manifest.csv) gives the source, relative path, size and SHA-256 fingerprint for each input. The runner starts from Mark’s processed tables, the frozen issuer-week panels and the saved first-version registration evidence. Some market and history CSVs are also needed. Acquiring data from the original vendors and constructing Mark’s upstream panel are documented provenance steps.

```sh
python3 -m venv .fit-env
.fit-env/bin/python -m pip install -r retrain/requirements.txt
export IDS789_PYTHON="$PWD/.fit-env/bin/python"
export IDS789_INPUT_ROOT="/path/to/IDS789-Local"
export IDS789_OUTPUT_DIR="/path/to/new/full_run"
bash retrain/reproduce.sh "$IDS789_INPUT_ROOT" "$IDS789_OUTPUT_DIR"
```

Choose a new output directory. The expected frozen audit directory is `$IDS789_INPUT_ROOT/IDS789_Final_Project/local_audit_input`. If stored elsewhere, set `IDS789_AUDIT_INPUT` to the directory containing queue.txt, evidence.jsonl, year_queue.csv, current_registry_index.json, overrides.json, prior_decisions.csv and prior_course_overlay.parquet. Alternatively, export the variables above and set `IDS789_RUN_RETRAIN=1` before launching the notebook to enable its optional full-refit cell.

The runner builds the clinical overlay, fits the financial-only and clinical versions from new weights, fits a same-width zero-clinical-input control, and evaluates the earlier financial history sensitivity. It then scores the historical period, reconstructs the portfolio and saves new all-period model cards for future scoring. The latter models use the evaluated years for fitting and therefore have no independent performance estimate in this package. [protocol.txt](retrain/protocol.txt), [feature_dictionary.csv](retrain/feature_dictionary.csv) and [SOURCES.md](retrain/SOURCES.md) give the frozen design, variable definitions and source trail.

The full pipeline was rerun for this submission with the original authorized inputs and pinned CPU environment. The archived test metrics and intervals, coverage, long-history metrics and intervals, cash replay and weekly errors matched the rerun. The largest numeric difference in the portfolio-window table was 2.23 × 10⁻¹⁶. Both post-evaluation model cards and all six fitted neural-network state fingerprints also matched.

To regenerate the diagnostic aggregates for the notebook, point these exporters at that same completed run:

```sh
mkdir -p fresh_aggregates
"$IDS789_PYTHON" retrain/export_ols_moments.py "$IDS789_INPUT_ROOT" "$IDS789_OUTPUT_DIR" fresh_aggregates/ols_crossproducts.csv
"$IDS789_PYTHON" retrain/export_extended_history.py "$IDS789_INPUT_ROOT" "$IDS789_OUTPUT_DIR" fresh_aggregates
```

## Optional as-filed and cash-runway sensitivity

The separate model source and filtered public SEC statement facts are in **retrain/financial_sensitivity/**. Its two additional local inputs are the frozen 2018–22 development panel and cleaned Compustat quarterly file listed in the manifest. Run it with the same pinned environment:

```sh
SENS="$PWD/retrain/financial_sensitivity"
OUT="/path/to/new/financial_sensitivity"
mkdir -p "$OUT"
cp "$SENS/source_facts.parquet" "$OUT/"
"$IDS789_PYTHON" "$SENS/as_filed.py" "$IDS789_INPUT_ROOT" "$OUT"
"$IDS789_PYTHON" "$SENS/audit.py" "$OUT"
"$IDS789_PYTHON" "$SENS/run_models.py" "$IDS789_INPUT_ROOT" "$OUT/native_rerun"
"$IDS789_PYTHON" "$SENS/compare.py" "$OUT" "$SENS"
```

This optional rerun was also executed from a new directory. Its validation metrics and paired uncertainty tables matched the two submitted financial tables byte for byte.

This experiment aligns original cash/asset disclosures and trailing operating cash flow with public filing dates. Its cutoff and labels end in 2022. Source facts preserve the original accession/date fields. The included extract.py can rebuild the filtered facts from the [pinned public upstream archive](https://huggingface.co/datasets/DenyTranDFW/edgar_xbrl_companyfacts/tree/e4088db1b10363c29719508935991a851587d17c).
