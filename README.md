# Duke University IDS-789: Fundamentals of Finance Business Models

Resources for the IDS 789 final project: final projects from past years (papers, presentations, and code), plus sample notebooks you can use as starter code or for project ideas.

## Repository Structure

```
Duke-IDS789/
├── Fall 2025/          # Fall 2025 final projects (papers + presentations)
├── Fall 2026/          # Fall 2026 final projects (papers + presentations + code)
├── Sample Projects/    # Reference notebooks with data, one folder per project
└── requirements.txt
```

## Fall 2026: Final Projects

The final research papers and presentations from the four Fall 2026 teams, with links to each team's code. Each team completed a non-technical project on a financial institution's business model and a technical project built on public data.

| Team | Non-Technical Project | Technical Project | Research Paper | Presentation | Code |
|------|-----------------------|-------------------|----------------|--------------|------|
| Team 1 | SoFi: personalization, growth, and trust | Invisible Primes: finding creditworthy borrowers inside subprime LendingClub loan grades | [PDF](<Fall 2026/Team 1 Final Research Paper - Fall 2026.pdf>) | [PDF](<Fall 2026/Team 1 Final Presentation - Fall 2026.pdf>) | [Folder](<Fall 2026/Team 1 - Code>) |
| Team 2 | Consumer credit risk management at Capital One | Credit card default prediction on the UCI Default of Credit Card Clients dataset | [PDF](<Fall 2026/Team 2 Final Research Paper - Fall 2026.pdf>) | [PDF](<Fall 2026/Team 2 Final Presentation - Fall 2026.pdf>) | [GitHub](https://github.com/chen04301121-cmyk/ids789-credit-default) |
| Team 3 | MUFG: earning power, capital discipline, and careers in financial analytics | Do new clinical trial registrations predict biotech stock returns? | [PDF](<Fall 2026/Team 3 Final Research Paper - Fall 2026.pdf>) | [PDF](<Fall 2026/Team 3 Final Presentation - Fall 2026.pdf>) | [Folder](<Fall 2026/Team 3 - Code>) |
| Team 4 | Bank of America: business model and quantitative career opportunities | From probability of default to expected credit loss: mortgage credit risk modeling and economic stress testing | [PDF](<Fall 2026/Team 4 Final Research Paper - Fall 2026.pdf>) | [PDF](<Fall 2026/Team 4 Final Presentation - Fall 2026.pdf>) | [GitHub](https://github.com/Yan0309/IDS789-FinalProject) |

The Team 1 and Team 3 code folders each have their own README with instructions for reproducing the results. [Teams - Code.pdf](<Fall 2026/Teams - Code.pdf>) lists where each team's code is hosted.

## Fall 2025: Final Projects

The final research papers and presentations from the five Fall 2025 teams. Use them to see what a finished project looks like: its scope, structure, and level of depth.

| Team | Research Paper | Presentation |
|------|----------------|--------------|
| Team 1 | [PDF](<Fall 2025/Team 1 Final Research Paper - Fall 2025.pdf>) | [PDF](<Fall 2025/Team 1  Final Presentation - Fall 2025.pdf>) |
| Team 2 | [PDF](<Fall 2025/Team 2 Final Research Paper - Fall 2025.pdf>) | [PPTX](<Fall 2025/Team 2 Final Presentation - Fall 2025.pptx>) |
| Team 3 | [PDF](<Fall 2025/Team 3 Final Research Paper - Fall 2025.pdf>) | [PDF](<Fall 2025/Team 3 Final Presentation - Fall 2025.pdf>) |
| Team 4 | [PDF](<Fall 2025/Team 4 Final Research Paper - Fall 2025.pdf>) | [PPTX](<Fall 2025/Team 4 Final Presentation - Fall 2025.pptx>) |
| Team 5 | [PDF](<Fall 2025/Team 5 Final Research Paper - Fall 2025.pdf>) | [PPTX](<Fall 2025/Team 5 Final Research Paper - Fall 2025.pptx>) |

## Sample Projects

Each folder has a Jupyter notebook and the data it uses. The notebooks are meant as references and starting points: reuse the methods, swap in different data, or extend the analysis for your own project.

| Project | Topic | Methods | Data |
|---------|-------|---------|------|
| [Deposit Subscription Prediction](<Sample Projects/Deposit Subscription Prediction>) | Predict which customers will subscribe to a term deposit (CD) | Decision tree, MLP classifier, feature importance | [Kaggle: Predict Term Deposit](https://www.kaggle.com/datasets/aslanahmedov/predict-term-deposit) |
| [Interest Rate Prediction](<Sample Projects/Interest Rate Prediction>) | Forecast Treasury yields from past values | MLP regressor on lookback windows | [U.S. Treasury Daily Yields](https://home.treasury.gov/resource-center/data-chart-center/interest-rates) |
| [Loan Approval Prediction](<Sample Projects/Loan Approval Prediction>) | Predict whether a loan application will be approved | Decision tree, feature importance | [Kaggle: Eligibility Prediction for Loan](https://www.kaggle.com/datasets/devzohaib/eligibility-prediction-for-loan) |
| [Loan Delinquency Prediction](<Sample Projects/Loan Delinquency Prediction>) | Predict delinquency on Fannie Mae single-family mortgages | Decision tree; parsing the column layout from the provided PDF | [Fannie Mae Loan Performance Data](https://capitalmarkets.fanniemae.com/credit-risk-transfer/single-family-credit-risk-transfer/fannie-mae-single-family-loan-performance-data) (sample) |
| [Mortality Risk](<Sample Projects/Mortality Risk>) | Price life insurance premiums from survival curves for smokers vs. non-smokers | Hazard rates, survival functions, discounted premiums | Mortality table (`.xlsx`, included) |
| [Pricing Callable CD](<Sample Projects/Pricing Callable CD>) | Find the fair rate on a CD the bank can call early | Interest-rate modeling, Monte Carlo simulation, autocorrelation | U.S. Treasury daily rates (included) |

## Setup

The notebooks use Python 3 with numpy, pandas, matplotlib, seaborn, scikit-learn, statsmodels, PyPDF2, and openpyxl.

Create a conda environment and register it as a Jupyter kernel:

```bash
conda create -n ids789 -c conda-forge python=3.12 numpy pandas matplotlib seaborn scikit-learn statsmodels pypdf2 openpyxl ipykernel
conda activate ids789
python -m ipykernel install --user --name ids789 --display-name "Python (ids789)"
```

Then open a notebook and select the **Python (ids789)** kernel. In VS Code, click **Select Kernel** in the top-right corner of the notebook, then choose **Jupyter Kernel... → Python (ids789)**.

> **Note:** `requirements.txt` pins older versions and includes Linux-only packages (CUDA, triton, torch), so it will not install on macOS or Windows. Use the conda command above instead.

Notebooks load their data by file name, so run each one from inside its own folder. Jupyter and VS Code do this by default.
