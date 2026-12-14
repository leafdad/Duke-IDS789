# Data sources

## Full accepted-loan tape

| Property | Value |
|---|---|
| File | `data/raw/accepted_2007_to_2018Q4.csv` |
| Primary mirror | [Hugging Face — codesignal/lending-club-loan-accepted](https://huggingface.co/datasets/codesignal/lending-club-loan-accepted) |
| Original Kaggle card | [wordsforthewise/lending-club](https://www.kaggle.com/datasets/wordsforthewise/lending-club) |
| License | CC0 (public domain) |
| Expected rows | ~2,260,701 |
| Expected columns | 151 |

Download (if missing):

```bash
mkdir -p data/raw
curl -L -o data/raw/accepted_2007_to_2018Q4.csv \
  https://huggingface.co/datasets/codesignal/lending-club-loan-accepted/resolve/main/accepted_2007_to_2018Q4.csv
```

This file is gitignored. Midterm course files in `22121477/` are kept for historical comparison only.
