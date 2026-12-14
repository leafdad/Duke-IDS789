#!/bin/bash
# Starting from authorized original project inputs, retrain in a new destination.
set -eu
if [ "$#" != 2 ]; then echo "Usage: bash reproduce.sh /path/to/IDS789-Local /path/to/new/output"; exit 2; fi
root="$(cd "$1" && pwd)"
dest="$2"
if [ -e "$dest" ]; then echo 'Choose a new output directory.'; exit 2; fi
here="$(cd "$(dirname "$0")" && pwd)"
input="${IDS789_AUDIT_INPUT:-$root/IDS789_Final_Project/local_audit_input}"
py="${IDS789_PYTHON:-python3}"
for file in queue.txt evidence.jsonl year_queue.csv current_registry_index.json overrides.json prior_decisions.csv prior_course_overlay.parquet; do
    if [ ! -f "$input/$file" ]; then
        echo "Missing local audit input: $input/$file" >&2
        exit 1
    fi
done
mkdir -p "$dest/fits/临床登记"
cp "$input"/{queue.txt,evidence.jsonl,year_queue.csv,current_registry_index.json,overrides.json} "$dest/"
cp "$input/prior_decisions.csv" "$dest/fits/临床登记/年度首版逐项核查.csv"
"$py" "$here/src/apply_years.py" "$root" "$dest" "$dest/clinical"
cp "$input/prior_course_overlay.parquet" "$dest/fits/临床登记/课堂全期_去重临床补表.parquet"
overlay="$dest/clinical/课堂全期_去重临床补表.parquet"
"$py" "$here/src/run_models.py" "$root" "$dest/fits/基线重训"
"$py" "$here/src/run_models.py" "$root" "$dest/fits/加登记重训" --clinical "$overlay"
"$py" "$here/src/run_models.py" "$root" "$dest/fits/同维零登记" --clinical "$overlay" --mask-registry
"$py" "$here/src/run_models.py" "$root" "$dest/long_fit" --fit-start 2011
"$py" "$here/src/score.py" "$root" "$dest/fits" "$dest/clinical" "$dest/results"
"$py" "$here/src/extra.py" "$dest" "$dest/fits" "$root"
"$py" "$here/src/replay.py" "$root" "$dest/fits" "$dest/clinical" "$dest/results"
"$py" "$here/src/realized_cash.py" "$root" "$dest/results"
"$py" "$here/src/omit_one.py" "$dest/results"
"$py" "$here/src/audit_summaries.py" "$dest" "$dest/results"
"$py" "$here/src/full_refit.py" "$root" "$dest/clinical" "$dest" "$dest/post_evaluation_models"
