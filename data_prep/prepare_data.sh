#!/bin/bash
# MIMIC-IV-Ext-CDM v1.1 (PhysioNet, credentialed) -> data/{train,val,test}.csv + data/lab_test_mapping.csv
#   bash data_prep/prepare_data.sh /path/to/mimic-iv-ext-cdm-1.1      (the extracted PhysioNet CSVs)
# Steps: 1 raw CSVs -> per-condition pickles (our re-implementation of ConvertPhysionet.py from
# paulhager/MIMIC-Clinical-Decision-Making-Dataset); 2 stratified 80/10/10 split, seed 269 (1920/240/240);
# 3 Mixtral-8x7B-Instruct history summaries (paper App. C prompt, T=1.0, top_p=1.0, max 512 new tokens), vLLM batched;
# 4 strip formatting artefacts from the summaries.
set -euo pipefail
RAW="${1:?usage: prepare_data.sh /path/to/mimic-iv-ext-cdm-1.1}"
source "$(dirname "$0")/../env.sh"
D="$REPO/data"
mkdir -p "$D/converted" "$D/raw_split"
$PY scripts/convert_physionet.py --data_dir "$RAW" --output_dir "$D/converted"
$PY scripts/split_dataset.py --data_dir "$D/converted" --output_dir "$D/raw_split"
cp "$D/converted/lab_test_mapping.csv" "$D/raw_split/"
$PY "$REPO/data_prep/make_summaries.py" "$D"
$PY scripts/clean_summaries.py "$D/train.csv" "$D/val.csv" "$D/test.csv"
ls -la "$D"
