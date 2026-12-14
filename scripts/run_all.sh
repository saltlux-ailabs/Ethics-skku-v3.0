#!/usr/bin/env bash
set -euo pipefail; cd "$(dirname "$0")"
STAGES=${STAGES:-"1 2 3 4 5 6 7 8"}
declare -A S=([1]=01_label_inputs [2]=02_draft [3]=03_classifier [4]=04_generator_data [5]=05_train_generator [6]=06_serve_target [7]=07_evaluate [8]=08_report)
for s in $STAGES; do bash "${S[$s]}.sh"; done
