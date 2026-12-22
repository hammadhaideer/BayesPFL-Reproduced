#!/usr/bin/env bash
# Reproduce the Bayes-PFL zero-shot protocol (paper Tab. 1: MVTec AD, VisA). Needs ./code (fetch_upstream.sh) and ./data (prepare_data.py). SMOKE=1 = one run.
GPU=${GPU:-0} CODE=${CODE:-./code} DATA=${DATA:-./data} bash reproduction/scripts/run_reproduction.sh
