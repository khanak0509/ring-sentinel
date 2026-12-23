#!/usr/bin/env bash
set -euo pipefail

python3 -m data_generation.dataset_builder --seed 42
python3 -m modeling.train_models --seed 42
python3 -m modeling.threshold_selection
python3 -m eval_harness.run_eval
python3 -m eval_harness.investigate_misses
python3 -m eval_harness.multi_seed
