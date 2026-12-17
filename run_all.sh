#!/bin/sh
# Reproduce every number and figure of the AFTERGLOW paper (CPU only).
# Main study: five seeds (about 30 min per seed on a two-core CPU).
set -e
OUT=results
mkdir -p $OUT logs figs
for s in 0 1 2 3 4; do
  python3 pipeline.py $s $OUT > logs/seed$s.log 2>&1
done
python3 robust.py 0 $OUT encode > logs/robust0.log 2>&1
python3 robust.py 0 $OUT eval >> logs/robust0.log 2>&1
python3 analyze.py $OUT > logs/analyze.log 2>&1
python3 calib.py $OUT > logs/calib.log 2>&1
python3 fa_sources.py $OUT > logs/fa_sources.log 2>&1
python3 make_numbers.py $OUT > logs/numbers.log 2>&1
python3 fig_static.py
python3 fig_results.py $OUT
echo "done: see $OUT/summary.json, $OUT/numbers.json, $OUT/robust_s0.json, $OUT/calib.json and figs/"
