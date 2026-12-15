#!/bin/bash
# Run A on Mac/Linux: data prep, splits, CBFL communities, all methods, evaluation.
cd "$(dirname "$0")"
python3 prep_demo.py && python3 make_splits.py || exit 1
cd code
python3 cbfl_server_autoencoder.py || exit 1
echo "start $(date +%T)" > ../run_all.log
SECONDS=0; python3 centralsite.py > ../log_central.txt 2>&1; echo "central done $(date +%T) in ${SECONDS}s" >> ../run_all.log
SECONDS=0; for c in 1 2 3; do python3 singlesite.py -id=$c > ../log_single_$c.txt 2>&1; done; echo "single done $(date +%T) in ${SECONDS}s" >> ../run_all.log
SECONDS=0; python3 server.py -mt avg > ../log_avg.txt 2>&1; echo "avg done $(date +%T) in ${SECONDS}s" >> ../run_all.log
SECONDS=0; python3 server.py -mt cbfl > ../log_cbfl.txt 2>&1; echo "cbfl done $(date +%T) in ${SECONDS}s" >> ../run_all.log
echo ALLDONE >> ../run_all.log
cd .. && python3 evaluate.py
