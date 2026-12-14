#!/bin/bash
cd /home/claude/cbfl_demo/code
echo "start $(date +%T)"
SECONDS=0; python3 centralsite.py > ../log_central.txt 2>&1; echo "central done $(date +%T) in ${SECONDS}s"
SECONDS=0; for c in 1 2 3; do python3 singlesite.py -id=$c > ../log_single_$c.txt 2>&1; done; echo "single done $(date +%T) in ${SECONDS}s"
SECONDS=0; python3 server.py -mt avg > ../log_avg.txt 2>&1; echo "avg done $(date +%T) in ${SECONDS}s"
SECONDS=0; python3 server.py -mt cbfl > ../log_cbfl.txt 2>&1; echo "cbfl done $(date +%T) in ${SECONDS}s"
echo ALLDONE
