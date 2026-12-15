#!/bin/bash
cd "$(dirname "$0")"
for K in 2 3 4; do for R in 1 5 10; do for N in 0.1 0.2 0.3; do
  out=sens/K${K}_ae${R}_noise${N}
  python cbfl_shared.py --task prolonged_los --out $out --k $K --ae-rounds $R --ae-noise $N > $out.log 2>&1
  echo "done $out $(date +%T)"
done; done; done
echo ALLDONE
