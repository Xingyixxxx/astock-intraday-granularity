#!/bin/bash
# Compact progress view (no python needed): queues, finished fold-runs per experiment, live runs, GPU, disk.
#   bash scripts/progress.sh                  # once
#   watch -n 60 bash scripts/progress.sh      # refresh every minute (Ctrl-C to quit)
cd "$(dirname "$0")/.."
R=${RUNS:-/root/autodl-tmp/runs}   # other machine: RUNS=/data/runs bash scripts/progress.sh
echo "== $(date '+%F %T') | GPU $(nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader) | disk $(df -h "$R" | awk 'NR==2{print $3"/"$2}')"
echo "== queues (running or waiting)"
for p in logs/*.pid; do
  n=$(basename "$p" .pid); pid=$(cat "$p")
  kill -0 "$pid" 2>/dev/null || continue
  st=$(grep -c "^===== .* start " "logs/$n.log"); ex=$(grep -c "^===== .* exit " "logs/$n.log")
  jf=$(ls jobs/$n.txt jobs/*/$n.txt 2>/dev/null | head -1)
  tot=$(grep -vcE '^[[:space:]]*(#|$)' "$jf" 2>/dev/null || echo "?")
  w=""; tail -1 "logs/$n.log" | grep -q "waiting for" && w="  (waiting for the queue before it)"
  echo "  $n: $ex/$tot jobs finished, $((st - ex)) running$w"
done
echo "== finished fold-runs per experiment: dev F21-F23 | test F24-F26 (3 folds x 3 seeds = 9)"
for e in $(ls $R); do
  printf "  %-12s dev %2s | test %2s\n" "$e" "$(ls $R/$e/cold/F2[123]/s*/DONE 2>/dev/null | wc -l)" \
         "$(ls $R/$e/cold/F2[456]/s*/DONE 2>/dev/null | wc -l)"
done
echo "== live runs (latest progress line)"
now=$(date +%s)
for f in $R/*/cold/F2*/s*/train.log; do
  d=$(dirname "$f"); [ -f "$d/DONE" ] && continue
  [ $((now - $(stat -c %Y "$f"))) -gt 900 ] && continue
  echo "  $(echo "$d" | sed "s|$R/||; s|/cold||")  $(grep -E '^\[[^]]*\] \[F2' "$f" | tail -1 | sed -E 's/^\[[^]]*\] //' | cut -c1-105)"
done
