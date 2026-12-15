#!/bin/bash
# Run several experiments one after another (keeps the GPU busy overnight). Launch it detached:
#   bash scripts/launch.sh dev_queue bash scripts/queue.sh d_only i5 i1_patch
# Extra arguments for every run go in RUN_ARGS, e.g.  RUN_ARGS="--seeds 0 1 2" bash scripts/launch.sh ...
# stop.sh on the queue stops the current run cleanly (checkpoint) and does not start the next one.
cd "$(dirname "$0")/.."
trap 'echo "===== queue stopped"; exit 143' TERM
for e in "$@"; do
  echo "===== $(date '+%F %T') start $e"
  python -m astock2.run --exp "$e" $RUN_ARGS
  rc=$?
  [ $rc -eq 143 ] && { echo "===== $e stopped (checkpoint saved)"; exit 143; }
  [ $rc -ne 0 ] && echo "===== $e FAILED (exit $rc)"
done
echo "===== $(date '+%F %T') queue finished"
