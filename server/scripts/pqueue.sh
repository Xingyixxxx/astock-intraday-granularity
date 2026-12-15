#!/bin/bash
# Run job lines from a file with N jobs in parallel on the one GPU (small models leave it mostly idle otherwise).
# Each non-comment line = the arguments of one `python -m astock2.run` (or `python -m astock2.baselines` if the
# line starts with "baselines"). Launch detached:
#   bash scripts/launch.sh r3 bash scripts/pqueue.sh 3 jobs/test/r3.txt
# WAIT_FOR=<pgrep -f pattern> waits until no such process is left (chain after another queue).
# Stop: bash scripts/stop.sh r2  (signals the whole process tree; runs checkpoint, relaunch resumes).
cd "$(dirname "$0")/.."
n=$1; f=$2
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
trap 'echo "===== pqueue stopped"; exit 143' TERM
if [ -n "$WAIT_FOR" ]; then
  echo "===== $(date '+%F %T') waiting for: $WAIT_FOR"
  while pgrep -f "$WAIT_FOR" >/dev/null; do sleep 20; done
fi
grep -v '^[[:space:]]*#' "$f" | grep -v '^[[:space:]]*$' | xargs -P "$n" -L 1 bash -c '
  if [ "$1" = baselines ]; then shift; m=astock2.baselines; else m=astock2.run; fi
  echo "===== $(date "+%F %T") start $m $*"
  python -m $m "$@"; rc=$?
  echo "===== $(date "+%F %T") exit $rc $m $*"' _ &
wait $!
echo "===== $(date '+%F %T') pqueue finished"
