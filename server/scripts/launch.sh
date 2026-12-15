#!/bin/bash
# Start a long job detached from the SSH session (nohup): it keeps running if SSH drops or the laptop sleeps.
#   bash scripts/launch.sh <job-name> <command ...>
#   bash scripts/launch.sh i5        python -m astock2.run --exp i5
#   bash scripts/launch.sh tickprep  python -m astock2.tick_prep convert --years 2017 2018 2019 --workers 6
# Log: logs/<job-name>.log (appended), pid: logs/<job-name>.pid. Re-running the same command resumes where it stopped.
set -e
cd "$(dirname "$0")/.."
name=$1; shift
mkdir -p logs
# some AutoDL images set OMP_NUM_THREADS=0 (invalid for libgomp); use a sane default inside the 25-core quota
[ "${OMP_NUM_THREADS:-0}" = 0 ] && export OMP_NUM_THREADS=8
# tick days alternate very large and small allocations; without this the 32 GB card OOMs from fragmentation
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
if [ -f "logs/$name.pid" ] && kill -0 "$(cat logs/$name.pid)" 2>/dev/null; then
  echo "job '$name' is already running (pid $(cat logs/$name.pid))"; exit 1
fi
echo "===== $(date '+%F %T') $*" >> "logs/$name.log"
PYTHONUNBUFFERED=1 nohup "$@" >> "logs/$name.log" 2>&1 < /dev/null &
echo $! > "logs/$name.pid"
echo "started '$name' (pid $!)"
echo "  follow the log : tail -f logs/$name.log"
echo "  all runs       : python -m astock2.status          (or: watch -n 60 python -m astock2.status)"
echo "  stop cleanly   : bash scripts/stop.sh $name         (checkpoints first; relaunch to resume)"
