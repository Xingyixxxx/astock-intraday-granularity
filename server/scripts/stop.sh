#!/bin/bash
# Stop a job started with launch.sh. SIGTERM goes to the whole process tree (children first), so every trainer
# saves a checkpoint at the next trading day and exits; queues do not start further runs.
#   bash scripts/stop.sh <job-name>
cd "$(dirname "$0")/.."
pid=$(cat "logs/$1.pid" 2>/dev/null) || { echo "no logs/$1.pid"; exit 1; }
killtree() { for c in $(pgrep -P "$1"); do killtree "$c"; done; kill -TERM "$1" 2>/dev/null; }
if kill -0 "$pid" 2>/dev/null; then
  killtree "$pid"; echo "sent SIGTERM to $1 (pid $pid) and its children; runs exit after saving a checkpoint"
else
  echo "$1 (pid $pid) is not running"
fi
