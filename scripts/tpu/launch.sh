#!/usr/bin/env bash
# Launch the per-host scheduler on every TPU worker, detached via nohup.
set -euo pipefail
ZONE="${ZONE:-us-central2-b}"
PROJECT="${PROJECT:-capstone-4907}"
NODE="${NODE:-node}"
WORKERS="${WORKERS:-0 1 2 3}"

for w in $WORKERS; do
  echo "== launch worker $w =="
  gcloud compute tpus tpu-vm ssh "$NODE" --zone "$ZONE" --project "$PROJECT" --worker="$w" \
    --command="cd ~/tnt && nohup .venv-tpu/bin/python scripts/tpu/schedule.py --host-index $w >schedule_host$w.log 2>&1 & echo launched"
done
echo "sweep running; check with scripts/tpu/status.sh"
