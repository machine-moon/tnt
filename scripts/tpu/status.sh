#!/usr/bin/env bash
# TPU fleet health: node state plus per-host CPUs, disk, memory, and sweep progress.
set -euo pipefail
ZONE="${ZONE:-us-central2-b}"
PROJECT="${PROJECT:-capstone-4907}"
NODE="${NODE:-node}"
WORKERS="${WORKERS:-0 1 2 3}"

gcloud compute tpus tpu-vm list --zone "$ZONE" --project "$PROJECT"
for w in $WORKERS; do
  echo "== worker $w =="
  gcloud compute tpus tpu-vm ssh "$NODE" --zone "$ZONE" --project "$PROJECT" --worker="$w" \
    --command='hostname; nproc; df -h / | tail -1; free -g | sed -n 2p; cd ~/tnt 2>/dev/null && { echo "jobs: $(ls runs/tpu/jobs 2>/dev/null | wc -l)"; tail -n 2 runs/tpu/status_host'"$w"'.jsonl 2>/dev/null; } || true'
done
