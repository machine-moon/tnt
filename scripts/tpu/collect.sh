#!/usr/bin/env bash
# Pull experiment artifacts from every TPU host into local runs/tpu/.
set -euo pipefail
ZONE="${ZONE:-us-central2-b}"
PROJECT="${PROJECT:-capstone-4907}"
NODE="${NODE:-node}"
WORKERS="${WORKERS:-0 1 2 3}"

mkdir -p runs/tpu
for w in $WORKERS; do
  echo "== collect worker $w =="
  gcloud compute tpus tpu-vm ssh "$NODE" --zone "$ZONE" --project "$PROJECT" --worker="$w" \
    --command="cd ~/tnt && tar -cf ~/tnt_runs.tar runs/tpu/jobs runs/tpu/status_host$w.jsonl"
  gcloud compute tpus tpu-vm scp --zone "$ZONE" --project "$PROJECT" --worker="$w" \
    "$NODE:tnt_runs.tar" "runs/tpu/worker$w.tar"
  tar -xf "runs/tpu/worker$w.tar"
done
echo "collected into runs/tpu/jobs"
