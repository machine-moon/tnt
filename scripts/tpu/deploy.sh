#!/usr/bin/env bash
# Package the project (with frozen weights) and stage it on every TPU host.
set -euo pipefail
ZONE="${ZONE:-us-central2-b}"
PROJECT="${PROJECT:-capstone-4907}"
NODE="${NODE:-node}"
WORKERS="${WORKERS:-0 1 2 3}"
STAGE=/tmp/opencode/tnt_stage.tar

WEIGHT=weights/convnextv2_huge_fcmae_ft_in22k_in1k_384.safetensors
[ -f "$WEIGHT" ] || { echo "missing $WEIGHT; run scripts/freeze_weights.py first" >&2; exit 1; }

tar -cf "$STAGE" \
  --exclude='__pycache__' \
  src cfgs scripts tests pyproject.toml README.md LICENSE NOTICE \
  "$WEIGHT" "${WEIGHT%.safetensors}.json"
echo "staged $(du -h "$STAGE" | cut -f1)"

pids=""
for w in $WORKERS; do
  (
    gcloud compute tpus tpu-vm scp --zone "$ZONE" --project "$PROJECT" --worker="$w" "$STAGE" "$NODE:"
    gcloud compute tpus tpu-vm ssh "$NODE" --zone "$ZONE" --project "$PROJECT" --worker="$w" \
      --command="mkdir -p ~/tnt && tar -xf ~/$(basename "$STAGE") -C ~/tnt && bash ~/tnt/scripts/tpu/prepare_host.sh ~/tnt ~/imagenet-c"
  ) >/tmp/opencode/deploy_worker$w.log 2>&1 &
  pids="$pids $!"
done
failed=0
for pid in $pids; do
  wait "$pid" || failed=1
done
[ "$failed" -eq 0 ] || { echo "deploy failed on one or more workers; see /tmp/opencode/deploy_worker*.log" >&2; exit 1; }
grep -h "== host ready" /tmp/opencode/deploy_worker*.log && echo "fleet staged"
