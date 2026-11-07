#!/usr/bin/env bash
# Run source/norm/tent for ResNet-50 and ConvNeXt-Tiny over the weather data.
set -euo pipefail

TIER="${TIER:-smoke}"
METHODS="${METHODS:-source norm tent}"
MODELS="${MODELS:-resnet50 convnext_large resnetrs420}"
SEEDS="${SEEDS:-46 2004 1867}"

# Prefer the packed cache for the subset tiers; fall back to the JPEG root.
DATA_ROOT="${DATA_ROOT:-}"
if [[ -z "$DATA_ROOT" ]]; then
  if [[ -d data-cache ]]; then DATA_ROOT="data-cache"; else DATA_ROOT="data"; fi
fi

case "$TIER" in
  smoke) EXTRA=(--data-root "$DATA_ROOT" --num-examples 200) ;;
  main)  EXTRA=(--data-root "$DATA_ROOT" --num-examples 1000) ;;
  full)  EXTRA=(--data-root data --num-examples 50000) ;;
  *) echo "TIER must be smoke, main, or full" >&2; exit 2 ;;
esac

for model in $MODELS; do
  config="cfgs/${model}_weather.yaml"
  [[ -f "$config" ]] || { echo "missing $config" >&2; exit 1; }
  for method in $METHODS; do
    for seed in $SEEDS; do
      out="runs/${TIER}/${model}"
      log="runs/${TIER}/${model}/${method}_seed${seed}"
      mkdir -p "$out"
      echo "== $TIER $model $method seed=$seed =="
      scripts/run_guarded.sh "$log" -- \
        uv run tnt-pytorch eval \
        --config "$config" \
        --method "$method" \
        --seed "$seed" \
        --output-dir "$out" \
        --resume \
        "${EXTRA[@]}"
    done
  done
done
