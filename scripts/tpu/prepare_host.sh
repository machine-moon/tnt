#!/usr/bin/env bash
# Environment setup for one TPU v4 host: TorchTPU venv + ImageNet-C weather data.
# Runs ON the host: bash scripts/tpu/prepare_host.sh [project] [data-root]
set -euo pipefail

PROJECT="${1:-$HOME/tnt}"
DATA="${2:-$HOME/imagenet-c}"
VENV="$PROJECT/.venv-tpu"
WEIGHT="$PROJECT/weights/convnextv2_huge_fcmae_ft_in22k_in1k_384.safetensors"

echo "== $(hostname): $(nproc) cpus =="
df -h / | tail -1

# uv provisions CPython 3.12 (the stock TPU VM image ships an older Python).
command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

# TorchTPU stack: CPU torch build + torch-tpu, then this project (editable, so
# later source pushes take effect without reinstalling the package).
uv venv "$VENV" --python 3.12
uv pip install --python "$VENV" \
  --extra-index-url https://download.pytorch.org/whl/cpu \
  --index-strategy unsafe-best-match \
  torch-tpu -e "$PROJECT"

# Frozen-weights integrity: the SHA-256 sidecar travels with the checkpoint.
EXPECTED=$(sed -n 's/.*"sha256": "\([0-9a-f]*\)".*/\1/p' "${WEIGHT%.safetensors}.json")
ACTUAL=$(sha256sum "$WEIGHT" | cut -d" " -f1)
[ "$EXPECTED" = "$ACTUAL" ] || { echo "weight checksum mismatch: $WEIGHT" >&2; exit 1; }
echo "weights: sha256 ok"

"$VENV/bin/python" -m tnt_pytorch info

# Host hygiene: TPU VMs burst-fill /var/log/{syslog,kern.log} with healthAgent
# zswap/OOM messages (83 GiB observed). Truncate on setup and keep a guard cron.
# dreamland has passwordless sudo on the TPU VMs.
sudo truncate -s 0 /var/log/syslog /var/log/kern.log 2>/dev/null || true
sudo tee /etc/cron.d/tnt-logcap >/dev/null <<'EOF'
*/10 * * * * root find /var/log -maxdepth 1 -type f \( -name "syslog*" -o -name "kern.log*" \) -size +4G -exec truncate -s 0 {} \;
EOF
sudo chmod 644 /etc/cron.d/tnt-logcap

# Data: resumable parallel-range download from Zenodo, MD5-verified.
if [ ! -d "$DATA/ImageNet-C" ] && [ ! -d "$DATA/snow" ]; then
  "$VENV/bin/tnt-pytorch" download --root "$DATA" --workers 16
fi
rm -f "$DATA/weather.tar" # free ~13 GiB; the download is resumable if ever needed
df -h / | tail -1
echo "== host ready: $PROJECT (venv $VENV), data $DATA =="
