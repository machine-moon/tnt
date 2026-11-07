# Frozen weights

The `.safetensors` files are generated locally and ignored by git. The `.json` sidecars
record the SHA-256 digest, parameter count, input size, and creation environment for the
exact files used in the study. The TPU study uses the ConvNeXtV2-Huge checkpoint.

```bash
uv run python scripts/freeze_weights.py \
  --source torchvision --name resnet50 --weights IMAGENET1K_V1 \
  --output weights/resnet50_imagenet1k_v1.safetensors

uv run python scripts/freeze_weights.py \
  --source timm --name convnext_large.fb_in22k_ft_in1k_384 \
  --output weights/convnext_large_fb_in22k_ft_in1k_384.safetensors

uv run python scripts/freeze_weights.py \
  --source timm --name resnetrs420.tf_in1k \
  --output weights/resnetrs420_tf_in1k.safetensors

uv run python scripts/freeze_weights.py \
  --source timm --name convnextv2_huge.fcmae_ft_in22k_in1k_384 \
  --output weights/convnextv2_huge_fcmae_ft_in22k_in1k_384.safetensors
```

Verify a local file with:

```bash
sha256sum weights/resnet50_imagenet1k_v1.safetensors
```
