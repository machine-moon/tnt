# Weights

Each profile names a safetensors file here and its SHA-256 digest. The files are ignored by git.

```bash
uv run tnt weights --fetch    # all profiles; or name some: tnt weights cnn --fetch
```

| File | Source | SHA-256 |
| --- | --- | --- |
| `resnet50.tv_in1k.safetensors` | Hub `timm/resnet50.tv_in1k` | `5d061a3c593d795bfe682d9b152bafbcf550579873492def3515b46db1189888` |
| `levit_256.fb_dist_in1k.safetensors` | Hub `timm/levit_256.fb_dist_in1k` | `9dda9c1338422ad99ff1ede5cf1df620a933de4afb4786f4ee7bb5d6a00f80e9` |
| `vit_base_patch16_224.orig_in21k_ft_in1k.safetensors` | Hub `timm/vit_base_patch16_224.orig_in21k_ft_in1k` | `669b949ea91fd19217f200cee259780bde32210c1eb9a5af3859f0dd8346b2ec` |
| `convnextv2_huge_fcmae_ft_in22k_in1k_384.safetensors` | timm state dict, re-serialized | `a369c129c37420d25491b042a95146b5f864a897833d8761e87abdaa50ad90a9` |

The ConvNeXtV2-H file holds the same tensors as the Hub file in a different byte layout;
`--fetch` regenerates it exactly.
