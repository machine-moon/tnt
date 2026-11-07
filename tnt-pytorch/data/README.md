# Dataset root

ImageNet-C weather only (`snow`, `frost`, `fog`, `brightness`).

```bash
uv run tnt-pytorch download --root data
```

Expected layout:

```text
data/ImageNet-C/<corruption>/<severity>/<wnid>/*.JPEG
```

Dataset files are ignored by git.
