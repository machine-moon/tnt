# Data

ImageNet-C weather: snow, frost, fog, and brightness at severities 1–5, with 50,000 images each.

```bash
data/download.sh          # into data/
data/download.sh DIR      # anywhere else; then: tnt run PROFILE --data DIR
```

Both `DIR/<corruption>/<severity>/<wnid>/*.JPEG` and `DIR/ImageNet-C/...` work. Dataset files are
ignored by git.
