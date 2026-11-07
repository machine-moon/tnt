# Dataset root

ImageNet-C weather only: `snow`, `frost`, `fog`, `brightness`.

```bash
uv run tnt-pytorch download --root data --workers 12
```

The official `weather.tar` extracts either directly as:

```text
data/<corruption>/<severity>/<wnid>/*.JPEG
```

or under `data/ImageNet-C/`; both layouts are supported.

In this workspace the four corruption directories are symlinks to
`/home/dreamland/workspace/imagenet-c-weather/` so that the 27 GiB archive and its
extracted files are not captured by the editor's repository snapshots. The reader follows
the links transparently. `data-cache/` is a separate symlink to the packed 5,000-image
subset under `/tmp/opencode/imagenet-c-weather-npy/` (fast local storage).

Dataset files and caches are ignored by git.
