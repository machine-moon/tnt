from pathlib import Path

import numpy as np
import torch

from tests.helpers import write_imagenet_c, write_imagenet_c_npy
from tnt_pytorch.data import ImageNetC, build_dataset, build_transform, make_loader


def test_imagefolder_layout(tmp_path: Path) -> None:
    write_imagenet_c(tmp_path)
    dataset = ImageNetC(tmp_path, corruption="fog", severity=5)
    assert len(dataset) == 4
    image, first_label = dataset[0]
    _, last_label = dataset[-1]
    assert image.shape == (3, 16, 16)
    assert first_label == 0
    assert last_label == 1


def test_npy_layout_and_severity_slice(tmp_path: Path) -> None:
    write_imagenet_c_npy(tmp_path, samples_per_severity=3)
    dataset = ImageNetC(tmp_path, corruption="fog", severity=3)
    assert len(dataset) == 3
    image, _ = dataset[0]
    torch.testing.assert_close(image, torch.full((3, 16, 16), 3.0 / 255.0))


def test_only_weather_corruptions_are_accepted(tmp_path: Path) -> None:
    write_imagenet_c(tmp_path)
    try:
        ImageNetC(tmp_path, corruption="gaussian_noise", severity=5)
    except ValueError as error:
        assert "weather" in str(error)
    else:
        raise AssertionError("expected a weather-only validation error")


def test_order_subset_and_worker_independence(tmp_path: Path) -> None:
    write_imagenet_c_npy(tmp_path, samples_per_severity=8)
    dataset = build_dataset(tmp_path, corruption="fog", severity=1, num_examples=8, order="shuffle", seed=4)
    single = make_loader(dataset, batch_size=2, device=torch.device("cpu"), num_workers=0)
    workers = make_loader(dataset, batch_size=2, device=torch.device("cpu"), num_workers=2)
    assert [labels.tolist() for _, labels in single] == [labels.tolist() for _, labels in workers]


def test_shuffle_keeps_a_fixed_subset(tmp_path: Path) -> None:
    write_imagenet_c_npy(tmp_path, samples_per_severity=8)
    first = build_dataset(tmp_path, corruption="fog", severity=1, num_examples=4, order="shuffle", seed=1)
    second = build_dataset(tmp_path, corruption="fog", severity=1, num_examples=4, order="shuffle", seed=2)
    assert set(first._global_indices.tolist()) == set(second._global_indices.tolist())
    assert first._global_indices.tolist() != second._global_indices.tolist()


def test_timm_style_resize_and_normalization() -> None:
    image = np.zeros((16, 16, 3), dtype=np.uint8)
    transform = build_transform(
        None,
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
        resize_size=236,
        crop_size=224,
    )
    assert transform(image).shape == (3, 224, 224)
