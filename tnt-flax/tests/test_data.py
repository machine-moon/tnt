from pathlib import Path

import numpy as np

from tests.helpers import write_imagenet_c, write_imagenet_c_npy
from tnt_flax.data import ImageNetC, build_transform, iterate_batches, make_batches


def test_imagefolder_layout(tmp_path: Path) -> None:
    write_imagenet_c(tmp_path)
    reader = ImageNetC(tmp_path, corruption="fog", severity=5)
    assert len(reader) == 4
    assert reader[0]["image"].shape == (16, 16, 3)
    assert reader[0]["label"] == 0
    assert reader[-1]["label"] == 1


def test_npy_severity_slice(tmp_path: Path) -> None:
    write_imagenet_c_npy(tmp_path, samples_per_severity=3)
    reader = ImageNetC(tmp_path, corruption="fog", severity=3)
    assert len(reader) == 3
    assert reader[0]["image"][0, 0, 0] == np.float32(3 / 255)


def test_weather_only_validation(tmp_path: Path) -> None:
    write_imagenet_c(tmp_path)
    try:
        ImageNetC(tmp_path, corruption="gaussian_noise", severity=5)
    except ValueError as error:
        assert "weather" in str(error)
    else:
        raise AssertionError("expected weather-only validation")


def test_batches_are_deterministic_and_worker_independent(tmp_path: Path) -> None:
    write_imagenet_c_npy(tmp_path, samples_per_severity=8)
    reader = ImageNetC(tmp_path, corruption="fog", severity=1, num_examples=8, normalize="imagenet")
    batches = make_batches(reader, batch_size=2)
    single = list(iterate_batches(batches, num_workers=0))
    workers = list(iterate_batches(batches, num_workers=2))
    assert len(single) == len(workers) == 4
    assert np.array_equal(single[0][1], workers[0][1])
    assert single[0][0].shape == (2, 16, 16, 3)


def test_timm_style_resize() -> None:
    transform = build_transform(
        None, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225), resize_size=236, crop_size=224
    )
    image = np.zeros((16, 16, 3), dtype=np.uint8)
    assert transform(image).shape == (224, 224, 3)
