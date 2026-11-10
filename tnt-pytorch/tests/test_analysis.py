"""Analysis helpers (A1-A4), Grad-CAM, and the run plan."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from tnt_pytorch.gradcam import as_grid, default_layer, grad_cam
from tnt_pytorch.models import TinyCNN

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
from common import (  # noqa: E402
    auroc,
    distinct_per_window,
    expected_calibration_error,
    per_class_accuracy,
    reliability_curve,
    seed_spread,
)


def test_ece_is_zero_when_confidence_matches_accuracy() -> None:
    confidence = np.array([0.75] * 4)
    correct = np.array([1, 1, 1, 0])
    assert expected_calibration_error(confidence, correct) == pytest.approx(0.0)
    assert expected_calibration_error(np.array([0.9, 0.9]), np.array([0, 0])) == pytest.approx(0.9)
    assert reliability_curve(confidence, correct) == [(0.75, 0.75, 4)]


def test_auroc_orders_and_ties() -> None:
    assert auroc([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]) == pytest.approx(1.0)
    assert auroc([0.1, 0.2, 0.8, 0.9], [1, 1, 0, 0]) == pytest.approx(0.0)
    assert auroc([0.5, 0.5], [1, 0]) == pytest.approx(0.5)
    assert np.isnan(auroc([0.5, 0.6], [1, 1]))


def test_collapse_windows_and_per_class() -> None:
    preds = np.array([0, 1, 2, 3, 0, 0, 0, 0])
    assert distinct_per_window(preds, window=4) == [4, 1]
    accuracy = per_class_accuracy(np.array([0, 0, 1]), np.array([0, 1, 1]))
    assert accuracy == {0: (0.5, 2), 1: (1.0, 1)}
    assert seed_spread([1.0, 3.0]) == (2.0, pytest.approx(2**0.5))


def test_as_grid_handles_tokens_and_class_token() -> None:
    assert as_grid(torch.zeros(2, 16, 5)).shape == (2, 5, 4, 4)
    assert as_grid(torch.zeros(2, 17, 5)).shape == (2, 5, 4, 4)
    with pytest.raises(ValueError):
        as_grid(torch.zeros(2, 15, 5))


def test_grad_cam_gives_normalized_heatmap_and_leaves_weights_alone() -> None:
    torch.manual_seed(0)
    model = TinyCNN(num_classes=10).eval()
    before = [p.detach().clone() for p in model.parameters()]
    cam, logits = grad_cam(model, torch.rand(2, 3, 32, 32), default_layer("tiny"))
    assert cam.shape == (2, 32, 32) and logits.shape == (2, 10)
    assert float(cam.min()) >= 0.0 and float(cam.max()) <= 1.0 + 1e-6
    assert all(torch.equal(a, b) for a, b in zip(before, model.parameters()))
    with pytest.raises(ValueError):
        grad_cam(model, torch.rand(1, 3, 32, 32), "nope")
    assert default_layer("levit_256") == "stages.2"


def test_plan_prints_runs_for_every_model() -> None:
    for model, expected, absent in (
        ("levit", "levit_m1_come_bs2_nofix", None),
        ("edgenext", "edgenext_i2_come_bs1_s0", "edgenext_i2_norm"),
        ("vitb", "vitb_r1_come", "vitb_i2"),
    ):
        out = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "plan.py"), "--model", model, "--runner", "python"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        assert expected in out
        if absent:
            assert absent not in out
    shim = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "levit_plan.py"), "--only", "I6", "--runner", "python"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert "levit_i6_profile_come_bs1" in shim and " profile " in shim


def test_model_configs_load_with_pinned_tags() -> None:
    from tnt_pytorch.experiments import load_experiment

    for name, tag in (
        ("levit", "levit_256.fb_dist_in1k"),
        ("mobilevitv2", "mobilevitv2_100.cvnets_in1k"),
        ("edgenext", "edgenext_small.usi_in1k"),
        ("resnet50", "resnet50.tv_in1k"),
        ("vitb", "vit_base_patch16_224.orig_in21k_ft_in1k"),
    ):
        config, exp = load_experiment(ROOT / "cfgs" / f"{name}_weather.yaml")
        assert config.model.name == tag
        assert exp.objective == "come" and exp.freeze_pooled_bn
