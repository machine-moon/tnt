"""Analysis helpers, the BatchNorm statistics analysis (experiment 7), the run plan and the summary."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from tests.helpers import write_imagenet_c
from tnt_pytorch.bn_analysis import per_image_moments, run_bn_analysis, stage_of
from tnt_pytorch.config import AdaptConfig, Config, DataConfig, RuntimeConfig
from tnt_pytorch.experiments import ExperimentConfig, run_experiment
from tnt_pytorch.models import ModelConfig

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "scripts"))
from common import accuracy_per_window, collapse_per_window, expected_calibration_error  # noqa: E402


def _plan(*args: str) -> str:
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "plan.py"), "--runner", "python", *args],
        capture_output=True,
        text=True,
        check=True,
    ).stdout


def test_ece_and_stream_windows() -> None:
    confidence = np.array([0.75] * 4)
    correct = np.array([1, 1, 1, 0])
    assert expected_calibration_error(confidence, correct) == pytest.approx(0.0)
    assert expected_calibration_error(np.array([0.9, 0.9]), np.array([0, 0])) == pytest.approx(0.9)
    preds = np.array([0, 1, 2, 3, 0, 0, 0, 0])
    assert collapse_per_window(preds, window=4) == [0.25, 1.0]
    assert accuracy_per_window(np.zeros(8), preds, window=4) == [0.25, 1.0]


def test_per_image_moments_handle_maps_and_flattened_tokens() -> None:
    x = torch.randn(3, 5, 4, 4)
    mean, square, n = per_image_moments(x, 3)
    assert mean.shape == (3, 5) and n == 16
    assert torch.allclose(mean[1].float(), x[1].mean(dim=(1, 2)), atol=1e-6)
    tokens = torch.randn(3, 7, 5)  # [B, T, C] flattened to [B * T, C], as in LeViT
    mean, square, n = per_image_moments(tokens.flatten(0, 1), 3)
    assert n == 7 and torch.allclose(mean[2].float(), tokens[2].mean(dim=0), atol=1e-6)
    assert torch.allclose(square[0].float(), tokens[0].pow(2).mean(dim=0), atol=1e-5)
    assert stage_of("stages.1.blocks.0.mlp.ln1.bn") == "stages.1"
    assert stage_of("blocks.3.1.bn2") == "blocks.3" and stage_of("bn1") == "bn1"


def _tiny_config(tmp_path: Path, batch_size: int = 8) -> Config:
    write_imagenet_c(tmp_path / "data", corruption="fog", severity=5, images_per_class=8)
    return Config(
        data=DataConfig(
            root=tmp_path / "data", corruptions=("fog",), severities=(5,), batch_size=batch_size, order="shuffle"
        ),
        model=ModelConfig(source="tiny", pretrained=False, num_classes=10),
        adapt=AdaptConfig(method="tent", optimizer="sgd", lr=1e-2),
        runtime=RuntimeConfig(device="cpu", seed=1, output_dir=tmp_path / "out"),
    )


def test_bn_analysis_reports_shift_and_noise_that_shrinks_with_batch_size(tmp_path: Path) -> None:
    rows = run_bn_analysis(_tiny_config(tmp_path), tmp_path / "out" / "tiny_e7_bnstats", (1, 4, 8))
    assert [row["layer"] for row in rows] == ["features.1", "features.4"]
    assert (tmp_path / "out" / "tiny_e7_bnstats" / "bn_stats.csv").is_file()
    for row in rows:
        assert row["shift_mean"] >= 0
        # one image is a noisier estimate of the split's statistics than eight images
        assert row["noise_mean_b1"] > row["noise_mean_b8"]
        assert row["values_per_image"] in (16 * 16, 8 * 8)  # the 16x16 test images, then the stride-2 map
    with pytest.raises(ValueError, match="divide"):
        run_bn_analysis(_tiny_config(tmp_path / "x", batch_size=6), tmp_path / "x" / "o", (4,))


def test_plan_prints_runs_for_every_model() -> None:
    levit = _plan("--model", "levit")
    for expected in (
        "levit_e1_norm",
        "levit_e3_tent_bs1",
        "levit_e4_tent_bs64",
        "levit_e5a_a0p95_bs4",
        "levit_e5a_norm_a0p95_bs4",
        "levit_e7_bnstats",
    ):
        assert expected in levit
    assert "levit_e5c_a0p8_k5_bs1" in levit and "data.skip_examples=10000" in levit
    assert "levit_e3_modified" not in levit and "added once E5C is done" in levit
    assert " profile " in levit and " bnstats " in levit
    edgenext = _plan("--model", "edgenext")
    assert "edgenext_e3_tent_bs1" in edgenext and "edgenext_e3_norm" not in edgenext
    assert "edgenext_e5a" not in edgenext and "edgenext_e7" not in edgenext
    assert "edgenext_e5c_a0_k10_bs4" in edgenext
    modified = _plan(
        "--model", "levit", "--only", "E3", "--modified-only", "--modified-alpha", "0.9", "--modified-k", "5"
    )
    assert "levit_e3_modified_bs1" in modified and "levit_e3_tent" not in modified
    assert "experiment.bn_blend_alpha=0.9" in modified and "experiment.adapt_every=5" in modified
    option_b = _plan("--model", "mobilenetv2", "--only", "B")
    assert "mobilenetv2_b_swap_blocks6_bs1" in option_b and "mobilenetv2_b_layers_nofinal_bs4" in option_b
    vitb = _plan("--model", "vitb")
    assert "OPTIONAL" in vitb and "vitb_e2_tent" in vitb and "vitb_e2_norm" not in vitb
    shim = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "levit_plan.py"), "--only", "E4", "--runner", "python"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert "levit_e4_tent_bs1" in shim


def test_model_configs_load_with_pinned_tags() -> None:
    from tnt_pytorch.experiments import load_experiment

    for name, tag, track in (
        ("levit", "levit_256.fb_dist_in1k", None),
        ("mobilenetv2", "mobilenetv2_100.ra_in1k", None),
        ("edgenext", "edgenext_small.usi_in1k", "head.norm"),
        ("vitb", "vit_base_patch16_224.orig_in21k_ft_in1k", "norm"),
    ):
        config, exp = load_experiment(ROOT / "cfgs" / f"{name}_weather.yaml")
        assert config.model.name == tag
        assert config.data.severities == (5,) and config.data.num_examples == 10000
        assert exp.freeze_pooled_bn and exp.lr_scale_batch and exp.track_norm == track
    assert not (ROOT / "cfgs" / "resnet50_weather.yaml").exists()


def test_choose_modified_picks_the_cheapest_setting_within_tolerance(tmp_path: Path) -> None:
    import choose_modified

    found = {(0.0, 1): [0.30], (0.9, 1): [0.40], (0.9, 2): [0.398], (0.9, 5): [0.395], (0.9, 10): [0.35]}
    alpha, k, _ = choose_modified.choose(found, tolerance=0.01)
    assert (alpha, k) == (0.9, 5)
    assert choose_modified.choose(found, tolerance=0.0)[1] == 1


def test_summary_builds_from_real_runs(tmp_path: Path) -> None:
    outputs = tmp_path / "outputs"
    for name, method, exp in (
        ("tiny_e2_source", "source", ExperimentConfig()),
        ("tiny_e2_norm", "norm", ExperimentConfig()),
        ("tiny_e2_tent", "tent", ExperimentConfig()),
        ("tiny_e3_tent_bs1", "tent", ExperimentConfig(track_norm="features.4")),
        ("tiny_e5b_k2_bs1", "tent", ExperimentConfig(adapt_every=2)),
    ):
        config = _tiny_config(tmp_path / name, batch_size=1 if "bs1" in name else 8)
        config.adapt.method = method
        config.runtime.output_dir = outputs
        run_experiment(config, exp, name=name)
    out = subprocess.run(
        [sys.executable, str(ROOT / "analysis" / "summarize.py"), "--outputs", str(outputs), "--models", "tiny"],
        capture_output=True,
        text=True,
        check=True,
        cwd=ROOT,
    ).stdout
    assert "## E2 Main comparison" in out and "| tiny | TENT |" in out
    assert "Confidence shortcut" in out and "features.4" in out
    assert (outputs / "summary.md").is_file()
    pytest.importorskip("matplotlib")
    subprocess.run(
        [sys.executable, str(ROOT / "analysis" / "plots.py"), "--outputs", str(outputs), "--models", "tiny"],
        check=True,
        cwd=ROOT,
    )
    assert (outputs / "figures" / "e5b_update_every_k.png").is_file()


def test_tokens_bn_model_runs_through_the_analysis_hooks() -> None:
    from tnt_pytorch.bn_analysis import analyze_split

    class Tokens(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(3, 4)
            self.bn = nn.BatchNorm1d(4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            tokens = x.flatten(2).transpose(1, 2)
            return self.bn(self.proj(tokens).flatten(0, 1)).reshape(x.shape[0], -1, 4).mean(dim=1)

    model = Tokens().eval()
    loader = [(torch.randn(4, 3, 2, 2), torch.zeros(4)) for _ in range(2)]
    rows = analyze_split(model, loader, torch.device("cpu"), (1, 2, 4))
    assert rows[0]["values_per_image"] == 4 and rows[0]["noise_mean_b1"] >= rows[0]["noise_mean_b4"]
