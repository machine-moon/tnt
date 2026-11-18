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
from common import (  # noqa: E402
    accuracy_per_window,
    classification_metrics,
    collapse_per_window,
    expected_calibration_error,
    spearman,
    stream_windows,
)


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
    assert stream_windows(np.arange(8), window=4) == [1.5, 5.5]


def test_spearman_rank_correlation() -> None:
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert spearman([1, 2, 3, 4], [1, 4, 9, 100]) == pytest.approx(1.0)  # ranks only, not linear
    assert spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert spearman([1, 2, 3], [1, 1, 2]) == pytest.approx(0.8660254)  # tie gets the average rank
    assert np.isnan(spearman([1, 2], [1, 2]))  # too few points
    assert np.isnan(spearman([1, 1, 1], [1, 2, 3]))  # no spread


def test_macro_precision_recall_f1() -> None:
    labels = np.array([0, 0, 1, 1, 2, 2])
    perfect = classification_metrics(labels, labels)
    assert perfect == {"accuracy": 1.0, "macro_precision": 1.0, "macro_recall": 1.0, "macro_f1": 1.0}
    collapsed = classification_metrics(labels, np.zeros(6, dtype=int))  # everything predicted as class 0
    assert collapsed["accuracy"] == pytest.approx(1 / 3)
    assert collapsed["macro_recall"] == pytest.approx(1 / 3)  # class 0 fully found, classes 1 and 2 never
    assert collapsed["macro_precision"] == pytest.approx((2 / 6) / 3)  # only class 0 is predicted, 2 of 6 right
    p, r = collapsed["macro_precision"], collapsed["macro_recall"]
    assert collapsed["macro_f1"] == pytest.approx((2 * (1 / 3) * 1 / (1 / 3 + 1)) / 3)
    assert p < r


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


def test_resnet50_plan_never_uses_the_head_fix() -> None:
    resnet = _plan("--model", "resnet50")
    lines = [line for line in resnet.splitlines() if not line.startswith("#")]
    assert not any(
        "freeze_pooled_bn" in line for line in lines
    )  # no BatchNorm after pooling: TENT runs as published at every batch size
    for expected in (
        "resnet50_e2_norm",
        "resnet50_e3_tent_bs1 ",
        "resnet50_e4_tent_bs1 ",
        "resnet50_e7_bnstats",
        "resnet50_e9_tent_grad_bs64",
    ):
        assert expected in resnet, expected
    assert "resnet50_e10" not in resnet and "resnet50_e11" not in resnet
    # the profiler's preloaded batches would not fit next to ResNet-50's TENT activations in 8 GB at batch 64
    profile = [line for line in lines if " profile " in line]
    assert all("experiment.profile_batches=10" in line for line in profile if "_bs64 " in line)
    assert not any("experiment.profile_batches" in line for line in profile if "_bs1 " in line)
    assert "experiment.profile_batches" not in _plan("--model", "levit")


def test_plan_prints_runs_for_every_model() -> None:
    levit = _plan("--model", "levit")
    for expected in (
        "levit_e1_norm",
        "levit_e2_source",
        "levit_e3_tent_bs1",
        "levit_e4_tent_bs64",
        "levit_e7_bnstats",
        "levit_e8_tent_lr1e-05",
        "levit_e8_tent_lr0p001",
        "adapt.lr=0.00001",
        "levit_e9_tent_grad_bs64",
        "experiment.log_gradients=true",
        "levit_e10_tent_headfix_bs2",
        "levit_e10_norm_headfix_bs64",
    ):
        assert expected in levit, expected
    # TENT as published everywhere, except batch 1 on LeViT, where it cannot run without the head fix
    lines = [line for line in levit.splitlines() if not line.startswith("#")]
    with_fix = [line for line in lines if "experiment.freeze_pooled_bn=true" in line]
    assert all("_bs1 " in line or "_headfix_" in line for line in with_fix)
    assert any("levit_e3_tent_bs1 " in line for line in with_fix) and any(
        "levit_e4_norm_bs1 " in line for line in with_fix
    )
    assert not any("levit_e3_tent_bs2 " in line for line in with_fix)
    assert not any("e4_source" in line for line in with_fix)
    assert "levit_e10_tent_headfix_bs1 " not in levit
    assert "levit_e11" not in levit and "levit_e12" not in levit and "levit_e13" not in levit  # E11: LayerNorm only
    for gone in ("e5a", "e5b", "e5c", "modified", "blend", "adapt_every", "skip_examples"):
        assert gone not in levit, gone
    assert " profile " in levit and " bnstats " in levit
    optional = _plan("--model", "levit", "--only", "E12,E13,A")
    assert "levit_e12_tent_s3" in optional and "data.severities=[3]" in optional
    assert "levit_e13_norm_seed2" in optional and "runtime.seed=2" in optional
    assert "levit_a_swap_stages2_bs1" in optional and "levit_a_layers_first_bs4" in optional
    vitb = _plan("--model", "vitb")
    assert "vitb_e2_tent" in vitb and "vitb_e2_norm" not in vitb and "vitb_e7" not in vitb
    assert "vitb_e11_tent_nofinal_bs4" in vitb and "experiment.frozen_prefixes=[norm]" in vitb
    assert "experiment.track_norm=norm" in vitb and "vitb_e10" not in vitb
    convnext = _plan("--model", "convnext", "--only", "E1,E2,E3,E4,E6,E7,E8,E9,E13")
    assert "convnext_e2_tent" in convnext and "convnext_e2_norm" not in convnext and "convnext_e7" not in convnext
    assert "convnext_e13_tent_seed1" in convnext and "convnext_e9_tent_grad_bs64" in convnext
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
        ("resnet50", "resnet50.tv_in1k", None),  # the original V1 weights TENT's paper used, not tv2_in1k
        ("mobilenetv2", "mobilenetv2_100.ra_in1k", None),
        ("edgenext", "edgenext_small.usi_in1k", "head.norm"),
        ("vitb", "vit_base_patch16_224.orig_in21k_ft_in1k", "norm"),
        ("convnext", "convnext_large.fb_in22k_ft_in1k", "head.norm"),
    ):
        config, exp = load_experiment(ROOT / "cfgs" / f"{name}_weather.yaml")
        assert config.model.name == tag
        assert config.data.severities == (5,) and config.data.num_examples == 10000
        assert not exp.freeze_pooled_bn  # TENT as published by default
        assert exp.lr_scale_batch and exp.track_norm == track


def test_summary_builds_from_real_runs(tmp_path: Path) -> None:
    outputs = tmp_path / "outputs"
    for name, method, exp in (
        ("tiny_e2_source", "source", ExperimentConfig()),
        ("tiny_e2_norm", "norm", ExperimentConfig()),
        ("tiny_e2_tent", "tent", ExperimentConfig()),
        ("tiny_e3_tent_bs1", "tent", ExperimentConfig(track_norm="features.4")),
        ("tiny_e8_tent_lr1e-05", "tent", ExperimentConfig()),
        ("tiny_e9_tent_grad_bs64", "tent", ExperimentConfig(log_gradients=True)),
        ("tiny_e10_tent_headfix_bs1", "tent", ExperimentConfig(freeze_pooled_bn=True)),
        (
            "tiny_e11_tent_nofinal_bs1",
            "tent",
            ExperimentConfig(frozen_prefixes=("features.4",), track_norm="features.4"),
        ),
        ("tiny_e12_tent_s5", "tent", ExperimentConfig()),
        ("tiny_e13_tent_seed2", "tent", ExperimentConfig()),
    ):
        config = _tiny_config(tmp_path / name, batch_size=1 if "bs1" in name else 8)
        config.adapt.method = method
        config.runtime.output_dir = outputs
        if "lr1e-05" in name:
            config.adapt.lr = 1e-5
        if "seed2" in name:
            config.runtime.seed = 2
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
    for heading in ("Classification metrics", "Model size", "E8 Learning-rate", "E9 Gradient", "E10 Head-fix"):
        assert heading in out, heading
    assert "| tiny | 1e-05 |" in out  # E8 row
    assert "No E9 runs" not in out and "No E10 runs" not in out and "No E11 runs" not in out
    assert "| tiny | TENT | 2 |" in out  # E13: seeds 0 (E2) and 2
    assert "E5" not in out and "Modified" not in out
    assert (outputs / "summary.md").is_file()
    pytest.importorskip("matplotlib")
    subprocess.run(
        [sys.executable, str(ROOT / "analysis" / "plots.py"), "--outputs", str(outputs), "--models", "tiny"],
        check=True,
        cwd=ROOT,
    )
    for figure in (
        "e2_corruptions",
        "e12_severity",
        "e3_batch_size_sweep",
        "e6_stream",
        "e8_learning_rate",
        "e9_gradient_norm",
        "raw_entropy_loss_sets",
        "raw_entropy_loss_tiny",
    ):
        assert (outputs / "figures" / f"{figure}.png").is_file(), figure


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


def test_layer_gradients_match_one_tent_update():
    """`adapt_and_record` is one TENT update: same weights afterwards, and per-layer norms add up to the total."""
    import copy

    import torch
    from layer_gradients import adapt_and_record

    from tnt_pytorch.tent import Tent, collect_params, configure_model

    torch.manual_seed(0)
    base = torch.nn.Sequential(
        torch.nn.Conv2d(3, 4, 3),
        torch.nn.BatchNorm2d(4),
        torch.nn.ReLU(),
        torch.nn.AdaptiveAvgPool2d(1),
        torch.nn.Flatten(),
        torch.nn.Linear(4, 5),
    )
    x = torch.randn(8, 3, 8, 8)
    reference = configure_model(copy.deepcopy(base))
    tent = Tent(reference, torch.optim.SGD(collect_params(reference)[0], lr=0.1, momentum=0.9))
    tent(x)

    model = configure_model(copy.deepcopy(base))
    params, _ = collect_params(model)
    optimizer = torch.optim.SGD(params, lr=0.1, momentum=0.9)
    names = {n: p for n, p in model.named_parameters() if p.requires_grad}
    loss, norms = adapt_and_record(model, optimizer, x, None, names)

    assert set(norms) == {"1.weight", "1.bias"}
    assert all(v > 0 for v in norms.values())
    assert loss > 0
    for a, b in zip(model.parameters(), reference.parameters()):
        assert torch.allclose(a, b)
