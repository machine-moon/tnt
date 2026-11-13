"""The head fix, the stage swap, TENT left unchanged on every other layer, and profiling."""

from __future__ import annotations

import copy
import csv
import json
from pathlib import Path

import pytest
import torch
from torch import nn

from tests.helpers import write_imagenet_c
from tnt_pytorch.bn_stats import apply_batchnorm_plan, find_pooled_batchnorms, plan_batchnorm
from tnt_pytorch.config import AdaptConfig, Config, DataConfig, RuntimeConfig
from tnt_pytorch.experiments import ExperimentConfig, profile_experiment, run_experiment, variant_label
from tnt_pytorch.measure import PhaseTimer
from tnt_pytorch.models import ModelConfig
from tnt_pytorch.norm import Norm
from tnt_pytorch.tent import Tent, collect_params, configure_model


class PooledHeadCNN(nn.Module):
    """Like LeViT's heads: BatchNorm on the pooled feature vector, then the classifier."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(8),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.head_bn = nn.BatchNorm1d(8)
        self.classifier = nn.Linear(8, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.head_bn(self.features(x)))


class TokenBNModel(nn.Module):
    """BatchNorm1d on [batch * tokens, channels], as in LeViT's attention blocks: not pooled."""

    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(3, 4)
        self.bn = nn.BatchNorm1d(4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = x.flatten(2).transpose(1, 2)  # [B, H*W, 3]
        y = self.bn(self.proj(tokens).flatten(0, 1)).reshape(x.shape[0], -1, 4)
        return y.mean(dim=1)


def pooled_head_cnn() -> nn.Module:
    torch.manual_seed(0)
    model = PooledHeadCNN()
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.running_mean.uniform_(-0.2, 0.2)
            module.running_var.uniform_(0.5, 1.5)
            module.weight.data.uniform_(0.5, 1.5)
            module.bias.data.uniform_(-0.2, 0.2)
    return model


def _tent(model: nn.Module, *, freeze_pooled: bool = True, lr: float = 1e-2) -> Tent:
    plan = plan_batchnorm(model, freeze_pooled=freeze_pooled, input_shape=(3, 16, 16))
    configure_model(model)
    apply_batchnorm_plan(model, plan)
    params, _ = collect_params(model)
    return Tent(model, torch.optim.SGD(params, lr=lr, momentum=0.9))


def test_pooled_detection_finds_head_but_not_token_batchnorm() -> None:
    assert find_pooled_batchnorms(pooled_head_cnn(), (3, 16, 16)) == ["head_bn"]
    assert find_pooled_batchnorms(TokenBNModel(), (3, 4, 4)) == []


def test_pooled_fix_makes_batch_one_work() -> None:
    x = torch.randn(1, 3, 16, 16)
    with pytest.raises(ValueError, match="Expected more than 1 value per channel"):
        _tent(pooled_head_cnn(), freeze_pooled=False)(x)
    out = _tent(pooled_head_cnn(), freeze_pooled=True)(x)
    assert out.shape == (1, 10) and torch.isfinite(out).all()


def test_batch_two_collapses_pooled_features_without_fix() -> None:
    bn = nn.BatchNorm1d(5).train()
    out = bn(torch.randn(2, 5)).detach()
    assert torch.allclose(out.abs(), torch.ones_like(out), atol=1e-2)


def test_plan_leaves_tent_unchanged_on_every_other_layer() -> None:
    """Without pooled layers or a stage swap, the plan is a no-op: results equal plain TENT exactly."""

    class NoPooled(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            torch.manual_seed(0)
            self.features = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.BatchNorm2d(8), nn.ReLU())
            self.classifier = nn.Linear(8, 10)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.classifier(self.features(x).mean(dim=(2, 3)))

    reference = NoPooled()
    plain_model = configure_model(copy.deepcopy(reference))
    params, _ = collect_params(plain_model)
    plain = Tent(plain_model, torch.optim.SGD(params, lr=1e-2, momentum=0.9))
    planned = _tent(copy.deepcopy(reference))
    x = torch.randn(4, 3, 16, 16)
    for _ in range(3):
        assert torch.equal(plain(x), planned(x))
    key = "features.1.weight"
    assert torch.equal(plain.model.state_dict()[key], planned.model.state_dict()[key])


def test_stage_swap_keeps_listed_layers_on_training_statistics() -> None:
    model = pooled_head_cnn()
    plan = plan_batchnorm(model, source_prefixes=("features",), input_shape=(3, 16, 16))
    configure_model(model)
    info = apply_batchnorm_plan(model, plan)
    assert not model.features[1].training and info["fixed_statistics_layers"] == 2  # features.1 + pooled head
    with pytest.raises(ValueError, match="matched no BatchNorm"):
        plan_batchnorm(pooled_head_cnn(), source_prefixes=("stages.9",), input_shape=(3, 16, 16))


def test_norm_baseline_takes_the_plan_before_its_reset_snapshot() -> None:
    model = pooled_head_cnn()
    plan = plan_batchnorm(model, input_shape=(3, 16, 16))
    normed = Norm(model, prepare=lambda configured: apply_batchnorm_plan(configured, plan))
    out = normed(torch.randn(1, 3, 16, 16))  # batch 1 works: the pooled layer uses training statistics
    assert out.shape == (1, 10)
    normed.reset()


def test_phase_timer_records_every_phase() -> None:
    timer = PhaseTimer()
    tent = _tent(pooled_head_cnn())
    tent.on_phase = timer
    for _ in range(3):
        tent(torch.randn(2, 3, 16, 16))
    summary = timer.summary()
    assert summary["timed_batches"] == 3 and summary["updates"] == 3
    assert all(summary[f"{phase}_ms"] >= 0 for phase in ("forward", "loss", "backward", "step"))
    assert summary["step_total_ms"] > 0


def _config(tmp_path: Path, *, method: str = "tent", batch_size: int = 2, source: str = "tiny") -> Config:
    write_imagenet_c(tmp_path / "data", corruption="fog", severity=5, images_per_class=8)
    model = (
        ModelConfig(source="custom", factory="tests.test_bn_stats:pooled_head_cnn", pretrained=False, num_classes=10)
        if source == "custom"
        else ModelConfig(source="tiny", pretrained=False, num_classes=10)
    )
    return Config(
        data=DataConfig(root=tmp_path / "data", corruptions=("fog",), severities=(5,), batch_size=batch_size),
        model=model,
        adapt=AdaptConfig(method=method, optimizer="sgd", lr=1e-2),
        runtime=RuntimeConfig(device="cpu", seed=1, output_dir=tmp_path / "out"),
    )


def test_runner_freezes_the_pooled_head_and_labels_variants(tmp_path: Path) -> None:
    config = _config(tmp_path, batch_size=1, source="custom")
    exp = ExperimentConfig(freeze_pooled_bn=True)
    result = run_experiment(config, exp)
    info = result["info"]
    assert info["pooled_bn_layers"] == ["head_bn"] and info["fixed_statistics_layers"] == 1
    assert info["parameters"] == ["features.1.weight", "features.1.bias"]  # the head fix: head_bn not trained
    assert info["model_size"]["norm_layers_by_type"] == {"BatchNorm1d": 1, "BatchNorm2d": 1}
    assert variant_label(config, exp) == "headfix"
    assert variant_label(config, ExperimentConfig()) == "full"  # the default: TENT as published
    norm_config = _config(tmp_path / "n", method="norm")
    assert variant_label(norm_config, ExperimentConfig(bn_source_prefixes=("features",))) == "norm+src:features"


def test_tent_as_published_fails_at_batch_one_without_the_head_fix(tmp_path: Path) -> None:
    """The default (TENT as published) cannot run on BatchNorm after pooling at batch 1; the head fix can."""
    config = _config(tmp_path, batch_size=1, source="custom")
    with pytest.raises(ValueError, match="Expected more than 1 value per channel"):
        run_experiment(config, ExperimentConfig())
    fixed = run_experiment(
        _config(tmp_path / "f", batch_size=1, source="custom"), ExperimentConfig(freeze_pooled_bn=True)
    )
    assert fixed["info"]["pooled_bn_layers"] == ["head_bn"]
    # at batch 2 TENT as published runs, with the pooled layer on batch statistics and trained
    published = run_experiment(_config(tmp_path / "p", batch_size=2, source="custom"), ExperimentConfig())
    assert published["info"]["pooled_bn_layers"] == []
    assert "head_bn.weight" in published["info"]["parameters"]


def test_profile_writes_three_timings_and_memory_split(tmp_path: Path) -> None:
    config = _config(tmp_path, batch_size=2)
    exp = ExperimentConfig(warmup_batches=1, profile_batches=3)
    result = profile_experiment(config, exp, name="profile")
    row = result["row"]
    for key in ("plain_ms", "adaptive_prediction_ms", "adapt_total_ms", "forward_ms", "backward_ms", "step_ms"):
        assert row[key] > 0, key
    assert row["updates"] == 3
    assert row["optimizer_state_mb"] > 0  # SGD momentum buffers exist after the timed steps
    with (result["out_dir"] / "profile.csv").open(newline="", encoding="utf-8") as handle:
        assert len(list(csv.DictReader(handle))) == 1
    saved = json.loads((result["out_dir"] / "profile.json").read_text(encoding="utf-8"))
    assert saved["profile"]["timed_batches"] == 3


def test_profile_source_method_reports_plain_timing(tmp_path: Path) -> None:
    config = _config(tmp_path, method="source")
    exp = ExperimentConfig(warmup_batches=1, profile_batches=2)
    row = profile_experiment(config, exp, name="p")["row"]
    assert row["plain_ms"] > 0 and "backward_ms" not in row
