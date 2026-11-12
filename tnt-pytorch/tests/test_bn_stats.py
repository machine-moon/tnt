"""BatchNorm statistics modes (batch / source / blend), the head fix, the stage swap, and profiling."""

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


def _tent(
    model: nn.Module, mode: str = "batch", *, alpha: float = 0.0, freeze_pooled: bool = True, lr: float = 1e-2
) -> Tent:
    plan = plan_batchnorm(model, mode, alpha=alpha, freeze_pooled=freeze_pooled, input_shape=(3, 16, 16))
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


def test_source_mode_without_update_matches_eval_model() -> None:
    reference = pooled_head_cnn().eval()
    model = copy.deepcopy(reference)
    plan = plan_batchnorm(model, "source", input_shape=(3, 16, 16))
    configure_model(model)
    apply_batchnorm_plan(model, plan)
    x = torch.randn(3, 3, 16, 16)
    with torch.no_grad():
        assert torch.allclose(model(x), reference(x), atol=1e-6)


def _bn_pair(layer: nn.Module, alpha: float) -> tuple[nn.Module, nn.Module]:
    """(native train-mode layer, the same layer with blended statistics)."""
    torch.manual_seed(0)
    layer.running_mean.uniform_(-0.5, 0.5)
    layer.running_var.uniform_(0.5, 2.0)
    native = copy.deepcopy(layer).train()
    native.track_running_stats = False
    native.running_mean = native.running_var = None
    blended = copy.deepcopy(layer)
    model = nn.Sequential(blended)
    plan = plan_batchnorm(model, "blend", alpha=alpha, freeze_pooled=False, input_shape=(blended.num_features, 4, 4))
    configure_model(model)
    apply_batchnorm_plan(model, plan)
    return native, blended


def test_blend_alpha_zero_reproduces_plain_tent_exactly() -> None:
    reference = pooled_head_cnn()
    plain, blended = _tent(copy.deepcopy(reference)), _tent(copy.deepcopy(reference), "blend", alpha=0.0)
    x = torch.randn(4, 3, 16, 16)
    for _ in range(3):
        assert torch.equal(plain(x), blended(x))
    assert torch.equal(plain.model.state_dict()["features.1.weight"], blended.model.state_dict()["features.1.weight"])


def test_blended_forward_matches_batchnorm_values_and_gradients_at_the_limits() -> None:
    from tnt_pytorch.bn_stats import _blended_forward

    native, blended = _bn_pair(nn.BatchNorm2d(6), alpha=0.5)
    blended.blend_alpha.fill_(0.0)  # force the hand-written path to the alpha = 0 case
    x = torch.randn(3, 6, 5, 5, requires_grad=True)
    x2 = x.detach().clone().requires_grad_(True)
    out_native, out_blend = native(x), _blended_forward(blended, x2)
    assert torch.allclose(out_native, out_blend, atol=1e-5)
    out_native.square().sum().backward()
    out_blend.square().sum().backward()
    assert torch.allclose(x.grad, x2.grad, atol=1e-4)  # the gradient flows through the batch statistics too
    assert torch.allclose(native.weight.grad, blended.weight.grad, atol=1e-4)


def test_blend_uses_the_weighted_statistics() -> None:
    _, blended = _bn_pair(nn.BatchNorm1d(4), alpha=0.8)
    x = torch.randn(7, 4) * 3 + 1
    mean = 0.8 * blended.blend_source_mean + 0.2 * x.mean(0)
    var = 0.8 * blended.blend_source_var + 0.2 * x.var(0, unbiased=False)
    expected = (x - mean) / torch.sqrt(var + blended.eps) * blended.weight + blended.bias
    assert torch.allclose(blended(x), expected, atol=1e-5)
    single = blended(torch.randn(1, 4))  # batch 1 works: the training statistics keep the variance positive
    assert torch.isfinite(single).all()


def test_blend_alpha_one_is_source_and_works_with_timm_batchnormact() -> None:
    timm = pytest.importorskip("timm")
    reference = pooled_head_cnn().eval()
    model = copy.deepcopy(reference)
    plan = plan_batchnorm(model, "blend", alpha=1.0, input_shape=(3, 16, 16))
    configure_model(model)
    info = apply_batchnorm_plan(model, plan)
    assert info["blended_layers"] == 0 and info["fixed_statistics_layers"] == 2
    x = torch.randn(2, 3, 16, 16)
    with torch.no_grad():
        assert torch.allclose(model(x), reference(x), atol=1e-6)
    act = timm.layers.BatchNormAct2d(6, act_layer=nn.ReLU)
    native, blended = _bn_pair(act, alpha=0.5)
    out = blended(torch.randn(2, 6, 4, 4))
    assert (out >= 0).all()  # the activation after the normalization still runs


def test_blend_statistics_survive_reset_and_deepcopy() -> None:
    tent = _tent(pooled_head_cnn(), "blend", alpha=0.9)
    key = "features.1.blend_source_mean"
    start = tent.model.state_dict()[key].clone()
    tent(torch.randn(4, 3, 16, 16))
    tent.reset()
    assert torch.equal(tent.model.state_dict()[key], start)
    clone = copy.deepcopy(tent.model)
    x = torch.randn(2, 3, 16, 16)
    with torch.no_grad():
        assert torch.allclose(clone(x), tent.model(x))


def test_stage_swap_keeps_listed_layers_on_training_statistics() -> None:
    model = pooled_head_cnn()
    plan = plan_batchnorm(model, "batch", source_prefixes=("features",), input_shape=(3, 16, 16))
    configure_model(model)
    info = apply_batchnorm_plan(model, plan)
    assert not model.features[1].training and info["fixed_statistics_layers"] == 2  # features.1 + pooled head
    with pytest.raises(ValueError, match="matched no BatchNorm"):
        plan_batchnorm(pooled_head_cnn(), "batch", source_prefixes=("stages.9",), input_shape=(3, 16, 16))


def test_norm_baseline_takes_the_plan_before_its_reset_snapshot() -> None:
    model = pooled_head_cnn()
    plan = plan_batchnorm(model, "batch", input_shape=(3, 16, 16))
    normed = Norm(model, prepare=lambda configured: apply_batchnorm_plan(configured, plan))
    out = normed(torch.randn(1, 3, 16, 16))  # batch 1 works: the pooled layer uses training statistics
    assert out.shape == (1, 10)
    normed.reset()


def test_bad_mode_is_rejected() -> None:
    with pytest.raises(ValueError, match="bn_stats"):
        plan_batchnorm(pooled_head_cnn(), "ema")
    with pytest.raises(ValueError, match="alpha"):
        plan_batchnorm(pooled_head_cnn(), "blend", alpha=2.0)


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


def test_runner_uses_bn_plan_freezes_the_pooled_head_and_labels_variants(tmp_path: Path) -> None:
    config = _config(tmp_path, batch_size=1, source="custom")
    exp = ExperimentConfig(bn_stats="blend", bn_blend_alpha=0.9)
    result = run_experiment(config, exp)
    info = result["info"]
    assert info["bn_stats"] == "blend" and info["bn_blend_alpha"] == 0.9
    assert info["pooled_bn_layers"] == ["head_bn"]
    assert info["parameters"] == ["features.1.weight", "features.1.bias"]  # the head fix: head_bn not trained
    assert variant_label(config, exp) == "blend0.9"
    assert variant_label(config, ExperimentConfig(freeze_pooled_bn=False)) == "pooledbn-batch"
    norm_config = _config(tmp_path / "n", method="norm")
    assert variant_label(norm_config, ExperimentConfig(bn_stats="source")) == "norm+bn-source"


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


def test_profile_counts_only_updating_batches_with_adapt_every(tmp_path: Path) -> None:
    config = _config(tmp_path, batch_size=2)
    row = profile_experiment(config, ExperimentConfig(warmup_batches=1, profile_batches=4, adapt_every=2), name="k")[
        "row"
    ]
    assert row["updates"] == 2 and row["adapt_every"] == 2


def test_profile_source_method_reports_plain_timing(tmp_path: Path) -> None:
    config = _config(tmp_path, method="source")
    exp = ExperimentConfig(warmup_batches=1, profile_batches=2)
    row = profile_experiment(config, exp, name="p")["row"]
    assert row["plain_ms"] > 0 and "backward_ms" not in row
