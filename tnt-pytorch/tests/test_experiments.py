import csv
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from tests.helpers import write_imagenet_c
from tnt_pytorch.config import AdaptConfig, Config, DataConfig, RuntimeConfig
from tnt_pytorch.evaluate import split_dataset
from tnt_pytorch.experiments import ExperimentConfig, load_experiment, run_experiment, variant_label
from tnt_pytorch.models import ModelConfig, build_model
from tnt_pytorch.tent import collect_params, configure_model
from tnt_pytorch.tent_variants import restrict_trainable


def _config(
    tmp_path: Path,
    *,
    method: str = "tent",
    severities: tuple[int, ...] = (5,),
    corruptions: tuple[str, ...] = ("fog",),
    batch_size: int = 2,
    images_per_class: int = 4,
) -> Config:
    for corruption in corruptions:
        for severity in severities:
            write_imagenet_c(
                tmp_path / "data", corruption=corruption, severity=severity, images_per_class=images_per_class
            )
    return Config(
        data=DataConfig(
            root=tmp_path / "data",
            corruptions=corruptions,
            severities=severities,
            batch_size=batch_size,
            order="shuffle",
        ),
        model=ModelConfig(source="tiny", pretrained=False, num_classes=10),
        adapt=AdaptConfig(method=method, optimizer="sgd", lr=1e-2),
        runtime=RuntimeConfig(device="cpu", seed=1, output_dir=tmp_path / "out"),
    )


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_all_methods_write_cost_predictions_and_metrics(tmp_path: Path) -> None:
    for method in ("source", "norm", "tent"):
        config = _config(tmp_path / method, method=method)
        out = run_experiment(config, ExperimentConfig())["out_dir"]
        rows = _read(out / "metrics.csv")
        assert len(rows) == 1
        assert int(rows[0]["examples"]) == 8
        assert float(rows[0]["mean_batch_ms"]) > 0
        assert rows[0]["method"] == method
        assert 0.0 < float(rows[0]["collapse_rate"]) <= 1.0
        assert 0.0 < float(rows[0]["mean_confidence"]) <= 1.0
        predictions = np.load(out / "predictions" / "fog_s5.npz")
        assert set(predictions.files) == {"indices", "labels", "preds", "entropy", "confidence", "loss"}
        assert len(predictions["preds"]) == 8
        loss, confidence = predictions["loss"], predictions["confidence"]
        assert (loss >= 0).all()
        # where the prediction is right, the loss is -ln(confidence): both read the true class's probability
        right = predictions["preds"] == predictions["labels"]
        assert np.allclose(loss[right], -np.log(confidence[right]), atol=1e-4)
        # dataset indices are what let predictions line up across models and methods
        assert sorted(predictions["indices"].tolist()) == list(range(8))
        assert (out / "results.json").is_file() and (out / "config.yaml").is_file()


def test_collapse_rate_is_the_share_of_the_most_common_prediction(tmp_path: Path) -> None:
    result = run_experiment(_config(tmp_path, method="source"), ExperimentConfig())
    predictions = np.load(result["out_dir"] / "predictions" / "fog_s5.npz")
    _, counts = np.unique(predictions["preds"], return_counts=True)
    assert result["rows"][0]["collapse_rate"] == pytest.approx(counts.max() / counts.sum())


def test_saved_config_can_be_reloaded(tmp_path: Path) -> None:
    config = _config(tmp_path)
    exp = ExperimentConfig(freeze_pooled_bn=False, log_gradients=True, frozen_prefixes=("features.4",))
    out = run_experiment(config, exp)["out_dir"]
    reloaded, reloaded_exp = load_experiment(out / "config.yaml")
    assert reloaded_exp.freeze_pooled_bn is False and reloaded_exp.log_gradients is True
    assert reloaded_exp.frozen_prefixes == ("features.4",)
    assert reloaded.adapt.method == "tent"


def test_same_seed_gives_identical_predictions(tmp_path: Path) -> None:
    first = run_experiment(_config(tmp_path / "a"), ExperimentConfig())["out_dir"]
    second = run_experiment(_config(tmp_path / "b"), ExperimentConfig())["out_dir"]
    a = np.load(first / "predictions" / "fog_s5.npz")
    b = np.load(second / "predictions" / "fog_s5.npz")
    assert a["indices"].tolist() == b["indices"].tolist()
    assert a["preds"].tolist() == b["preds"].tolist()


def test_test_and_tuning_subsets_are_disjoint(tmp_path: Path) -> None:
    config = _config(tmp_path, images_per_class=10)  # 20 images
    model, spec = build_model(config.model)
    config.data.num_examples = 12
    test = split_dataset(config, spec, "fog", 5)
    config.data.skip_examples, config.data.num_examples = 12, 8
    tuning = split_dataset(config, spec, "fog", 5)
    assert len(test) == 12 and len(tuning) == 8
    assert not set(test.indices.tolist()) & set(tuning.indices.tolist())
    assert sorted(test.indices.tolist() + tuning.indices.tolist()) == list(range(20))
    assert "skip=12" in tuning.manifest
    config.data.skip_examples = 20
    with pytest.raises(ValueError, match="leaves no images"):
        split_dataset(config, spec, "fog", 5)


def test_layer_selection_trains_only_the_chosen_layers(tmp_path: Path) -> None:
    only = run_experiment(_config(tmp_path / "o"), ExperimentConfig(trainable_prefixes=("features.4",)))
    assert only["info"]["parameters"] == ["features.4.weight", "features.4.bias"]
    frozen = run_experiment(_config(tmp_path / "f"), ExperimentConfig(frozen_prefixes=("features.4",)))
    assert frozen["info"]["parameters"] and not any(n.startswith("features.4.") for n in frozen["info"]["parameters"])


def test_restrict_trainable_matches_whole_components() -> None:
    wrapper = nn.Module()
    wrapper.blocks = nn.ModuleList([nn.Sequential(nn.LayerNorm(4)) for _ in range(12)])
    wrapper.norm = nn.LayerNorm(4)
    configure_model(wrapper)
    params, names = restrict_trainable(wrapper, ["blocks.1", "norm"])
    assert sorted(names) == ["blocks.1.0.bias", "blocks.1.0.weight", "norm.bias", "norm.weight"]  # not blocks.10 / .11
    assert len(params) == 4
    _, still = collect_params(wrapper)
    assert sum(1 for p in wrapper.parameters() if p.requires_grad) == 4
    assert len(still) == 2 * 13
    fresh = nn.Module()
    fresh.blocks = nn.ModuleList([nn.Sequential(nn.LayerNorm(4)) for _ in range(3)])
    fresh.norm = nn.LayerNorm(4)
    configure_model(fresh)
    _, names = restrict_trainable(fresh, None, ["norm"])  # "all except the final norm"
    assert len(names) == 6 and not any(name.startswith("norm.") for name in names)


def test_restrict_trainable_rejects_typos() -> None:
    model = configure_model(nn.Sequential(nn.BatchNorm1d(3)))
    with pytest.raises(ValueError, match="matched no"):
        restrict_trainable(model, ["layer9"])
    with pytest.raises(ValueError, match="matched no"):
        restrict_trainable(model, None, ["layer9"])
    with pytest.raises(ValueError, match="no parameters"):
        restrict_trainable(model, None, ["0"])


def test_lr_scaling_with_batch_size(tmp_path: Path) -> None:
    config = _config(tmp_path, batch_size=4)
    result = run_experiment(config, ExperimentConfig(lr_scale_batch=True, reference_batch_size=64))
    assert math.isclose(result["rows"][0]["lr"], 1e-2 * 4 / 64)


def test_overrides_and_unknown_fields(tmp_path: Path) -> None:
    path = tmp_path / "c.yaml"
    path.write_text(
        "data: {root: data}\nmodel: {source: tiny, pretrained: false, num_classes: 10}\n"
        "adapt: {method: tent}\nruntime: {device: cpu}\n",
        encoding="utf-8",
    )
    config, exp = load_experiment(
        path,
        [
            "adapt.method=norm",
            "data.batch_size=8",
            "data.skip_examples=10000",
            "experiment.bn_source_prefixes=[a, b]",
            "experiment.log_gradients=true",
        ],
    )
    assert config.adapt.method == "norm" and config.data.batch_size == 8 and config.data.skip_examples == 10000
    assert exp.bn_source_prefixes == ("a", "b") and exp.log_gradients is True
    for raw, expected in (("1e-5", 1e-5), ("2.5E-4", 2.5e-4), ("0.00005", 5e-5)):
        assert load_experiment(path, [f"adapt.lr={raw}"])[0].adapt.lr == expected  # YAML alone reads 1e-5 as text
    with pytest.raises(ValueError, match="unknown experiment"):
        load_experiment(path, ["experiment.objective=come"])  # removed with the COME plan
    with pytest.raises(ValueError, match="unknown experiment"):
        load_experiment(path, ["experiment.bn_blend_alpha=0.9"])  # removed with the modifications
    with pytest.raises(ValueError, match="key=value"):
        load_experiment(path, ["justakey"])


def test_validation_and_labels(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="trainable_prefixes"):
        ExperimentConfig(trainable_prefixes=()).validate()
    with pytest.raises(ValueError, match="profile_batches"):
        ExperimentConfig(profile_batches=0).validate()
    config = _config(tmp_path)
    assert variant_label(config, ExperimentConfig()) == "full"
    assert variant_label(config, ExperimentConfig(frozen_prefixes=("norm",))) == "frozen:norm"
    config.adapt.method = "norm"
    assert variant_label(config, ExperimentConfig(bn_source_prefixes=("stages.2",))) == "norm+src:stages.2"


def test_plan_prefixes_exist_in_the_real_models() -> None:
    timm = pytest.importorskip("timm")
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import plan

    from tnt_pytorch.bn_stats import plan_batchnorm

    names = {
        "levit": "levit_256",
        "resnet50": "resnet50",
        "mobilenetv2": "mobilenetv2_100",
        "edgenext": "edgenext_small",
    }
    for key, timm_name in names.items():
        spec = plan.MODELS[key]
        for include, exclude in ((spec.last_stage, ()), (None, spec.last_stage), (spec.first_stage, ())):
            model = configure_model(timm.create_model(timm_name, pretrained=False))
            params, _ = restrict_trainable(model, include, exclude)
            assert params
        if spec.final_norm:
            restrict_trainable(configure_model(timm.create_model(timm_name, pretrained=False)), None, [spec.final_norm])
        if spec.swap_stages:
            model = timm.create_model(timm_name, pretrained=False).eval()
            for stage in spec.swap_stages:
                plan_batchnorm(model, source_prefixes=(stage,), freeze_pooled=False)


def test_empty_stream_is_an_error_not_a_zero_accuracy_result(tmp_path: Path) -> None:
    config = _config(tmp_path, batch_size=64)
    config.data.drop_last = True
    with pytest.raises(ValueError, match="no batches"):
        run_experiment(config, ExperimentConfig())


def test_gradient_log_records_every_update_and_matches_a_manual_step(tmp_path: Path) -> None:
    logged = run_experiment(_config(tmp_path / "g"), ExperimentConfig(log_gradients=True))
    plain = run_experiment(_config(tmp_path / "p"), ExperimentConfig())
    row = logged["rows"][0]
    saved = np.load(logged["out_dir"] / "predictions" / "fog_s5.npz")
    assert len(saved["grad_norm"]) == len(saved["update_norm"]) == len(saved["batch_sizes"]) == 4
    assert (saved["grad_norm"] > 0).all() and (saved["update_norm"] > 0).all()
    assert row["grad_norm_first"] == pytest.approx(saved["grad_norm"][0])
    assert row["grad_norm_max"] == pytest.approx(saved["grad_norm"].max())
    # logging only observes: predictions are identical with and without it
    assert np.array_equal(saved["preds"], np.load(plain["out_dir"] / "predictions" / "fog_s5.npz")["preds"])
    assert math.isnan(plain["rows"][0]["grad_norm_mean"])
    # source and norm have no updates to log
    source = run_experiment(_config(tmp_path / "s", method="source"), ExperimentConfig(log_gradients=True))
    assert math.isnan(source["rows"][0]["grad_norm_mean"])


def test_gradient_log_first_step_matches_the_gradient_norm() -> None:
    """The first update of plain SGD (no momentum history yet) moves the parameters by lr * |grad|."""
    from tnt_pytorch.measure import GradientLog
    from tnt_pytorch.tent import Tent

    torch.manual_seed(0)
    model = configure_model(nn.Sequential(nn.Linear(4, 6), nn.BatchNorm1d(6), nn.Linear(6, 3)))
    params, _ = collect_params(model)
    optimizer = torch.optim.SGD(params, lr=0.1, momentum=0.9)
    log = GradientLog(optimizer)
    Tent(model, optimizer)(torch.randn(8, 4))
    assert len(log.grad_norms) == 1
    assert log.update_norms[0] == pytest.approx(0.1 * log.grad_norms[0], rel=1e-5)
    log.remove()


def test_track_norm_logs_the_scale_and_rejects_non_norm_layers(tmp_path: Path) -> None:
    result = run_experiment(_config(tmp_path), ExperimentConfig(track_norm="features.4"))
    row = result["rows"][0]
    assert row["track_norm"] == "features.4"
    assert math.isfinite(row["probe_first"]) and math.isfinite(row["probe_last"])
    saved = np.load(result["out_dir"] / "predictions" / "fog_s5.npz")
    assert saved["batch_sizes"].tolist() == [2, 2, 2, 2]
    with pytest.raises(ValueError, match="track_norm"):
        run_experiment(_config(tmp_path / "x"), ExperimentConfig(track_norm="features.0"))
