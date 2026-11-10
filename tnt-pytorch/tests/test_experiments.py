import csv
import math
from pathlib import Path

import numpy as np
import pytest
from torch import nn

from tests.helpers import write_imagenet_c
from tnt_pytorch import evaluate as evaluate_module
from tnt_pytorch.config import AdaptConfig, Config, DataConfig, RuntimeConfig
from tnt_pytorch.experiments import ExperimentConfig, load_experiment, run_experiment
from tnt_pytorch.models import ModelConfig
from tnt_pytorch.tent import collect_params, configure_model
from tnt_pytorch.tent_variants import restrict_trainable


def _config(
    tmp_path: Path,
    *,
    method: str = "tent",
    severities: tuple[int, ...] = (5,),
    corruptions: tuple[str, ...] = ("fog",),
    batch_size: int = 2,
) -> Config:
    for corruption in corruptions:
        for severity in severities:
            write_imagenet_c(tmp_path / "data", corruption=corruption, severity=severity, images_per_class=4)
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
        predictions = np.load(out / "predictions" / "fog_s5_loop0.npz")
        assert set(predictions.files) == {"indices", "labels", "preds", "entropy", "confidence"}
        assert len(predictions["preds"]) == 8
        # dataset indices are what let predictions line up across models and methods
        assert sorted(predictions["indices"].tolist()) == list(range(8))
        assert (out / "results.json").is_file() and (out / "config.yaml").is_file()


def test_saved_config_can_be_reloaded(tmp_path: Path) -> None:
    config = _config(tmp_path)
    exp = ExperimentConfig(entropy_fraction=0.4, trainable_prefixes=("features.4",))
    out = run_experiment(config, exp)["out_dir"]
    reloaded, reloaded_exp = load_experiment(out / "config.yaml")
    assert reloaded_exp.entropy_fraction == 0.4
    assert reloaded_exp.trainable_prefixes == ("features.4",)
    assert reloaded.adapt.method == "tent"


def test_same_seed_gives_identical_predictions(tmp_path: Path) -> None:
    first = run_experiment(_config(tmp_path / "a"), ExperimentConfig())["out_dir"]
    second = run_experiment(_config(tmp_path / "b"), ExperimentConfig())["out_dir"]
    a = np.load(first / "predictions" / "fog_s5_loop0.npz")
    b = np.load(second / "predictions" / "fog_s5_loop0.npz")
    assert a["indices"].tolist() == b["indices"].tolist()
    assert a["preds"].tolist() == b["preds"].tolist()


def test_entropy_filter_skips_every_batch_when_threshold_is_tiny(tmp_path: Path) -> None:
    config = _config(tmp_path)
    result = run_experiment(config, ExperimentConfig(entropy_fraction=1e-9))
    row = result["rows"][0]
    assert row["fraction_used"] == 0.0
    assert row["batches_skipped"] == row["batches"] == 4
    change = _read(result["out_dir"] / "layer_change.csv")
    assert all(float(item["abs_change"]) == 0.0 for item in change)  # nothing was updated


def test_entropy_filter_uses_everything_when_threshold_is_huge(tmp_path: Path) -> None:
    result = run_experiment(_config(tmp_path), ExperimentConfig(entropy_fraction=10.0))
    row = result["rows"][0]
    assert row["fraction_used"] == 1.0
    assert row["batches_skipped"] == 0
    change = _read(result["out_dir"] / "layer_change.csv")
    assert any(float(item["abs_change"]) > 0.0 for item in change)


def test_last_k_only_updates_selected_layers(tmp_path: Path) -> None:
    result = run_experiment(_config(tmp_path), ExperimentConfig(trainable_prefixes=("features.4",)))
    change = _read(result["out_dir"] / "layer_change.csv")
    assert {item["layer"] for item in change} == {"features.4"}
    assert len(result["info"]["parameters"]) == 2
    assert any(float(item["abs_change"]) > 0.0 for item in change)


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


def test_restrict_trainable_rejects_typos() -> None:
    model = configure_model(nn.Sequential(nn.BatchNorm1d(3)))
    with pytest.raises(ValueError, match="matched no"):
        restrict_trainable(model, ["layer9"])


def test_episodic_resets_every_item_and_continual_resets_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []
    real = evaluate_module.reset
    monkeypatch.setattr(evaluate_module, "reset", lambda runner: (calls.append(1), real(runner))[1])

    episodic = _config(tmp_path / "e", severities=(5, 4))
    run_experiment(episodic, ExperimentConfig())
    assert len(calls) == 2  # one per (corruption, severity) item; the first doubles as the initial reset

    calls.clear()
    continual = _config(tmp_path / "c", severities=(5, 4))
    result = run_experiment(continual, ExperimentConfig(continual=True, loops=3))
    assert len(calls) == 1
    assert [row["loop"] for row in result["rows"]] == [0, 0, 1, 1, 2, 2]
    assert (result["out_dir"] / "predictions" / "fog_s5_loop2.npz").is_file()


def test_continual_keeps_adapted_weights_between_items(tmp_path: Path) -> None:
    result = run_experiment(_config(tmp_path, severities=(5, 4)), ExperimentConfig(continual=True, loops=2))
    change = _read(result["out_dir"] / "layer_change.csv")
    last = [item for item in change if item["loop"] == "1" and item["severity"] == "4" and item["param"] == "weight"]
    first = [item for item in change if item["loop"] == "0" and item["severity"] == "5" and item["param"] == "weight"]
    # drift is cumulative from the source weights, so it is not smaller at the end of the stream
    assert sum(float(i["abs_change"]) for i in last) >= sum(float(i["abs_change"]) for i in first)


def test_lr_scaling_with_batch_size(tmp_path: Path) -> None:
    config = _config(tmp_path, batch_size=4)
    result = run_experiment(config, ExperimentConfig(lr_scale_batch=True, reference_batch_size=64))
    assert math.isclose(result["rows"][0]["lr"], 1e-2 * 4 / 64)


def test_loops_require_continual() -> None:
    with pytest.raises(ValueError, match="continual"):
        ExperimentConfig(loops=2).validate()


def test_overrides_and_unknown_fields(tmp_path: Path) -> None:
    path = tmp_path / "c.yaml"
    path.write_text(
        "data: {root: data}\nmodel: {source: tiny, pretrained: false, num_classes: 10}\n"
        "adapt: {method: tent}\nruntime: {device: cpu}\n",
        encoding="utf-8",
    )
    config, exp = load_experiment(
        path, ["adapt.method=norm", "data.batch_size=8", "experiment.trainable_prefixes=[a, b]", "experiment.loops=1"]
    )
    assert config.adapt.method == "norm" and config.data.batch_size == 8
    assert exp.trainable_prefixes == ("a", "b")
    with pytest.raises(ValueError, match="unknown experiment"):
        load_experiment(path, ["experiment.nope=1"])
    with pytest.raises(ValueError, match="key=value"):
        load_experiment(path, ["justakey"])


def test_levit_last_k_prefixes_exist() -> None:
    timm = pytest.importorskip("timm")
    model = configure_model(timm.create_model("levit_256", pretrained=False))
    _, all_names = collect_params(model)
    for prefixes in (("stages.2", "head", "head_dist"), ("stages.1", "stages.2", "head", "head_dist")):
        fresh = configure_model(timm.create_model("levit_256", pretrained=False))
        params, names = restrict_trainable(fresh, prefixes)
        assert 0 < len(names) < len(all_names)
        assert all(p.requires_grad for p in params)


def test_empty_stream_is_an_error_not_a_zero_accuracy_result(tmp_path: Path) -> None:
    config = _config(tmp_path, batch_size=64)
    config.data.drop_last = True
    with pytest.raises(ValueError, match="no batches"):
        run_experiment(config, ExperimentConfig())


def test_come_opinion_is_a_valid_distribution_and_survives_negative_logits() -> None:
    import torch

    from tnt_pytorch.tent_variants import come_loss, come_opinion

    logits = torch.tensor([[5.0, -3.0, 0.5, -10.0], [-1.0, -2.0, -3.0, -4.0], [30.0, 29.0, -50.0, 0.0]])
    belief, uncertainty = come_opinion(logits)
    assert torch.isfinite(belief).all() and torch.isfinite(uncertainty).all()
    assert (belief >= 0).all() and (uncertainty > 0).all()
    assert torch.allclose(belief.sum(dim=1) + uncertainty.squeeze(1), torch.ones(3), atol=1e-6)
    assert torch.isfinite(come_loss(logits)).all()
    assert torch.allclose(uncertainty[1], torch.ones(1))  # no positive logit: all mass on "unknown"
    assert come_loss(logits)[1] < 1e-6  # ... which has zero entropy


def test_come_logit_norm_blocks_gradient_through_the_norm() -> None:
    import torch

    from tnt_pytorch.tent_variants import come_opinion

    logits = torch.tensor([[2.0, 1.0, 0.5]], requires_grad=True)
    _, uncertainty = come_opinion(logits)
    uncertainty.sum().backward()
    assert logits.grad is not None
    # moving the logits along themselves (changing only their norm) must not change u through the gradient
    assert abs(float((logits.grad * logits.detach()).sum())) < 1e-5


def test_come_objective_runs_and_changes_adaptation(tmp_path: Path) -> None:
    config = _config(tmp_path / "t")
    plain = run_experiment(config, ExperimentConfig())
    come = run_experiment(_config(tmp_path / "c"), ExperimentConfig(objective="come"))
    assert come["rows"][0]["variant"] == "come"
    assert math.isfinite(come["rows"][0]["error"])
    change = _read(come["out_dir"] / "layer_change.csv")
    assert any(float(item["abs_change"]) > 0.0 for item in change)
    assert plain["rows"][0]["variant"] == "full"


def test_come_cannot_be_combined_with_the_entropy_filter() -> None:
    with pytest.raises(ValueError, match="cannot be combined"):
        ExperimentConfig(objective="come", entropy_fraction=0.4).validate()
    with pytest.raises(ValueError, match="objective"):
        ExperimentConfig(objective="nope").validate()


def test_adapt_every_skips_updates_between_adapting_batches(tmp_path: Path) -> None:
    every = run_experiment(_config(tmp_path / "e"), ExperimentConfig(adapt_every=4))
    always = run_experiment(_config(tmp_path / "a"), ExperimentConfig())
    assert every["rows"][0]["variant"] == "every4"
    change_every = sum(float(i["abs_change"]) for i in _read(every["out_dir"] / "layer_change.csv"))
    change_always = sum(float(i["abs_change"]) for i in _read(always["out_dir"] / "layer_change.csv"))
    assert 0.0 < change_every < change_always  # 1 of 4 batches adapts, so the weights move less
    with pytest.raises(ValueError, match="adapt_every"):
        ExperimentConfig(adapt_every=0).validate()
