import csv
from pathlib import Path

import pytest
import torch
import yaml

from tests.helpers import write_imagenet_c
from tnt_pytorch.__main__ import main as cli_main
from tnt_pytorch.device import seed_everything
from tnt_pytorch.experiments import (
    TRACE_FIELDS,
    ExperimentConfig,
    adapted_params,
    grid,
    load_best,
    load_experiment,
    main,
    run_grid,
)
from tnt_pytorch.models import ModelConfig, TinyCNN, build_model


def _write_config(tmp_path: Path, **experiment) -> Path:
    for corruption in ("fog", "snow"):
        for severity in (1, 2):
            write_imagenet_c(tmp_path / "data", corruption=corruption, severity=severity, images_per_class=5)
    data = {
        "data": {
            "root": str(tmp_path / "data"),
            "corruptions": ["fog", "snow"],
            "severities": [1, 2],
            "order": "shuffle",
            "batch_size": 4,
        },
        "model": {"source": "tiny", "pretrained": False, "num_classes": 10},
        "adapt": {"optimizer": "sgd", "lr": 0.00025},
        "runtime": {"device": "cpu", "output_dir": str(tmp_path / "ashwin-experiments")},
        "experiment": {"key": "tiny", "methods": ["without-tnt", "with-tnt"], "seeds": [46, 67], **experiment},
    }
    path = tmp_path / "tiny_weather.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_grid_layout_and_trace(tmp_path: Path) -> None:
    path = _write_config(tmp_path)
    assert main(["run", "--config", str(path)]) == 0
    root = tmp_path / "ashwin-experiments" / "tiny"
    assert (root / "config.yaml").is_file() and (root / "adapted_params.json").is_file()
    traces = sorted(root.rglob("trace.csv"))
    assert len(traces) == 2 * 2 * 2 * 2  # methods x seeds x corruptions x severities
    assert not list(root.rglob("*.partial"))
    leaf = root / "with-tnt" / "seed-46" / "fog" / "severity-1"
    assert (leaf / "best.pt").is_file()
    assert not (root / "without-tnt" / "seed-46" / "fog" / "severity-1" / "best.pt").exists()
    rows = _read(leaf / "trace.csv")
    assert tuple(rows[0]) == TRACE_FIELDS
    assert [int(row["step"]) for row in rows] == [0, 4, 8]  # 10 images in batches of 4
    times = [float(row["time"]) for row in rows]
    assert times == sorted(times) and any(t != int(t) for t in times)
    for row in rows:
        assert 0.0 <= float(row["acc"]) <= 100.0
        assert float(row["entropy"]) >= 0.0 and float(row["loss"]) >= 0.0


def test_resume_skips_finished_runs(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = _write_config(tmp_path)
    main(["run", "--config", str(path), "--seeds", "46", "--corruptions", "fog"])
    capsys.readouterr()
    main(["run", "--config", str(path), "--seeds", "46", "--corruptions", "fog"])
    assert "0 to run" in capsys.readouterr().out
    main(["run", "--config", str(path), "--seeds", "46", "--dry-run"])
    lines = capsys.readouterr().out.splitlines()
    assert sum(line.startswith("done") for line in lines) == 4 and sum(line.startswith("todo") for line in lines) == 4


def test_without_tent_is_seed_order_only_and_tent_changes_model(tmp_path: Path) -> None:
    config, exp = load_experiment(_write_config(tmp_path))
    exp.seeds = (46,)
    config.data.corruptions = ("fog",)
    config.data.severities = (1,)
    summaries = run_grid(config, exp, "tiny", log=lambda *_: None)
    by_method = {row["method"]: row for row in summaries}
    assert by_method["source"]["examples"] == by_method["tent"]["examples"] == 10
    leaf = Path(by_method["tent"]["dir"])
    adapted = load_best(TinyCNN(10), leaf / "best.pt")  # strict load into TENT's configuration
    seed_everything(config.runtime.seed)  # run_grid builds the starting model under this seed
    pretrained, _ = build_model(ModelConfig(source="tiny", pretrained=False, num_classes=10))
    assert not torch.equal(adapted.features[1].weight, pretrained.features[1].weight)  # TENT updated it
    assert torch.equal(adapted.features[0].weight, pretrained.features[0].weight)  # conv weights untouched


def test_every_run_starts_from_pretrained(tmp_path: Path) -> None:
    config, exp = load_experiment(_write_config(tmp_path))
    exp.methods = ("tent",)
    exp.seeds = (46,)
    config.data.corruptions = ("fog",)
    config.data.severities = (1, 2)
    run_grid(config, exp, "a", log=lambda *_: None)
    config.data.severities = (2,)
    run_grid(config, exp, "b", log=lambda *_: None)
    root = Path(config.runtime.output_dir)
    first = _read(root / "a" / "with-tnt" / "seed-46" / "fog" / "severity-2" / "trace.csv")
    alone = _read(root / "b" / "with-tnt" / "seed-46" / "fog" / "severity-2" / "trace.csv")
    for row_a, row_b in zip(first, alone):
        assert row_a["acc"] == row_b["acc"] and row_a["entropy"] == row_b["entropy"]


def test_grid_order_and_method_aliases(tmp_path: Path) -> None:
    config, exp = load_experiment(_write_config(tmp_path, methods=["source", "with-tnt"]))
    assert exp.methods == ("source", "tent")
    runs = grid(config, exp)
    assert len(runs) == 2 * 2 * 2 * 2 and runs[0].method == "source" and runs[-1].method == "tent"
    with pytest.raises(ValueError):
        load_experiment(_write_config(tmp_path, methods=["norm"]))


def test_adapted_params_counts_norm_affine(tmp_path: Path) -> None:
    params = adapted_params(TinyCNN(10), "tiny")
    assert params["adapted_parameters"] == 2 * (8 + 16)
    assert params["norm_layers"] == 2
    assert 0 < params["percent_of_total"] < 100
    assert cli_main(["params", "--config", str(_write_config(tmp_path))]) == 0


def test_default_configs_follow_the_plan() -> None:
    cfgs = Path(__file__).resolve().parents[1] / "cfgs"
    for name in ("resnet50", "levit", "vitb", "convnext"):
        config, exp = load_experiment(cfgs / f"{name}_weather.yaml")
        assert exp.key == name and exp.methods == ("source", "tent") and exp.seeds == (46, 67, 1101)
        assert config.data.corruptions == ("fog", "brightness", "snow", "frost")
        assert config.data.severities == (1, 2, 3, 4, 5) and config.data.num_examples is None
        assert config.data.batch_size == 64 and config.adapt.lr == 0.00025
        assert len(grid(config, exp)) == 2 * 3 * 4 * 5
        assert isinstance(ExperimentConfig(), ExperimentConfig)
