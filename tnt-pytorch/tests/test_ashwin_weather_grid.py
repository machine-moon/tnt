import csv
import sys
from pathlib import Path

import torch
import yaml

from tests.helpers import write_imagenet_c
from tnt_pytorch.device import seed_everything
from tnt_pytorch.models import ModelConfig, TinyCNN, build_model

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import ashwin_weather_grid as grid  # noqa: E402


def _setup(tmp_path: Path) -> list[str]:
    for corruption in ("fog", "snow"):
        for severity in (1, 2):
            write_imagenet_c(tmp_path / "data", corruption=corruption, severity=severity, images_per_class=40)
    config = {
        "data": {"root": str(tmp_path / "data")},
        "model": {"source": "tiny", "pretrained": False, "num_classes": 10},
        "adapt": {"optimizer": "sgd", "lr": 0.00025, "momentum": 0.9},
        "runtime": {"device": "cpu"},
    }
    path = tmp_path / "tiny.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return [
        "--model",
        "levit",
        "--config",
        str(path),
        "--output",
        str(tmp_path / "out"),
        "--device",
        "cpu",
        "--workers",
        "0",
        "--seeds",
        "46,67",
        "--corruptions",
        "fog,snow",
        "--severities",
        "1,2",
    ]


def test_grid_layout_trace_and_resume(tmp_path: Path, capsys) -> None:
    args = _setup(tmp_path)
    assert grid.main(args) == 0
    root = tmp_path / "out" / "levit"
    assert (root / "config.yaml").is_file() and (root / "adapted_params.json").is_file()
    assert len(list(root.rglob("trace.csv"))) == 2 * 2 * 2 * 2 and not list(root.rglob("*.partial"))
    leaf = root / "with-tnt" / "seed-46" / "fog" / "severity-1"
    assert (leaf / "best.pt").is_file()
    assert not (root / "without-tnt" / "seed-46" / "fog" / "severity-1" / "best.pt").exists()
    with (leaf / "trace.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert tuple(rows[0]) == grid.TRACE_FIELDS
    assert [int(row["step"]) for row in rows] == [0, 64]  # 80 images at batch 64
    assert all(0 <= float(row["acc"]) <= 100 and float(row["entropy"]) >= 0 for row in rows)
    capsys.readouterr()
    grid.main(args)
    assert "0 to run" in capsys.readouterr().out


def test_best_pt_loads_and_differs_from_pretrained(tmp_path: Path) -> None:
    args = _setup(tmp_path) + ["--seeds", "46", "--corruptions", "fog", "--severities", "1"]
    grid.main(args)
    leaf = tmp_path / "out" / "levit" / "with-tnt" / "seed-46" / "fog" / "severity-1"
    adapted = grid.load_best(TinyCNN(10), leaf / "best.pt")
    seed_everything(0)
    pretrained, _ = build_model(ModelConfig(source="tiny", pretrained=False, num_classes=10))
    assert not torch.equal(adapted.features[1].weight, pretrained.features[1].weight)
    assert torch.equal(adapted.features[0].weight, pretrained.features[0].weight)


def test_default_configs_pin_the_checkpoints() -> None:
    for key, name in grid.MODELS.items():
        args = grid.parse_args(["--model", key])
        base, _ = grid.load_experiment(grid.PROJECT / f"cfgs/{key}_weather.yaml")
        assert base.model.name == name
        config = grid.plan_config(base, args)
        assert config.data.severities == (1, 2, 3, 4, 5) and config.data.num_examples is None
        assert config.data.batch_size == 64 and config.adapt.lr == 0.00025 and config.data.order == "shuffle"
        assert len(grid.grid(args)) == 2 * 3 * 4 * 5
