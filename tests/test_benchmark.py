from pathlib import Path

import pytest
import yaml

from tests.helpers import write_imagenet_c
from tnt_pytorch.__main__ import main
from tnt_pytorch.config import AdaptConfig, Config, DataConfig, RuntimeConfig
from tnt_pytorch.evaluate import run_benchmark
from tnt_pytorch.models import ModelConfig


def _config(tmp_path: Path, *, method: str = "tent") -> Config:
    write_imagenet_c(tmp_path / "data")
    return Config(
        data=DataConfig(
            root=tmp_path / "data",
            corruptions=("fog",),
            severities=(5,),
            num_examples=4,
            batch_size=2,
        ),
        model=ModelConfig(source="tiny", pretrained=False, num_classes=10),
        adapt=AdaptConfig(method=method, optimizer="adam", lr=1e-2),
        runtime=RuntimeConfig(device="cpu", seed=3, output_dir=tmp_path / "outputs"),
    )


def test_benchmark_methods(tmp_path: Path) -> None:
    for method in ("source", "norm", "tent"):
        result = run_benchmark(_config(tmp_path / method, method=method))
        assert len(result.rows) == 1
        assert result.rows[0].metrics.examples == 4
        assert result.normalize == "imagenet"


def test_benchmark_is_reproducible(tmp_path: Path) -> None:
    config = _config(tmp_path)
    first = run_benchmark(config)
    second = run_benchmark(config)
    assert first.rows[0].metrics.to_dict() == second.rows[0].metrics.to_dict()
    assert first.rows[0].manifest == second.rows[0].manifest


def test_cli_eval_and_download_help(tmp_path: Path) -> None:
    config = _config(tmp_path)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config.to_dict()), encoding="utf-8")
    assert main(["eval", "--config", str(config_path)]) == 0
    run_dir = config.runtime.output_dir / "imagenet-c_weather_tent_seed3_fog_5"
    assert (run_dir / "results.json").is_file()
    with pytest.raises(SystemExit):
        main(["--help"])


def test_benchmark_writes_batch_and_adaptation_metadata(tmp_path: Path) -> None:
    config = _config(tmp_path)
    output = tmp_path / "batches"
    result = run_benchmark(config, output_dir=output, resume=False)
    journal = output / "batches.jsonl"
    assert journal.is_file()
    lines = [line for line in journal.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 2
    assert '"entropy"' in lines[0]
    assert '"seconds"' in lines[0]
    assert '"timestamp"' in lines[0]
    assert result.adaptation["adapted_parameter_share"] > 0
