import numpy as np
import torch

from tnt_pytorch.metrics import MetricAccumulator


def test_metrics_accuracy_and_weighted_f1() -> None:
    metrics = MetricAccumulator(num_classes=3)
    logits = torch.tensor(
        [
            [10.0, 0.0, 0.0],
            [0.0, 10.0, 0.0],
            [10.0, 0.0, 0.0],
            [0.0, 0.0, 10.0],
        ]
    )
    targets = torch.tensor([0, 1, 1, 2])
    metrics.update(logits, targets, torch.tensor(0.5), torch.tensor(0.25))
    values = metrics.to_dict()
    assert values["examples"] == 4
    assert values["accuracy"] == 0.75
    assert values["error"] == 0.25
    assert 0.0 <= values["f1_macro"] <= 1.0
    assert 0.0 <= values["f1_weighted"] <= 1.0
    assert np.isclose(values["loss"], 0.125)
    assert np.isclose(values["entropy"], 0.0625)
