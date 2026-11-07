"""Classification metrics with a fixed-size confusion matrix."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch


@dataclass
class MetricAccumulator:
    """Accumulate accuracy, precision, recall, F1, loss, and entropy."""

    num_classes: int = 1000
    examples: int = 0
    correct: int = 0
    top5_correct: int = 0
    loss_sum: float = 0.0
    entropy_sum: float = 0.0
    confusion: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        if self.num_classes < 1:
            raise ValueError("num_classes must be positive")
        self.confusion = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)

    def update(self, logits: torch.Tensor, targets: torch.Tensor, loss: torch.Tensor, entropy: torch.Tensor) -> None:
        predictions = logits.detach().argmax(dim=1).cpu().numpy()
        labels = targets.detach().cpu().numpy()
        self.examples += int(labels.size)
        self.correct += int((predictions == labels).sum())
        top5 = logits.detach().topk(min(5, logits.shape[1]), dim=1).indices.cpu().numpy()
        self.top5_correct += int(sum(label in row for label, row in zip(labels, top5)))
        self.loss_sum += float(loss.detach().item())
        self.entropy_sum += float(entropy.detach().item())
        np.add.at(self.confusion, (labels, predictions), 1)

    @property
    def accuracy(self) -> float:
        return self.correct / self.examples if self.examples else 0.0

    @property
    def error(self) -> float:
        return 1.0 - self.accuracy

    @property
    def top5_accuracy(self) -> float:
        return self.top5_correct / self.examples if self.examples else 0.0

    @property
    def loss(self) -> float:
        return self.loss_sum / self.examples if self.examples else 0.0

    @property
    def entropy(self) -> float:
        return self.entropy_sum / self.examples if self.examples else 0.0

    def to_dict(self) -> dict[str, float | int]:
        """Compute macro and support-weighted precision, recall, and F1."""
        true_positive = np.diag(self.confusion).astype(np.float64)
        support = self.confusion.sum(axis=1).astype(np.float64)
        predicted = self.confusion.sum(axis=0).astype(np.float64)
        precision = np.divide(true_positive, predicted, out=np.zeros_like(true_positive), where=predicted > 0)
        recall = np.divide(true_positive, support, out=np.zeros_like(true_positive), where=support > 0)
        f1 = np.divide(
            2 * precision * recall,
            precision + recall,
            out=np.zeros_like(true_positive),
            where=(precision + recall) > 0,
        )
        present = support > 0
        weights = support / support.sum() if support.sum() else np.zeros_like(support)
        return {
            "examples": self.examples,
            "correct": self.correct,
            "accuracy": self.accuracy,
            "error": self.error,
            "top5_accuracy": self.top5_accuracy,
            "precision_macro": float(precision[present].mean()) if present.any() else 0.0,
            "recall_macro": float(recall[present].mean()) if present.any() else 0.0,
            "f1_macro": float(f1[present].mean()) if present.any() else 0.0,
            "precision_weighted": float((precision * weights).sum()),
            "recall_weighted": float((recall * weights).sum()),
            "f1_weighted": float((f1 * weights).sum()),
            "loss": self.loss,
            "entropy": self.entropy,
        }

    def reset(self) -> None:
        self.examples = 0
        self.correct = 0
        self.top5_correct = 0
        self.loss_sum = 0.0
        self.entropy_sum = 0.0
        self.confusion.fill(0)


__all__ = ["MetricAccumulator"]
