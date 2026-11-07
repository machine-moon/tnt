"""Per-batch measurements and per-cell accumulation."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from tnt._validate import check, check_int
from tnt.tent import softmax_entropy


@dataclass(frozen=True, slots=True)
class BatchRecord:
    """One batch of a stream.

    Attributes:
        step: Images streamed before this batch.
        examples: Images in this batch.
        correct: Correct top-1 predictions.
        loss: Mean cross-entropy against the labels, never used for adaptation.
        entropy: Mean prediction entropy, in nats.
        seconds: Wall time of the forward pass and any TENT update.
        time: UNIX time when the batch finished.
    """

    step: int
    examples: int
    correct: int
    loss: float
    entropy: float
    seconds: float
    time: float

    @property
    def accuracy(self) -> float:
        """Fraction of correct predictions."""
        return self.correct / self.examples


@dataclass(frozen=True, slots=True)
class CellResult:
    """A finished cell's metrics; means weight every image equally.

    Attributes:
        examples: Images evaluated.
        accuracy: Top-1 accuracy.
        f1_weighted: Support-weighted F1 over the classes.
        loss: Mean cross-entropy.
        entropy: Mean prediction entropy, in nats.
        seconds: Summed batch wall time.
    """

    examples: int
    accuracy: float
    f1_weighted: float
    loss: float
    entropy: float
    seconds: float

    @property
    def error(self) -> float:
        """Top-1 error."""
        return 1.0 - self.accuracy

    @property
    def ms_per_image(self) -> float:
        """Mean wall time per image, in milliseconds."""
        return 1000.0 * self.seconds / self.examples


def measure(logits: Tensor, labels: Tensor) -> tuple[np.ndarray, float, float]:
    """Compute a batch's predictions and summed cross-entropy and entropy, in float32.

    Args:
        logits: Class scores of shape (batch, classes).
        labels: True classes of shape (batch,).

    Returns:
        Predictions on the host, summed cross-entropy, and summed entropy.
    """
    with torch.no_grad():
        scores = logits.detach().float()
        loss = torch.nn.functional.cross_entropy(scores, labels, reduction="sum")
        entropy = softmax_entropy(scores).sum()
        predictions = scores.argmax(dim=1)
    return predictions.cpu().numpy(), float(loss.item()), float(entropy.item())


class StreamMetrics:
    """Accumulate one cell's batch records and confusion matrix.

    Args:
        classes: Number of classes.

    Raises:
        TypeError: If classes is not an integer.
        ValueError: If classes is below 2.
    """

    def __init__(self, classes: int = 1000) -> None:
        check_int(classes, "classes", minimum=2)
        self.records: list[BatchRecord] = []
        self._streamed = 0
        self._confusion = np.zeros((classes, classes), dtype=np.int64)

    def add(
        self,
        predictions: np.ndarray,
        labels: np.ndarray,
        *,
        loss_sum: float,
        entropy_sum: float,
        seconds: float,
        time: float,
    ) -> BatchRecord:
        """Record one batch.

        Args:
            predictions: Predicted classes.
            labels: True classes.
            loss_sum: Summed cross-entropy.
            entropy_sum: Summed entropy.
            seconds: Batch wall time.
            time: UNIX time when the batch finished.

        Returns:
            The batch record.

        Raises:
            ValueError: If predictions and labels are empty or differ in shape.
        """
        examples = int(labels.size)
        check(
            examples > 0 and predictions.shape == labels.shape,
            "a batch needs matching, non-empty predictions and labels",
        )
        np.add.at(self._confusion, (labels, predictions), 1)
        record = BatchRecord(
            step=self._streamed,
            examples=examples,
            correct=int((predictions == labels).sum()),
            loss=loss_sum / examples,
            entropy=entropy_sum / examples,
            seconds=seconds,
            time=time,
        )
        self.records.append(record)
        self._streamed += examples
        return record

    def result(self) -> CellResult:
        """Aggregate the recorded batches.

        Returns:
            The cell's metrics.

        Raises:
            ValueError: If no batch was recorded.
        """
        check(bool(self.records), "no batches were recorded")
        examples = sum(record.examples for record in self.records)
        return CellResult(
            examples=examples,
            accuracy=sum(record.correct for record in self.records) / examples,
            f1_weighted=_weighted_f1(self._confusion),
            loss=sum(record.loss * record.examples for record in self.records) / examples,
            entropy=sum(record.entropy * record.examples for record in self.records) / examples,
            seconds=sum(record.seconds for record in self.records),
        )


def _weighted_f1(confusion: np.ndarray) -> float:
    true_positive = np.diag(confusion).astype(np.float64)
    support = confusion.sum(axis=1).astype(np.float64)
    predicted = confusion.sum(axis=0).astype(np.float64)
    zeros = np.zeros_like(true_positive)
    precision = np.divide(true_positive, predicted, out=zeros.copy(), where=predicted > 0)
    recall = np.divide(true_positive, support, out=zeros.copy(), where=support > 0)
    total = precision + recall
    f1 = np.divide(2 * precision * recall, total, out=zeros.copy(), where=total > 0)
    return float((f1 * support).sum() / support.sum())
