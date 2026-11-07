"""Experiment profiles: frozen, validated descriptions of complete TENT sweeps."""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, get_args

from tnt._validate import check, check_int, check_type
from tnt.data import CORRUPTIONS, SEVERITIES

Method = Literal["source", "tent"]
OptimizerName = Literal["sgd", "adam"]
MatmulPrecision = Literal["highest", "high", "medium"]
METHODS: tuple[Method, ...] = get_args(Method)
_SHA256 = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True, slots=True, order=True)
class Cell:
    """One run: a method on one seeded stream of one corruption and severity.

    Attributes:
        method: source evaluates the unadapted model; tent adapts online.
        seed: Stream-order and RNG seed.
        corruption: ImageNet-C weather corruption.
        severity: Severity level 1-5.
    """

    method: Method
    seed: int
    corruption: str
    severity: int

    def __str__(self) -> str:
        return f"{self.method}/seed-{self.seed}/{self.corruption}/severity-{self.severity}"


@dataclass(frozen=True, slots=True)
class ModelSettings:
    """The pretrained classifier to adapt.

    Attributes:
        name: timm model name, also the Hub repository timm/<name>.
        weights: Local safetensors state dict, relative to the working directory.
        sha256: Required digest of weights.
        gradient_checkpointing: Recompute block activations in backward to save memory.

    Raises:
        TypeError: If a field has the wrong type.
        ValueError: If name is empty or sha256 is not a hex digest.
    """

    name: str
    weights: Path
    sha256: str
    gradient_checkpointing: bool = False

    def __post_init__(self) -> None:
        check_type(self.name, str, "model.name")
        check_type(self.weights, Path, "model.weights")
        check_type(self.sha256, str, "model.sha256")
        check_type(self.gradient_checkpointing, bool, "model.gradient_checkpointing")
        check(bool(self.name), "model.name must not be empty")
        check(_SHA256.fullmatch(self.sha256) is not None, "model.sha256 must be 64 lowercase hex digits")


@dataclass(frozen=True, slots=True)
class OptimizerSettings:
    """The optimizer over the adapted normalization parameters.

    Attributes:
        name: sgd or adam.
        lr: Learning rate.
        momentum: SGD momentum.
        betas: Adam coefficients.
        weight_decay: L2 penalty.

    Raises:
        TypeError: If a field has the wrong type.
        ValueError: If a value is out of range.
    """

    name: OptimizerName
    lr: float
    momentum: float = 0.0
    betas: tuple[float, float] = (0.9, 0.999)
    weight_decay: float = 0.0

    def __post_init__(self) -> None:
        for field, value in (("lr", self.lr), ("momentum", self.momentum), ("weight_decay", self.weight_decay)):
            check_type(value, (int, float), f"optimizer.{field}")
        check_type(self.betas, tuple, "optimizer.betas")
        check(self.name in get_args(OptimizerName), f"optimizer.name must be one of {get_args(OptimizerName)}")
        check(self.lr > 0, "optimizer.lr must be positive")
        check(self.momentum >= 0 and self.weight_decay >= 0, "optimizer momentum and weight_decay must be >= 0")
        check(len(self.betas) == 2 and all(0 <= beta < 1 for beta in self.betas), "optimizer.betas: two in [0, 1)")


@dataclass(frozen=True, slots=True)
class Profile:
    """A complete, reproducible TENT sweep.

    Attributes:
        name: Profile name.
        output: Deliverable directory.
        model: Pretrained classifier.
        optimizer: TENT optimizer.
        seeds: Stream-order seeds.
        corruptions: ImageNet-C weather corruptions.
        severities: Severity levels.
        methods: Methods to run.
        batch_size: Images per batch and per TENT update.
        amp: Run forward passes under bfloat16 autocast.
        matmul_precision: Internal precision of float32 matmuls; medium allows bfloat16.

    Raises:
        TypeError: If a field has the wrong type.
        ValueError: If a value is invalid.
    """

    name: str
    output: Path
    model: ModelSettings
    optimizer: OptimizerSettings
    seeds: tuple[int, ...]
    corruptions: tuple[str, ...] = CORRUPTIONS
    severities: tuple[int, ...] = SEVERITIES
    methods: tuple[Method, ...] = METHODS
    batch_size: int = 64
    amp: bool = False
    matmul_precision: MatmulPrecision = "highest"

    def __post_init__(self) -> None:
        check_type(self.name, str, "name")
        check_type(self.output, Path, "output")
        check_type(self.model, ModelSettings, "model")
        check_type(self.optimizer, OptimizerSettings, "optimizer")
        check_type(self.amp, bool, "amp")
        check_int(self.batch_size, "batch_size", minimum=1)
        for field, allowed in (
            ("seeds", None),
            ("corruptions", CORRUPTIONS),
            ("severities", SEVERITIES),
            ("methods", METHODS),
        ):
            values = getattr(self, field)
            check_type(values, tuple, field)
            check(len(values) > 0 and len(set(values)) == len(values), f"{field} must be non-empty and unique")
            check(allowed is None or set(values) <= set(allowed), f"{field} must be among {allowed}")
        for seed in self.seeds:
            check_int(seed, "seed", minimum=0)
        for severity in self.severities:
            check_int(severity, "severity")
        check(bool(self.name), "name must not be empty")
        check(
            self.matmul_precision in get_args(MatmulPrecision),
            f"matmul_precision must be one of {get_args(MatmulPrecision)}",
        )

    def cells(self) -> tuple[Cell, ...]:
        """Every cell of the sweep, method-major."""
        return tuple(
            Cell(method, seed, corruption, severity)
            for method in self.methods
            for seed in self.seeds
            for corruption in self.corruptions
            for severity in self.severities
        )


_SEEDS = (46, 67, 1101)
_ISHAR_ASHWIN_ORDER = ("fog", "brightness", "snow", "frost")
_SGD = OptimizerSettings(name="sgd", lr=2.5e-4, momentum=0.9)

PROFILES: dict[str, Profile] = {
    profile.name: profile
    for profile in (
        Profile(
            name="resnet",
            output=Path("experiments/resnet"),
            model=ModelSettings(
                name="resnet50.tv_in1k",
                weights=Path("weights/resnet50.tv_in1k.safetensors"),
                sha256="5d061a3c593d795bfe682d9b152bafbcf550579873492def3515b46db1189888",
            ),
            optimizer=_SGD,
            seeds=_SEEDS,
            corruptions=_ISHAR_ASHWIN_ORDER,
        ),
        Profile(
            name="levit",
            output=Path("experiments/levit"),
            model=ModelSettings(
                name="levit_256.fb_dist_in1k",
                weights=Path("weights/levit_256.fb_dist_in1k.safetensors"),
                sha256="9dda9c1338422ad99ff1ede5cf1df620a933de4afb4786f4ee7bb5d6a00f80e9",
            ),
            optimizer=_SGD,
            seeds=_SEEDS,
            corruptions=_ISHAR_ASHWIN_ORDER,
        ),
        Profile(
            name="vit",
            output=Path("experiments/vit"),
            model=ModelSettings(
                name="vit_base_patch16_224.orig_in21k_ft_in1k",
                weights=Path("weights/vit_base_patch16_224.orig_in21k_ft_in1k.safetensors"),
                sha256="669b949ea91fd19217f200cee259780bde32210c1eb9a5af3859f0dd8346b2ec",
            ),
            optimizer=_SGD,
            seeds=_SEEDS,
            corruptions=_ISHAR_ASHWIN_ORDER,
            amp=True,
        ),
        Profile(
            name="cnn",
            output=Path("experiments/cnn"),
            model=ModelSettings(
                name="convnextv2_huge.fcmae_ft_in22k_in1k_384",
                weights=Path("weights/convnextv2_huge_fcmae_ft_in22k_in1k_384.safetensors"),
                sha256="a369c129c37420d25491b042a95146b5f864a897833d8761e87abdaa50ad90a9",
                gradient_checkpointing=True,
            ),
            optimizer=OptimizerSettings(name="adam", lr=2.5e-4),
            seeds=_SEEDS,
            matmul_precision="medium",
        ),
    )
}
"""The recorded studies, in experiments/old: resnet and levit (ashwin), vit (ishar), cnn (tarek)."""
