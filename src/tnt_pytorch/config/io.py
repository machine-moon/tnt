"""YAML loading and JSON-friendly serialization."""

from __future__ import annotations

import dataclasses
import types
import typing
from pathlib import Path
from typing import Any, cast, get_args, get_origin, get_type_hints

import yaml

from tnt_pytorch.config.sections import Config


def load_yaml(path: str | Path) -> Config:
    """Load a plain YAML configuration into typed dataclasses."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return _from_dict(Config, data)


def dump_yaml(config: Config) -> str:
    """Serialize a configuration as plain YAML."""
    return yaml.safe_dump(config.to_dict(), sort_keys=False)


def _from_dict(cls: type, data: Any) -> Any:
    if not isinstance(data, dict):
        raise TypeError(f"expected a mapping for {cls.__name__}")
    fields = {item.name: item for item in dataclasses.fields(cast(Any, cls))}
    unknown = set(data) - set(fields)
    if unknown:
        raise ValueError(f"unknown {cls.__name__} fields: {sorted(unknown)}")
    hints = get_type_hints(cls)
    return cls(**{name: _coerce(hints[name], value) for name, value in data.items()})


def _coerce(tp: Any, value: Any) -> Any:
    origin = get_origin(tp)
    if dataclasses.is_dataclass(tp):
        return _from_dict(tp, value)
    if tp is Path:
        return Path(value)
    if origin is tuple:
        return tuple(value)
    if origin in (types.UnionType, typing.Union):
        if value is None:
            return None
        for candidate in get_args(tp):
            if candidate is not type(None):
                return _coerce(candidate, value)
    return value


def jsonable(value: Any) -> Any:
    """Convert nested dataclasses, paths, and tuples into JSON-friendly values."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {field.name: jsonable(getattr(value, field.name)) for field in dataclasses.fields(value)}
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (tuple, list)):
        return [jsonable(item) for item in value]
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    return value


__all__ = ["dump_yaml", "jsonable", "load_yaml"]
