"""Module entry point for ``python -m tnt_pytorch``."""

from __future__ import annotations

from tnt_pytorch.cli import main

__all__ = ["main"]

if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
