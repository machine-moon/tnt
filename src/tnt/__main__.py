"""Command line: python -m tnt COMMAND, or tnt COMMAND."""

import argparse
import logging
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from tnt import __version__
from tnt.experiment import PROFILES, RunOptions, missing_cells, run_cells
from tnt.models import fetch_weights, verify_weights
from tnt.report import write_report

_log = logging.getLogger("tnt")


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line.

    Args:
        argv: Arguments, sys.argv[1:] if omitted.

    Returns:
        The exit status: 0 on success, 1 on a reported error, 130 on interrupt.
    """
    args = _parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S"
    )
    try:
        return args.command(args)
    except (FileNotFoundError, ValueError, RuntimeError) as error:
        print(f"tnt: error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


def entry() -> None:
    """Run main and exit without interpreter teardown, which can hang on TPU hosts."""
    code = main()
    logging.shutdown()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


def _run(args: argparse.Namespace) -> int:
    profile = PROFILES[args.profile]
    output = args.output or profile.output
    cells = missing_cells(profile, output)
    _log.info("%s: %d of %d cells left in %s", profile.name, len(cells), len(profile.cells()), output)
    run_cells(profile, cells, RunOptions(data_root=args.data, output=output, device=args.device))
    return _report(argparse.Namespace(deliverable=output))


def _status(args: argparse.Namespace) -> int:
    profile = PROFILES[args.profile]
    output = args.output or profile.output
    missing = missing_cells(profile, output)
    print(f"{profile.name}: {len(profile.cells()) - len(missing)}/{len(profile.cells())} cells complete in {output}")
    for cell in missing:
        print(f"missing {cell}")
    return 1 if missing else 0


def _report(args: argparse.Namespace) -> int:
    output = args.deliverable / "tables"
    print(f"wrote {len(write_report(args.deliverable, output))} tables to {output}")
    return 0


def _weights(args: argparse.Namespace) -> int:
    for name in sorted(PROFILES):
        model = PROFILES[name].model
        path = (
            fetch_weights(model.name, model.weights, sha256=model.sha256)
            if args.fetch
            else verify_weights(model.weights, model.sha256)
        )
        print(f"ok {path}")
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tnt", description="TENT on ImageNet-C weather.")
    parser.add_argument("--version", action="version", version=f"tnt {__version__}")
    commands = parser.add_subparsers(required=True, metavar="COMMAND")
    profiles = sorted(PROFILES)

    run = commands.add_parser("run", help="run a profile's unfinished cells, then write its tables")
    run.add_argument("profile", choices=profiles)
    run.add_argument("--device", default="auto", help="auto, cpu, mps, cuda[:N], or tpu[:N]")
    run.add_argument("--data", type=Path, default=Path("data"), help="ImageNet-C weather root (default: data)")
    run.add_argument("--output", type=Path, help="deliverable directory (default: experiments/<profile>)")
    run.set_defaults(command=_run)

    status = commands.add_parser("status", help="list a profile's missing cells; exit 1 if any")
    status.add_argument("profile", choices=profiles)
    status.add_argument("--output", type=Path, help="deliverable directory (default: experiments/<profile>)")
    status.set_defaults(command=_status)

    report = commands.add_parser("report", help="write a deliverable's tables into DELIVERABLE/tables")
    report.add_argument("deliverable", type=Path)
    report.set_defaults(command=_report)

    weights = commands.add_parser("weights", help="verify every profile's weights, or fetch them first")
    weights.add_argument("--fetch", action="store_true", help="download missing weights from the Hugging Face Hub")
    weights.set_defaults(command=_weights)
    return parser


if __name__ == "__main__":
    entry()
