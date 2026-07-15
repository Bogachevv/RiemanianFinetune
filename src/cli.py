"""Command-line interface for Riemannion experiments."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="riemannion",
        description="Run fine-tuning and inference tasks from a YAML configuration.",
    )
    parser.add_argument("config", type=Path, help="path to an experiment YAML file")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if not args.config.is_file():
        raise SystemExit(f"Configuration file not found: {args.config}")

    # Import lazily so `riemannion --help` does not initialize the ML stack.
    from .run_experiment import run

    run(args.config)
