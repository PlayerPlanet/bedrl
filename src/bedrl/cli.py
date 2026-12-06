"""Command-line entry point. Subcommands (check, play, render, data) arrive with the port."""

from __future__ import annotations

import argparse

from . import __version__


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="bedrl", description=__doc__)
    parser.add_argument("--version", action="version", version=f"bedrl {__version__}")
    parser.parse_args(argv)
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
