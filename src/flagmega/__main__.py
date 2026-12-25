# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Run the stable FlagMega command line."""

from __future__ import annotations

import sys
from collections.abc import Sequence


def main(argv: Sequence[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments[:1] == ["lint"]:
        from argparse import ArgumentParser

        from flagmega.lint import command

        parser = ArgumentParser(prog="flagmega lint", description=command.HELP)
        command.add_options(parser)
        return command.run(parser.parse_args(arguments[1:]))
    if arguments[:1] == ["query"]:
        from argparse import ArgumentParser

        from flagmega.query.command import add_query_subparser, run_query_command

        parser = ArgumentParser(prog="flagmega")
        add_query_subparser(parser.add_subparsers(required=True))
        return run_query_command(parser.parse_args(arguments))
    if arguments[:1] == ["serve"]:
        from argparse import ArgumentParser

        from flagmega.serving.server import add_serve_subparser, run_serve_command

        parser = ArgumentParser(prog="flagmega")
        add_serve_subparser(parser.add_subparsers(required=True))
        return run_serve_command(parser.parse_args(arguments))
    from flagmega.cli import main as compiler_main

    return compiler_main(arguments)


if __name__ == "__main__":
    raise SystemExit(main())
