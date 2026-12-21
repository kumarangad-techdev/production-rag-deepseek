"""Interactive entry point for the editor's Run button."""

from __future__ import annotations

from docmind.cli import main as cli_main


def run() -> int:
    # The CLI detects no arguments and starts a persistent interactive session.
    # Arguments are delegated to the normal CLI parser.
    return cli_main()


if __name__ == "__main__":
    raise SystemExit(run())
