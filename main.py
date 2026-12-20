"""Interactive entry point for the editor's Run button."""

from __future__ import annotations

import sys

from docmind.cli import main as cli_main


def run() -> int:
    # Preserve normal CLI behavior when arguments are supplied.
    if len(sys.argv) > 1:
        return cli_main()

    try:
        question = input("Ask DocMind a question (blank to exit): ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return 0

    if not question:
        print("No question entered.")
        return 0
    return cli_main(["ask", question])


if __name__ == "__main__":
    raise SystemExit(run())
