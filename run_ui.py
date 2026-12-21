"""run_ui.py — launch the Pipeline Control UI (native desktop app by default).

Usage:
    .conda/python.exe run_ui.py          # native desktop window (pywebview)
    .conda/python.exe run_ui.py --web    # fall back to a browser tab
"""
from __future__ import annotations

import argparse
import logging


def main() -> None:
    parser = argparse.ArgumentParser(description="MVER Control UI")
    parser.add_argument("--web", action="store_true",
                        help="Open in a browser tab instead of a native window.")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--log-level", default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    from ui.app import start
    start(native=not args.web, port=args.port)


if __name__ == "__main__":
    main()
