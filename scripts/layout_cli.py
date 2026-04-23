from __future__ import annotations

import argparse


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the lower-extremity biomechanics simulator."
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host used when serving the browser app.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8765,
        help="Port used when serving the browser app.",
    )
    parser.add_argument(
        "--no-open-browser",
        action="store_true",
        help="Do not open a browser tab automatically.",
    )
    return parser.parse_args()
