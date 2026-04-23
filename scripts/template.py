from __future__ import annotations

from layout_cli import parse_args
from layout_server import serve_browser_app
from simulator_config import build_app_config
from simulator_page import render_app_page


def main() -> None:
    args = parse_args()
    serve_browser_app(
        host=args.host,
        port=args.port,
        open_browser=not args.no_open_browser,
        render_page=render_app_page,
        build_config=build_app_config,
    )


if __name__ == "__main__":
    main()
