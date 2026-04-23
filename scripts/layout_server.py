from __future__ import annotations

import json
import webbrowser
from functools import partial
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable
from urllib.parse import urlparse


PageRenderer = Callable[[], str]
ConfigBuilder = Callable[[], dict[str, object]]


def workspace_root() -> Path:
    return Path(__file__).resolve().parent.parent


def build_handler(
    render_page: PageRenderer,
    build_config: ConfigBuilder,
) -> type[SimpleHTTPRequestHandler]:
    class LayoutAppHandler(SimpleHTTPRequestHandler):
        server_version = "BiomechanicsSimulator/1.0"

        def log_message(self, format: str, *args) -> None:
            return

        def _send_html(self, html_text: str) -> None:
            body = html_text.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, payload: dict[str, object]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def end_headers(self) -> None:
            self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
            self.send_header("Pragma", "no-cache")
            self.send_header("Expires", "0")
            super().end_headers()

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/":
                self._send_html(render_page())
                return
            if parsed.path == "/api/app-config":
                self._send_json(build_config())
                return
            return super().do_GET()

    return LayoutAppHandler


def serve_browser_app(
    *,
    host: str,
    port: int,
    open_browser: bool,
    render_page: PageRenderer,
    build_config: ConfigBuilder,
) -> None:
    handler = partial(
        build_handler(render_page, build_config),
        directory=str(workspace_root()),
    )
    with ThreadingHTTPServer((host, port), handler) as httpd:
        url = f"http://{host}:{port}/"
        print(f"Biomechanics simulator: {url}")
        if open_browser:
            webbrowser.open(url)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("Biomechanics simulator stopped.")
