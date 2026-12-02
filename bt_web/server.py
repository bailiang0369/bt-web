#!/usr/bin/env python3
"""展示用 HTTP 服务（stdlib http.server，线程内跑）。

路由：
  GET /                → static/index.html
  GET /static/*        → 静态文件
  GET /api/state       → 共享 state 快照（JSON，no-cache）
"""
from __future__ import annotations

import json
import math
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

MIME = {".html": "text/html; charset=utf-8", ".js": "application/javascript",
        ".css": "text/css", ".png": "image/png", ".svg": "image/svg+xml"}


def _clean(x):
    """递归把 NaN/Inf 替换为 None（allow_nan=False 的兜底，防 /api/state 整体 500）。"""
    if isinstance(x, float):
        return None if (math.isnan(x) or math.isinf(x)) else x
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_clean(v) for v in x]
    return x


def start_server(state: dict, lock: threading.Lock, port: int,
                 static_dir: Path) -> threading.Thread:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):  # 静默默认访问日志
            pass

        def _send(self, code: int, body: bytes, ctype: str = "text/plain; charset=utf-8"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path == "/api/state":
                with lock:
                    try:
                        snap = json.dumps(state, ensure_ascii=False, allow_nan=False,
                                          default=float)
                    except (ValueError, TypeError):
                        snap = json.dumps(_clean(state), ensure_ascii=False,
                                          allow_nan=False, default=float)
                self._send(200, snap.encode("utf-8"),
                           "application/json; charset=utf-8")
                return
            if path in ("/", "/index.html"):
                f = static_dir / "index.html"
                if f.exists():
                    self._send(200, f.read_bytes(), MIME[".html"])
                else:
                    self._send(404, b"index.html missing")
                return
            # 静态文件（防目录穿越：只取文件名部分拼接）
            name = path.removeprefix("/static/").lstrip("/")
            if "/" in name or ".." in name:
                self._send(403, b"forbidden")
                return
            f = static_dir / name
            if f.exists() and f.is_file():
                self._send(200, f.read_bytes(),
                           MIME.get(f.suffix, "application/octet-stream"))
            else:
                self._send(404, b"not found")

    srv = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    srv.daemon_threads = True
    t = threading.Thread(target=srv.serve_forever, name="http", daemon=True)
    t.start()
    return t
