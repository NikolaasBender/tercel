"""Logging HTTP proxy between llama.vscode and llama-server (stdlib only; runs on the laptop).

llama-server at the pinned commit does not log request bodies (`log_server_request` is disabled
in tools/server/server-http.cpp), so the real llama.vscode request is captured in front of it:

    python3 capture_proxy.py --listen 8012 --upstream http://127.0.0.1:8013 --out captures.jsonl

Every request is forwarded unchanged; one JSON line per request records the time, method, path,
the request body (parsed if JSON) and the response body. Point llama.vscode at the proxy port
(its default endpoint is http://127.0.0.1:8012).
"""

from __future__ import annotations

import argparse
import json
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

_lock = threading.Lock()


def make_handler(upstream: str, out_path: str):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _forward(self) -> None:
            n = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(n) if n else b""
            headers = {k: v for k, v in self.headers.items() if k.lower() not in ("host", "content-length", "connection", "accept-encoding")}
            req = urllib.request.Request(upstream + self.path, data=body if self.command != "GET" else None, method=self.command, headers=headers)
            t0 = time.time()
            try:
                with urllib.request.urlopen(req, timeout=600) as r:
                    status, rheaders, rbody = r.status, r.getheaders(), r.read()
            except urllib.error.HTTPError as e:
                status, rheaders, rbody = e.code, e.headers.items(), e.read()
            dt = time.time() - t0
            self.send_response(status)
            for k, v in rheaders:
                if k.lower() not in ("transfer-encoding", "connection", "content-length"):
                    self.send_header(k, v)
            self.send_header("Content-Length", str(len(rbody)))
            self.end_headers()
            self.wfile.write(rbody)
            rec = {"t": t0, "ms": round(dt * 1000, 1), "method": self.command, "path": self.path, "status": status}
            for key, raw in (("request", body), ("response", rbody)):
                try:
                    rec[key] = json.loads(raw) if raw else None
                except ValueError:
                    rec[key + "_raw"] = raw.decode("utf-8", "replace")
            with _lock, open(out_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        do_GET = do_POST = do_OPTIONS = _forward

        def log_message(self, fmt, *args):  # one short line per request on stderr
            print(f"{self.command} {self.path} -> {args[1] if len(args) > 1 else ''}", flush=True)

    return H


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--listen", type=int, default=8012)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--upstream", default="http://127.0.0.1:8013")
    ap.add_argument("--out", default="captures.jsonl")
    a = ap.parse_args()
    srv = ThreadingHTTPServer((a.host, a.listen), make_handler(a.upstream.rstrip("/"), a.out))
    print(f"proxy {a.host}:{a.listen} -> {a.upstream}, logging to {a.out}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
