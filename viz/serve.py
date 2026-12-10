"""Local server for the viewer: static files + live graph views.

    python viz/serve.py            # then open http://localhost:8000/viz/index.html
    python viz/serve.py --port 9000

Serves the project root and one API,

    GET /api/view?level=<level>&view=<full|pruned|condensed|pruned+condensed>&slack=<int>&halo=<int>

which runs analysis.view (cached). build.py precomputes every view at the default
slack/halo, so plain `python -m http.server` works too; only other slack/halo values
need this server.
"""
import argparse
import json
from functools import lru_cache
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from analysis import VIEWS, view

VIZ = Path(__file__).resolve().parent
LEVELS = {m["level"] for m in json.loads((VIZ / "data" / "index.json").read_text())}
MAX_SLACK, MAX_HALO = 20, 10


@lru_cache(maxsize=32)
def load_graph(level):
    g = json.loads((VIZ / "data" / f"{level}.json").read_text())
    ix = {n["id"]: i for i, n in enumerate(g["nodes"])}
    return (len(ix), [ix[l["source"]] for l in g["links"]], [ix[l["target"]] for l in g["links"]],
            [n["type"] for n in g["nodes"]])


@lru_cache(maxsize=256)
def view_json(level, name, slack, halo):
    return json.dumps(view(*load_graph(level), name, slack, halo), separators=(",", ":")).encode()


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(VIZ.parent), **kw)

    def do_GET(self):
        url = urlparse(self.path)
        if url.path != "/api/view":
            return super().do_GET()
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        try:
            args = q["level"], q["view"], int(q["slack"]), int(q["halo"])
            assert args[0] in LEVELS and args[1] in VIEWS
            assert 0 <= args[2] <= MAX_SLACK and 0 <= args[3] <= MAX_HALO
        except (KeyError, ValueError, AssertionError):
            return self.send_error(400, f"need level, view in {list(VIEWS)}, slack 0-{MAX_SLACK}, halo 0-{MAX_HALO}")
        body = view_json(*args)
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")   # always revalidate: data/ changes on rebuild
        super().end_headers()

    def log_message(self, fmt, *args):
        if "/api/" in self.path:
            super().log_message(fmt, *args)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    port = ap.parse_args().port
    print(f"serving http://localhost:{port}/viz/index.html  (Ctrl+C to stop)")
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
