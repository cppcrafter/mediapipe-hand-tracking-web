#!/usr/bin/env python3
"""Static server with correct MIME types for MediaPipe assets.

Plain `python3 -m http.server` serves .wasm as octet-stream, which disables
streaming compilation in browsers — the ~9 MB runtime then takes far longer
to start. This server fixes that and adds no-cache for quick edits.

Usage:  python3 server.py [port]        # default 8000
"""
import os
import sys
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8000


class Handler(SimpleHTTPRequestHandler):
    extensions_map = {
        **SimpleHTTPRequestHandler.extensions_map,
        ".wasm": "application/wasm",
        ".mjs": "text/javascript",
        ".js": "text/javascript",
        ".task": "application/octet-stream",
    }

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, fmt, *args):
        if args and len(args) > 1 and str(args[1])[:1] in ("4", "5"):
            super().log_message(fmt, *args)


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    print(f"Serving on http://localhost:{PORT}")
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()
