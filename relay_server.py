"""Static file server + dual-camera hand relay.

Serves this folder and relays hand landmarks between devices:
  POST /relay/push?id=phone    {"seq":N, "hands":[...], "cam":{...}, "inferMs":x}
  GET  /relay/poll?id=phone&after=<seq>&timeout=20
       -> 200 {"seq":N, ...} when a newer payload arrives, else 204
  GET  /relay/state            -> latest payload per device id (debug)

Usage:
  python3 relay_server.py 8443 https   # LAN + TLS (cert.pem/key.pem next to this file)
  python3 relay_server.py 8000 http    # local only
Both devices MUST use the same instance (same port) so the relay state is shared.
"""
import http.server
import json
import ssl
import sys
import threading
import urllib.parse

STATE = {}
COND = threading.Condition()


class Handler(http.server.SimpleHTTPRequestHandler):
    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path != "/relay/push":
            self.send_error(404)
            return
        device_id = urllib.parse.parse_qs(parsed.query).get("id", ["phone"])[0]
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else b"{}"
        try:
            payload = json.loads(body.decode("utf-8"))
        except Exception:
            self.send_error(400, "bad json")
            return
        with COND:
            cur = STATE.get(device_id)
            if cur is None or payload.get("seq", 0) > cur.get("seq", -1):
                STATE[device_id] = payload
                COND.notify_all()
        data = b'{"ok":true}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/relay/poll":
            qs = urllib.parse.parse_qs(parsed.query)
            device_id = qs.get("id", ["phone"])[0]
            after = int(qs.get("after", ["-1"])[0])
            timeout = min(float(qs.get("timeout", ["20"])[0]), 25.0)
            with COND:
                COND.wait_for(
                    lambda: STATE.get(device_id, {}).get("seq", -1) > after,
                    timeout=timeout,
                )
                payload = STATE.get(device_id)
            if payload and payload.get("seq", -1) > after:
                data = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            else:
                self.send_response(204)
                self.send_header("Content-Length", "0")
                self.end_headers()
            return
        if parsed.path == "/relay/state":
            with COND:
                data = json.dumps(STATE).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        super().do_GET()

    def log_message(self, fmt, *args):
        pass


def main():
    args = sys.argv[1:]
    if args and args[0] == "both":
        # One process, two listeners, ONE shared relay state: laptop on
        # http://localhost:8000 and phone on https://<lan>:8443 (or via
        # adb reverse) see the same pushes. This fixes the split-brain
        # where two single-mode instances held separate state.
        http_srv = http.server.ThreadingHTTPServer(("0.0.0.0", 8000), Handler)
        threading.Thread(target=http_srv.serve_forever, daemon=True).start()
        https_srv = http.server.ThreadingHTTPServer(("0.0.0.0", 8443), Handler)
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain("cert.pem", "key.pem")
        https_srv.socket = ctx.wrap_socket(https_srv.socket, server_side=True)
        print("relay server dual: http://0.0.0.0:8000 https://0.0.0.0:8443", flush=True)
        https_srv.serve_forever()
        return
    port = int(args[0]) if args else 8443
    use_tls = len(args) > 1 and args[1] == "https"
    httpd = http.server.ThreadingHTTPServer(("0.0.0.0", port), Handler)
    if use_tls:
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain("cert.pem", "key.pem")
        httpd.socket = ctx.wrap_socket(httpd.socket, server_side=True)
    print(f"relay server on {'https' if use_tls else 'http'}://0.0.0.0:{port}", flush=True)
    httpd.serve_forever()


if __name__ == "__main__":
    main()
