"""Stands in for the tray and its server in the launcher's tests.

argv: behave.json, commit. behave.json maps a commit to: "good" (default), "exit" (dies at
start), "silent" (no server), "fades" (server stops after a while), "quits" (user quits soon).
"loaded" in it lists the models the server reports.
"""

import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

behave_file, commit = Path(sys.argv[1]), sys.argv[2]
home = Path(os.environ["UNSLOTH_MCP_APP_HOME"])
port = int(os.environ["FAKE_APP_PORT"])


def behaviour() -> dict:
    return json.loads(behave_file.read_text(encoding="utf-8"))


kind = behaviour().get(commit, "good")
if kind == "exit":
    sys.exit(3)
start = time.time()


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def reply(self, body: bytes):
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/update":
            return self.reply(json.dumps({"app_home": str(home), "commit": commit, "busy": False,
                                          "pid": os.getpid(),
                                          "loaded": behaviour().get("loaded", [])}).encode())
        self.reply(b"<html></html>")

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        self.reply(b'{"serverInfo": {}}')


server = None
if kind != "silent":
    server = ThreadingHTTPServer(("127.0.0.1", port), H)
    threading.Thread(target=server.serve_forever, daemon=True).start()
while not (home / "stop.json").exists():
    tmp = home / "health.tmp"
    tmp.write_text(json.dumps({"commit": commit, "visible": True, "time": time.time(),
                               "base": f"http://127.0.0.1:{port}"}), encoding="utf-8")
    try:
        os.replace(tmp, home / "health.json")
    except PermissionError:
        pass  # Windows: being read; try again next time
    if kind == "fades" and server and time.time() - start > 3:
        server.shutdown()
        server.server_close()
        server = None
    if kind == "quits" and time.time() - start > 3:
        sys.exit(0)
    time.sleep(0.2)
