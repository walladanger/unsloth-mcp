"""A stand-in for `unsloth run` used by the tests.

Accepts the same flags we pass, prints an API key like Unsloth does, starts a child
process (as `unsloth run` starts llama-server), and serves a tiny OpenAI-style API.
"""

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

KEY = "sk-unsloth-testkey123456"

ap = argparse.ArgumentParser()
ap.add_argument("verb", nargs="?")
ap.add_argument("--model", "-m")
ap.add_argument("-c", type=int)
ap.add_argument("-H", "--host", default="127.0.0.1")
ap.add_argument("-p", "--port", type=int, default=8888)
ap.add_argument("--load-delay", type=float, default=float(os.environ.get("FAKE_LOAD_DELAY", "1")))
ap.add_argument("--crash", action="store_true")
args, rest = ap.parse_known_args()

print(f"fake engine args: {sys.argv[1:]}", flush=True)
print(f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')} "
      f"CUDA_DEVICE_ORDER={os.environ.get('CUDA_DEVICE_ORDER')}", flush=True)
if args.crash:
    print("error: failed to load model", flush=True)
    sys.exit(3)

# Pretend to use VRAM in proportion to context, for `unsloth-mcp measure` tests. The fake
# nvidia-smi in fake_mcp_launcher.py counts this file while this process is alive.
alloc_dir = os.environ.get("FAKE_GPU_ALLOC_DIR")
if alloc_dir:
    os.makedirs(alloc_dir, exist_ok=True)
    with open(os.path.join(alloc_dir, str(os.getpid())), "w") as f:
        f.write(str((args.c or 0) // 64))  # 512K ctx -> 8192 MiB per GPU

child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
print(f"child pid {child.pid}", flush=True)
print(f"API key: {KEY}", flush=True)
loaded_at = time.time() + args.load_delay


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _auth(self):
        if self.headers.get("Authorization") != f"Bearer {KEY}":
            self._send(401, {"error": "unauthorized"})
            return False
        return True

    def do_GET(self):
        if self.path == "/v1/models":
            if not self._auth():
                return
            if time.time() < loaded_at:
                return self._send(503, {"error": "loading"})
            return self._send(200, {"data": [{"id": os.path.basename(args.model or "m")}]})
        self._send(404, {})

    def do_POST(self):
        if not self._auth():
            return
        n = int(self.headers.get("Content-Length", 0))
        req = json.loads(self.rfile.read(n) or b"{}")
        if self.path == "/v1/chat/completions":
            last = req["messages"][-1]["content"]
            return self._send(200, {
                "model": args.model,
                "choices": [{"message": {"role": "assistant", "content": f"echo: {last}", "port": args.port,
                                         "reasoning_content": "thinking" if req.get(
                                             "chat_template_kwargs", {}).get("enable_thinking") else None},
                             "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 2, "ctx": args.c, "port": args.port},
                "timings": {"predicted_n": 2, "predicted_per_second": 123.4, "prompt_per_second": 999.5},
            })
        if self.path == "/v1/completions":
            return self._send(200, {"choices": [{"text": req["prompt"] + " world", "finish_reason": "stop"}],
                                    "usage": {}})
        self._send(404, {})


srv = ThreadingHTTPServer((args.host, args.port), H)
threading.Thread(target=srv.serve_forever, daemon=True).start()
try:
    child.wait()
finally:
    srv.shutdown()
