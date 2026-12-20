"""Bounded diagnostic events. Never serialize arguments, replies or exception text."""
import contextlib
import contextvars
import json
import logging
import os
import sys
import threading
import time
import uuid
from collections import deque
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path

ROOT = Path.home() / ".unsloth-mcp" / "diagnostics"
_events = deque(maxlen=300)
_lock = threading.RLock()
_trace = contextvars.ContextVar("operation", default=None)
_run = uuid.uuid4().hex[:12]
_start = time.monotonic()
_component = "server"
_sink = None
_failed = False
_debug = os.getenv("UNSLOTH_MCP_DEBUG") == "1"


class _Sink(RotatingFileHandler):
    def handleError(self, record):
        global _failed
        _failed = True


def initialize(component):
    global _component, _sink, _failed, _start
    _component = component
    _start = time.monotonic()
    try:
        ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
        _sink = _Sink(ROOT / (component + ".jsonl"), maxBytes=2_000_000,
                      backupCount=3, encoding="utf-8")
    except OSError:
        _failed = True
    event("startup")
    previous = threading.excepthook

    def on_error(args):
        event("thread.crash", error=args.exc_value)
        previous(args)

    threading.excepthook = on_error


def event(name, *, error=None, duration=None, **metrics):
    """Names and metric keys are internal constants. Values are numeric only."""
    try:
        row = dict(time=datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                   component=_component, run=_run, pid=os.getpid(), operation=_trace.get(),
                   elapsed_ms=round((time.monotonic()-_start)*1000), event=name)
        row.update({k: v for k, v in metrics.items() if type(v) in (int, bool)})
        if duration is not None:
            row["duration_ms"] = round(duration * 1000, 1)
        if error is not None:
            row["error"] = type(error).__name__
            tb = error.__traceback__
            frames = []
            while tb:
                code = tb.tb_frame.f_code
                frames.append(f"{Path(code.co_filename).name}:{tb.tb_lineno}:{code.co_name}")
                tb = tb.tb_next
            row["frames"] = frames[-8:] if _debug else frames[-1:]
        with _lock:
            _events.append(row)
            if _sink:
                _sink.handle(logging.LogRecord("diagnostics", logging.INFO, "", 0,
                                                json.dumps(row), (), None))
    except Exception:
        global _failed
        _failed = True


@contextlib.contextmanager
def span(name, quiet=False):
    token = _trace.set(_trace.get() or uuid.uuid4().hex[:10])
    start = time.monotonic()
    if not quiet or _debug:
        event(name + ".start")
    try:
        yield
    except BaseException as exc:
        event(name + ".failed", error=exc, duration=time.monotonic()-start)
        raise
    else:
        if not quiet or _debug:
            event(name + ".done", duration=time.monotonic()-start)
    finally:
        _trace.reset(token)


def snapshot(limit=100):
    with _lock:
        return {"component": _component, "run": _run, "debug": _debug,
                "python": sys.version.split()[0], "platform": sys.platform,
                "disk_logging": bool(_sink) and not _failed,
                "events": list(_events)[-max(1, min(limit, 300)):]}


def launch(component, fn, argv):
    initialize(component)
    try:
        result = fn(argv)
    except BaseException as exc:
        event("exit" if isinstance(exc, (KeyboardInterrupt, SystemExit)) else "crash",
              error=exc, code=getattr(exc, "code", 1))
        raise
    event("exit", code=result)
    return result
