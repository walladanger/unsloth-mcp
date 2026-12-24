"""A small browser control panel, served by the MCP server at http://127.0.0.1:8765/."""

from __future__ import annotations

import importlib.util
import re
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse

from . import diagnostics as diag
import anyio
from starlette.requests import Request

from . import styles, telemetry
from .supervisor import _no_window
from .brand import brand_file
from .config import load_studio_key
from .studio import PANEL_FIELDS, StudioError
from starlette.responses import FileResponse, HTMLResponse, JSONResponse, Response

if TYPE_CHECKING:
    from mcp.server.mcpserver import MCPServer

    from .server import Controller

_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1", "[::1]"}
STATIC = Path(__file__).with_name("static")
_TYPES = {".css": "text/css", ".js": "text/javascript", ".woff2": "font/woff2",
          ".ttf": "font/ttf", ".txt": "text/plain"}


def _same_origin(request: Request) -> bool:
    """Refuse changes requested by other websites open in the same browser."""
    origin = request.headers.get("origin")
    if origin is None:
        return True  # not sent by a browser page (curl, scripts)
    o = urlparse(origin)
    host = request.headers.get("host", "")
    return o.netloc == host or (o.hostname in _LOCAL_HOSTS and
                                 host.split(":")[0] in _LOCAL_HOSTS and
                                 str(o.port) == host.rsplit(":", 1)[-1])


async def _json_body(request: Request) -> dict[str, Any]:
    if "application/json" not in request.headers.get("content-type", ""):
        raise ValueError("Send JSON (Content-Type: application/json).")
    data = await request.json()
    if not isinstance(data, dict):
        raise ValueError("Body must be a JSON object.")
    return data


def _err(exc: Exception, code: int = 400) -> JSONResponse:
    diag.event("panel.failure", error=exc, status=code)
    return JSONResponse({"error": str(exc) or exc.__class__.__name__}, status_code=code)


LOAD_FIELDS = {"model", "instance", "preset", "context_length", "gpus", "cache_type_k",
               "cache_type_v", "n_cpu_moe", "parallel", "mtp", "offload_engram", "tensor_split",
               "wait_seconds"}


# An added style can carry CSS. This keeps the page from loading anything from other sites,
# whatever that CSS says.
_CSP = ("default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
        "font-src 'self' data:; object-src 'none'; base-uri 'none'")


class MonitorWindow:
    """Opens the monitor in its own frameless window (monitor_window.py), one at a time."""

    def __init__(self) -> None:
        self.proc: subprocess.Popen | None = None

    @staticmethod
    def available() -> bool:
        return importlib.util.find_spec("webview") is not None

    def open(self, base: str, style: str, fx: str, background: str) -> str:
        if self.proc is not None and self.proc.poll() is None:
            return "already open"
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "unsloth_mcp.monitor_window", "--base", base, "--style", style, "--fx", fx,
             "--background", background],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **_no_window())
        return "opened"


def _on_this_pc(request: Request) -> bool:
    return (request.url.hostname in _LOCAL_HOSTS and request.client is not None
            and request.client.host in _LOCAL_HOSTS)


def add_panel_routes(mcp: MCPServer, ctl: Controller) -> None:
    library = styles.Library()
    style = ctl.cfg.mcp.panel_style if library.valid(ctl.cfg.mcp.panel_style) else "smolagent"
    page = (STATIC / "panel.html").read_text(encoding="utf-8").replace(
        'data-style="smolagent"', f'data-style="{style}"', 1)

    @mcp.custom_route("/", methods=["GET"], include_in_schema=False)
    async def index(_request: Request) -> Response:
        diag.event("panel.open")
        return HTMLResponse(page, headers={"Content-Security-Policy": _CSP})

    monitor_page = (STATIC / "monitor.html").read_text(encoding="utf-8").replace(
        'data-style="smolagent"', f'data-style="{style}"', 1)
    sampler, window = telemetry.Sampler(), MonitorWindow()

    @mcp.custom_route("/monitor", methods=["GET"], include_in_schema=False)
    async def monitor(request: Request) -> Response:
        diag.event("panel.monitor")
        # pywebview builds the functions behind the frameless window's buttons with `new Function`, so
        # that one window needs unsafe-eval. The page itself never turns text into code.
        own = request.query_params.get("window") == "1"
        csp = f"{_CSP}; script-src 'self' 'unsafe-eval'" if own else _CSP
        return HTMLResponse(monitor_page, headers={"Content-Security-Policy": csp})

    @mcp.custom_route("/api/monitor", methods=["GET"], include_in_schema=False)
    async def readings(_request: Request) -> Response:
        try:
            data = await anyio.to_thread.run_sync(sampler.read)
            # only a starting engine is asked for its state: that is what notices it has become ready
            starting = [s for s in ctl.mgr.all() if s.maybe_starting]
            states = [await anyio.to_thread.run_sync(s.status) for s in starting]
            busy = [i for st in states if st["state"] == "starting" for i in st["gpu_indices"] or []]
            return JSONResponse({**data, "gpu_colors": ctl.cfg.mcp.gpu_colors, "loading": busy},
                                headers={"Cache-Control": "no-store"})
        except Exception as exc:  # noqa: BLE001  shown in the monitor
            return _err(exc, 500)

    @mcp.custom_route("/api/monitor/window", methods=["POST"], include_in_schema=False)
    async def monitor_window(request: Request) -> Response:
        # POST {style, fx, background}: open the frameless window on this PC. {"native": false}
        # tells the page to open an ordinary browser window instead.
        if not _same_origin(request):
            return _err(PermissionError("Cross-site request refused."), 403)
        try:
            body = await _json_body(request)
            if not _on_this_pc(request) or not window.available():
                return JSONResponse({"native": False})
            wanted, fx = str(body.get("style") or ""), str(body.get("fx") or "full")
            colour = str(body.get("background") or "")
            state = window.open(str(request.base_url).rstrip("/"), wanted if library.valid(wanted) else style,
                                fx if fx in ("full", "calm", "off") else "full",
                                colour if re.fullmatch(r"#[0-9a-fA-F]{6}", colour) else "#111316")
            return JSONResponse({"native": True, "state": state})
        except Exception as exc:  # noqa: BLE001  shown in the panel
            return _err(exc)

    @mcp.custom_route("/static/{path:path}", methods=["GET"], include_in_schema=False)
    async def static(request: Request) -> Response:
        target = (STATIC / request.path_params["path"]).resolve()
        if STATIC.resolve() not in target.parents or not target.is_file() \
                or target.suffix not in _TYPES:
            return Response("Not found", status_code=404)
        return FileResponse(target, media_type=_TYPES[target.suffix],
                            headers={"Cache-Control": "no-cache"})

    @mcp.custom_route("/styles/{id}.css", methods=["GET"], include_in_schema=False)
    async def style_css(request: Request) -> Response:
        found = library.get(request.path_params["id"])
        if found is None:
            return Response("Not found", status_code=404)
        return Response(styles.stylesheet(found), media_type="text/css",
                        headers={"Cache-Control": "no-cache"})

    @mcp.custom_route("/styles/{id}/font/{n:int}", methods=["GET"], include_in_schema=False)
    async def style_font(request: Request) -> Response:
        found = library.get(request.path_params["id"])
        font = styles.font_file(found, request.path_params["n"]) if found else None
        if font is None:
            return Response("Not found", status_code=404)
        return Response(font[0], media_type=font[1], headers={"Cache-Control": "max-age=3600"})

    @mcp.custom_route("/api/styles", methods=["GET", "POST"], include_in_schema=False)
    async def style_list(request: Request) -> Response:
        # GET: every style. POST {file, filename}: add a design system (a packed style or a
        # tokens.json). POST {remove: id}: delete one the user added.
        if request.method == "GET":
            return JSONResponse({"styles": library.listing(), "default": style})
        if not _same_origin(request):
            return _err(PermissionError("Cross-site request refused."), 403)
        try:
            body = await _json_body(request)
            if "remove" in body:
                library.remove(str(body["remove"]))
                return JSONResponse({"styles": library.listing(), "default": style})
            added = styles.from_upload(body.get("file"), str(body.get("filename") or ""))
            library.add(added)
            diag.event("panel.style")
            return JSONResponse({"added": added["id"], "notes": added["notes"],
                                 "styles": library.listing(), "default": style})
        except Exception as exc:  # noqa: BLE001  shown in the panel
            return _err(exc)

    @mcp.custom_route("/api/diagnostics", methods=["GET"], include_in_schema=False)
    async def diagnostics(request: Request) -> Response:
        if (not _same_origin(request) or request.url.hostname not in _LOCAL_HOSTS
                or not request.client or request.client.host not in _LOCAL_HOSTS):
            return Response(status_code=403)
        return JSONResponse(diag.snapshot(300), headers={"Cache-Control": "no-store"})

    @mcp.custom_route("/brand/unsloth/{name}", methods=["GET"], include_in_schema=False)
    async def brand(request: Request) -> Response:
        # Unsloth's logo, only if the user fetched it (unsloth-mcp get-unsloth-logo).
        path = brand_file(request.path_params["name"])
        if path is None:
            return Response("Not found", status_code=404)
        return FileResponse(path, media_type="image/png", headers={"Cache-Control": "no-cache"})

    @mcp.custom_route("/api/state", methods=["GET"], include_in_schema=False)
    async def state(_request: Request) -> Response:
        try:
            return JSONResponse({
                "status": await ctl.status(),
                "presets": await ctl.presets(),
                "models": await ctl.models(),
                "connections": await ctl.connection_info(),
                "defaults": {"model": ctl.cfg.defaults.model, "gpus": ctl.cfg.defaults.gpus,
                             "preset": ctl.cfg.defaults.preset},
                "gpu_colors": ctl.cfg.mcp.gpu_colors,
                "pulse": ctl.cfg.mcp.pulse,
            })
        except Exception as exc:  # noqa: BLE001  shown in the panel
            return _err(exc, 500)

    @mcp.custom_route("/api/colors", methods=["GET", "POST"], include_in_schema=False)
    async def colors(request: Request) -> Response:
        # GET: each GPU's light colour and the saved swatches; POST {colors, saved} stores them
        from .config import load_user_colors, save_user_colors
        if request.method == "GET":
            return JSONResponse({"colors": ctl.cfg.mcp.gpu_colors, "saved": load_user_colors()["saved"],
                                 "pulse": ctl.cfg.mcp.pulse})
        if not _same_origin(request):
            return _err(PermissionError("Cross-site request refused."), 403)
        try:
            body = await _json_body(request)
            pulse = body.get("pulse", ctl.cfg.mcp.pulse)
            stored = save_user_colors({**ctl.cfg.mcp.gpu_colors, **(body.get("colors") or {})},
                                      body.get("saved") or [], pulse if isinstance(pulse, bool) else None)
            ctl.cfg.mcp.gpu_colors = {**ctl.cfg.mcp.gpu_colors, **stored["colors"]}
            if stored["pulse"] is not None:
                ctl.cfg.mcp.pulse = stored["pulse"]
            diag.event("panel.colors")
            return JSONResponse({"colors": ctl.cfg.mcp.gpu_colors, "saved": stored["saved"],
                                 "pulse": ctl.cfg.mcp.pulse})
        except Exception as exc:  # noqa: BLE001  shown in the panel
            return _err(exc)

    @mcp.custom_route("/api/fit", methods=["GET"], include_in_schema=False)
    async def fit(request: Request) -> Response:
        # ?gpus=0,1 grades every local model for those cards; ?model=<path> picks its cards
        try:
            q = request.query_params
            gpus = [g for g in (q.get("gpus") or "").split(",") if g.strip()]
            return JSONResponse(await ctl.fit(gpus or None, q.get("model") or None))
        except Exception as exc:  # noqa: BLE001  shown in the panel
            return _err(exc)

    @mcp.custom_route("/api/online", methods=["GET"], include_in_schema=False)
    async def online_list(request: Request) -> Response:
        # ?q=qwen lists repos; ?repo=unsloth/X-GGUF&gpus=0,1 lists its quants, graded
        try:
            q = request.query_params
            if q.get("repo"):
                gpus = [g for g in (q.get("gpus") or "").split(",") if g.strip()]
                return JSONResponse(await ctl.online_quants(q["repo"], gpus or None))
            return JSONResponse(await ctl.online_models(q.get("q") or ""))
        except Exception as exc:  # noqa: BLE001  shown in the panel
            return _err(exc)

    @mcp.custom_route("/api/download", methods=["GET", "POST"], include_in_schema=False)
    async def download(request: Request) -> Response:
        # GET: progress. POST {repo, quant, folder}: the plan (size, folder, disk space).
        # POST {..., confirm_bytes}: start it, once the user has confirmed that size.
        # POST {cancel: true}: stop it.
        if request.method == "GET":
            return JSONResponse({**ctl.downloads.status(), "folders": ctl.cfg.model_dirs})
        if not _same_origin(request):
            return _err(PermissionError("Cross-site request refused."), 403)
        try:
            body = await _json_body(request)
            if body.get("cancel"):
                return JSONResponse(ctl.downloads.cancel())
            repo, quant, folder = body.get("repo"), body.get("quant"), body.get("folder")
            if not isinstance(repo, str) or not isinstance(quant, str):
                raise ValueError("Give repo and quant.")
            if "confirm_bytes" not in body:
                return JSONResponse(await ctl.plan_download(repo, quant, folder))
            confirm = body["confirm_bytes"]
            if type(confirm) is not int:
                raise ValueError("confirm_bytes must be the plan's size_bytes.")
            diag.event("panel.download")
            return JSONResponse(await ctl.start_download(repo, quant, folder, confirm))
        except Exception as exc:  # noqa: BLE001  shown in the panel
            return _err(exc)

    @mcp.custom_route("/api/training", methods=["GET", "POST"], include_in_schema=False)
    async def training(request: Request) -> Response:
        # GET: how far setup is, progress, the waiting request and recent runs; ?options=1 lists
        # Studio's datasets and trained models instead. POST {action, ...}: connect {key},
        # disconnect, check {dataset}, request {model, dataset, ...}, start or decline
        # {request_id}, stop {job_id}, export {checkpoint, name}. Starting is only here, never an
        # MCP tool, so a run always has the user's say-so.
        runs = ctl.studio
        if request.method == "GET":
            try:
                if request.query_params.get("options"):
                    return JSONResponse({**await runs.datasets(),
                                         "trained": (await runs.checkpoints())["runs"]})
                out: dict[str, Any] = {**await runs.setup(), "request": runs.request_view(),
                                       "saved_key": bool(load_studio_key())}
                if out["stage"] == "ready":
                    out["status"] = await runs.status(200)
                    out["runs"] = (await runs.runs(5))["runs"]
                    out["export"] = await runs.export_status()
            except StudioError as exc:  # Studio being closed is normal, not a panel failure
                if request.query_params.get("options"):
                    return _err(exc)
                out["message"] = str(exc)
                out["stage"] = "key_refused" if exc.status in (401, 403) else "error"
            return JSONResponse(out)
        if not _same_origin(request):
            return _err(PermissionError("Cross-site request refused."), 403)
        try:
            body = await _json_body(request)
            action, rid = body.get("action"), str(body.get("request_id") or "")
            if action == "connect":
                await runs.connect(str(body.get("key") or ""))
                return JSONResponse({"connected": True})
            if action == "disconnect":
                runs.disconnect()
                return JSONResponse({"connected": False})
            if action == "check":
                return JSONResponse(await runs.datasets(check=str(body.get("dataset") or "")))
            if action == "request":
                spec = {k: v for k, v in body.items() if k in PANEL_FIELDS}
                return JSONResponse(await ctl.request_training(by="user", **{"model": "", **spec}))
            if action == "start":
                diag.event("panel.training_start")
                return JSONResponse(await ctl.start_training(rid))
            if action == "decline":
                return JSONResponse(runs.close(rid, "declined", "The user declined it."))
            if action == "stop":
                return JSONResponse(await runs.stop(body.get("job_id")))
            if action == "export":
                return JSONResponse(await runs.export(str(body.get("checkpoint") or ""),
                                                      str(body.get("name") or "")))
            raise ValueError("Unknown action.")
        except Exception as exc:  # noqa: BLE001  shown in the panel
            return _err(exc)

    @mcp.custom_route("/api/speed", methods=["GET", "POST"], include_in_schema=False)
    async def speed(request: Request) -> Response:
        # GET: recent speed results. POST {instance}: run a speed test on a loaded model.
        from .server import read_speed_log  # server imports this module
        if request.method == "GET":
            return JSONResponse({"results": read_speed_log(50)})
        if not _same_origin(request):
            return _err(PermissionError("Cross-site request refused."), 403)
        try:
            body = await _json_body(request)
            diag.event("panel.speed")
            return JSONResponse(await ctl.speed_test(str(body.get("instance") or "main")))
        except Exception as exc:  # noqa: BLE001  shown in the panel
            return _err(exc)

    @mcp.custom_route("/api/triple", methods=["POST"], include_in_schema=False)
    async def triple(request: Request) -> Response:
        if not _same_origin(request):
            return _err(PermissionError("Cross-site request refused."), 403)
        try:
            body = await _json_body(request)
            diag.event("panel.profile")
            return JSONResponse(await ctl.triple(body["assignments"], body.get("preview") is not False))
        except Exception as exc:
            return _err(exc)

    @mcp.custom_route("/api/triple/last", methods=["GET"], include_in_schema=False)
    async def triple_last(_request: Request) -> Response:
        # the last one-model-per-GPU setup that loaded (prefills the panel; the tray reloads it)
        from .server import load_last_profile  # server imports this module
        return JSONResponse({"assignments": load_last_profile()})

    @mcp.custom_route("/api/load", methods=["POST"], include_in_schema=False)
    async def load(request: Request) -> Response:
        if not _same_origin(request):
            return _err(PermissionError("Cross-site request refused."), 403)
        try:
            body = await _json_body(request)
            unknown = set(body) - LOAD_FIELDS
            if unknown:
                raise ValueError(f"Unknown field(s): {sorted(unknown)}")
            body.setdefault("wait_seconds", 0)
            diag.event("panel.load")
            return JSONResponse(await ctl.load(**body))
        except Exception as exc:  # noqa: BLE001
            return _err(exc)

    @mcp.custom_route("/api/unload", methods=["POST"], include_in_schema=False)
    async def unload(request: Request) -> Response:
        if not _same_origin(request):
            return _err(PermissionError("Cross-site request refused."), 403)
        try:
            body = await _json_body(request)
            diag.event("panel.unload")
            return JSONResponse(await ctl.unload(body.get("instance")))
        except Exception as exc:  # noqa: BLE001
            return _err(exc)

    @mcp.custom_route("/api/logs", methods=["GET"], include_in_schema=False)
    async def logs(request: Request) -> Response:
        instance = request.query_params.get("instance", "main")
        return JSONResponse(ctl.logs(instance, 200))
