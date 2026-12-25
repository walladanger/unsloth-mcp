"""Command line entry point.

  unsloth-mcp [--config PATH] [--stdio]     run the MCP server and control panel
  unsloth-mcp measure [--preset NAME ...]   load each preset once and report memory and speed
  unsloth-mcp delegate --task FILE ...      give the local model a small coding job, get a patch
  unsloth-mcp models [--all] [--json]       list the local GGUF models and exit
  unsloth-mcp get-unsloth-logo              download Unsloth's logo for the Unsloth styles
  unsloth-mcp add-style FOLDER_OR_FILE      add a design system to the control panel
  unsloth-mcp pack-style FOLDER [-o FILE]   pack a design system and its fonts into one file
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import load_config
from .coding import apply_coding_defaults
from . import diagnostics as diag

COMPONENT = "server"


def measure_main(argv: list[str]) -> int:
    from .measure import run_measure

    ap = argparse.ArgumentParser(
        prog="unsloth-mcp measure",
        description="Load the model once with each preset, record the VRAM, RAM and speed it "
                    "really uses, and suggest preset thresholds. Close the MCP server and "
                    "Unsloth Studio first, so nothing else holds the GPUs.")
    ap.add_argument("--config", help="Path to config.toml (default ~/.unsloth-mcp/config.toml)")
    ap.add_argument("--preset", action="append", dest="presets",
                    help="Preset to test (repeat for more). Default: every preset, in order.")
    ap.add_argument("--model", help="Model name or path (default: [defaults] model)")
    ap.add_argument("--gpus", help="GPUs for this run only, by number or name, e.g. 4070 to "
                                   "measure a small model there (default: [defaults] gpus)")
    ap.add_argument("--tensor-split", help="Share of the model per GPU for this run, e.g. 1,1")
    ap.add_argument("--max-tokens", type=int, default=256, help="Length of the timed reply")
    ap.add_argument("--report-dir", help="Where to save the JSON report (default ~/.unsloth-mcp)")
    ap.add_argument("--scan-only", action="store_true",
                    help="Only list GPUs, free memory and model folders; load nothing")
    args = ap.parse_args(argv)
    with diag.span("config"):
        cfg = load_config(args.config)
    if args.gpus:  # this run only; config.toml is not changed
        cfg.defaults.gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    if args.tensor_split is not None:
        cfg.defaults.tensor_split = args.tensor_split.strip()
    for preset in cfg.presets.values():  # the command line wins over a preset's own choice
        for key, given in (("gpus", args.gpus), ("tensor_split", args.tensor_split)):
            if given is not None:
                preset.settings.pop(key, None)
    return run_measure(cfg, presets=args.presets, model=args.model, max_tokens=args.max_tokens,
                       report_dir=args.report_dir, scan_only=args.scan_only)


def get_logo_main() -> int:
    from .brand import brand_dir, fetch

    try:
        for path in fetch():
            print(f"saved {path}")
    except Exception as exc:  # noqa: BLE001
        print(f"Could not download the Unsloth logo: {exc}", file=sys.stderr)
        return 1
    print(f"Unsloth's logo is in {brand_dir()} for the Unsloth panel styles and tray icon. "
          "It is Unsloth's trademark: keep it on this PC.")
    return 0


def style_main(command: str, argv: list[str]) -> int:
    from . import styles

    ap = argparse.ArgumentParser(prog=f"unsloth-mcp {command}")
    ap.add_argument("source", help="A design system folder with a tokens.json, or a packed style file")
    if command == "pack-style":
        ap.add_argument("-o", "--output", help="Where to write the file (default: ./<id>.json)")
    args = ap.parse_args(argv)
    try:
        style = styles.pack(args.source)
        if command == "add-style":
            path = styles.Library().add(style)
            print(f"Added {style['name']} ({path}). Reload the control panel and open Style to use it.")
        else:
            path = Path(args.output or f"{style['id']}.json")
            path.write_text(json.dumps(style, ensure_ascii=False), encoding="utf-8")
            print(f"Wrote {path} ({path.stat().st_size / 1000:.0f} KB).")
    except (styles.StyleError, OSError) as exc:
        print(exc, file=sys.stderr)
        return 1
    for note in style["notes"]:
        print(f"Note: {note}")
    return 0


def models_main(argv: list[str]) -> int:
    from .models import scan_model_dirs

    ap = argparse.ArgumentParser(
        prog="unsloth-mcp models",
        description="List the GGUF models in the [models] dirs of config.toml and stop; no server "
                    "is started.")
    ap.add_argument("--config", help="Path to config.toml (default ~/.unsloth-mcp/config.toml)")
    ap.add_argument("--all", action="store_true", dest="all_models",
                    help="Also list helper files (MTP heads, DFlash drafts)")
    ap.add_argument("--json", action="store_true", dest="as_json",
                    help="Print the models as JSON instead of one line each")
    args = ap.parse_args(argv)
    with diag.span("config"):
        cfg = load_config(args.config)
    models = scan_model_dirs(cfg.model_dirs)
    if not args.all_models:  # helper files are loaded beside a model, not on their own
        models = [m for m in models if not m.helper]
    if args.as_json:
        print(json.dumps([m.as_dict() for m in models], indent=2))
        return 0
    if not models:
        print("No models found")
        return 0
    for m in models:
        print(f"{m.name}  ({m.size_gb} GB)  {m.path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    return diag.launch(COMPONENT, _main, argv)


def _main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["measure"]:
        return measure_main(argv[1:])
    if argv[:1] == ["delegate"]:
        from .worker import delegate_main
        return delegate_main(argv[1:])
    if argv[:1] == ["models"]:
        return models_main(argv[1:])
    if argv[:1] == ["get-unsloth-logo"]:
        return get_logo_main()
    if argv[:1] in (["add-style"], ["pack-style"]):
        return style_main(argv[0], argv[1:])
    ap = argparse.ArgumentParser(prog="unsloth-mcp", description=__doc__)
    ap.add_argument("--config", help="Path to config.toml (default ~/.unsloth-mcp/config.toml)")
    ap.add_argument("--stdio", action="store_true",
                    help="Serve over stdio for one client instead of shared HTTP")
    ap.add_argument("--host", help="Override [mcp] host")
    ap.add_argument("--port", type=int, help="Override [mcp] port")
    ap.add_argument("--coding-model", help="Use a local GGUF as the 32K coding default")
    ap.add_argument("--coding-gpus", help="GPU indices for --coding-model, e.g. 0,1")
    args = ap.parse_args(argv)

    with diag.span("config"):
        cfg = load_config(args.config)
        if args.coding_model is not None:
            try:
                apply_coding_defaults(cfg, args.coding_model, args.coding_gpus)
            except ValueError as exc:
                ap.error(str(exc))
        elif args.coding_gpus is not None:
            ap.error("--coding-gpus requires --coding-model")
    if args.host:
        cfg.mcp.host = args.host
    if args.port:
        cfg.mcp.port = args.port

    with diag.span("server.import"):
        from .server import build_server
    with diag.span("server.build"):
        mcp, _sup = build_server(cfg)
    diag.event("stdio.start" if args.stdio else "http.bind", port=cfg.mcp.port,
               max_models=cfg.mcp.max_models, autoload=cfg.mcp.autoload_on_start)
    if args.stdio:
        mcp.run("stdio")
    else:
        print(f"unsloth-mcp: MCP endpoint http://{cfg.mcp.host}:{cfg.mcp.port}/mcp", file=sys.stderr)
        mcp.run(
            "streamable-http",
            host=cfg.mcp.host,
            port=cfg.mcp.port,
            max_request_body_size=cfg.mcp.max_request_mb * 1024 * 1024,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
