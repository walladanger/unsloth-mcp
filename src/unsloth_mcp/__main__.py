"""Command line entry point.

  unsloth-mcp [--config PATH] [--stdio]     run the MCP server and control panel
  unsloth-mcp get-unsloth-logo              download Unsloth's logo for the Unsloth styles
"""

from __future__ import annotations

import argparse
import sys

from .config import load_config
from .server import build_server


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


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["get-unsloth-logo"]:
        return get_logo_main()
    ap = argparse.ArgumentParser(prog="unsloth-mcp", description=__doc__)
    ap.add_argument("--config", help="Path to config.toml (default ~/.unsloth-mcp/config.toml)")
    ap.add_argument("--stdio", action="store_true",
                    help="Serve over stdio for one client instead of shared HTTP")
    ap.add_argument("--host", help="Override [mcp] host")
    ap.add_argument("--port", type=int, help="Override [mcp] port")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    if args.host:
        cfg.mcp.host = args.host
    if args.port:
        cfg.mcp.port = args.port

    mcp, _sup = build_server(cfg)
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
