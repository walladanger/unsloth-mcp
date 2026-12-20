"""Unsloth's logo for the Unsloth panel styles and tray icon, fetched onto this PC on request.

The logo is Unsloth AI's trademark, so it is not shipped with unsloth-mcp. Running
`unsloth-mcp get-unsloth-logo` downloads it from Unsloth's public GitHub repository into
~/.unsloth-mcp/brand/unsloth/ for local use. Without it, the Unsloth styles show a text label
and the tray shows its plain status icon.
"""

from __future__ import annotations

import os
from pathlib import Path
from urllib.parse import quote

import httpx

SOURCE = "https://raw.githubusercontent.com/unslothai/unsloth/main/"
# served name -> path in github.com/unslothai/unsloth
FILES = {
    "sticker-96.png": "studio/frontend/public/favicon.png",
    "logo-white-text.png": "images/unsloth logo white text.png",
    "logo-black-text.png": "images/unsloth logo black text.png",
}


def brand_dir() -> Path:
    env = os.environ.get("UNSLOTH_MCP_BRAND_DIR")
    return Path(env) if env else Path.home() / ".unsloth-mcp" / "brand" / "unsloth"


def brand_file(name: str) -> Path | None:
    """The local copy of one logo file, if it has been fetched."""
    if name not in FILES:
        return None
    p = brand_dir() / name
    return p if p.is_file() else None


def fetch(source: str = SOURCE) -> list[Path]:
    """Download the logo files; shrink the wide logos if Pillow is installed."""
    dest = brand_dir()
    dest.mkdir(parents=True, exist_ok=True)
    saved = []
    with httpx.Client(timeout=60, follow_redirects=True) as client:
        for name, path in FILES.items():
            r = client.get(source + quote(path))
            r.raise_for_status()
            if not r.content.startswith(b"\x89PNG"):
                raise RuntimeError(f"{path} did not download as a PNG image")
            target = dest / name
            target.write_bytes(r.content)
            _shrink(target)
            saved.append(target)
    (dest / "README.txt").write_text(
        "Unsloth AI's logo, downloaded from github.com/unslothai/unsloth for local use by "
        "unsloth-mcp's Unsloth styles. It is Unsloth's trademark; do not redistribute it.\n",
        encoding="utf-8")
    return saved


def _shrink(path: Path) -> None:
    try:
        from PIL import Image
    except ImportError:
        return
    try:
        with Image.open(path) as im:
            if im.width <= 640:
                return
            im = im.convert("RGBA")
        im.thumbnail((640, 200))
        im.save(path, optimize=True)
    except (OSError, ValueError):
        pass  # keep the file as downloaded
