"""One image reader for every image path in the agent (load-time screen, runners, encoders, packaged predictor).

`to_rgb` forces three 8-bit channels whatever the file holds: greyscale (L, 1), palette (P, with or without
transparency), RGBA / LA, CMYK, YCbCr, and 16-bit or float greyscale (I;16*, I, F), which PIL's own
convert("RGB") clips to white, so they are rescaled by their range first. `scan` opens and fully decodes each
file (a truncated JPEG fails only at decode time) and reports mode and size, or None when unreadable.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np


def to_rgb(im):
    from PIL import Image
    if im.mode in ("I", "F") or im.mode.startswith("I;16"):
        a = np.asarray(im, dtype=np.float64)
        lo, hi = float(np.nanmin(a)), float(np.nanmax(a))
        a = np.zeros_like(a) if hi <= lo else (a - lo) / (hi - lo) * 255.0
        im = Image.fromarray(np.nan_to_num(a).round().astype(np.uint8), mode="L")
    elif im.mode == "P" and "transparency" in im.info:
        im = im.convert("RGBA")
    if im.mode in ("RGBA", "LA", "PA"):
        bg = Image.new("RGB", im.size, (255, 255, 255))  # transparent areas read as white, not as black
        bg.paste(im.convert("RGBA"), mask=im.convert("RGBA").getchannel("A"))
        return bg
    return im if im.mode == "RGB" else im.convert("RGB")


def open_rgb(path):
    """The decoded RGB image; raises on a missing, truncated or undecodable file."""
    from PIL import Image
    with Image.open(path) as im:
        im.load()
        return to_rgb(im)


def _probe(path) -> dict | None:
    from PIL import Image
    try:
        with Image.open(path) as im:
            mode, size = im.mode, im.size
            im.load()  # full decode: header-only checks miss truncated files
        return {"mode": mode, "w": int(size[0]), "h": int(size[1])}
    except Exception:  # noqa: BLE001 - any failure to decode means unreadable
        return None


def scan(paths, workers: int = 8) -> list[dict | None]:
    """Per path {mode, w, h}, or None when the file cannot be decoded. Decoding releases the GIL, so threads."""
    paths = [str(p) for p in paths]
    if len(paths) < 64:
        return [_probe(p) for p in paths]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(_probe, paths, chunksize=32))


def readable(paths) -> np.ndarray:
    return np.array([r is not None for r in scan(paths)], dtype=bool)
