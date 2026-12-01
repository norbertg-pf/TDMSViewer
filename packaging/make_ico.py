#!/usr/bin/env python3
"""Make a Windows icon (.ico) from the SVG icon of the viewer.

    python make_ico.py tdmsviewer/icon.svg tdmsviewer.ico

The icon holds PNG images of 16 to 256 px (Windows Vista and later). Qt
(PySide6 or PyQt5, installed with the viewer) draws the SVG; no other
package is needed. install-windows.ps1 runs it.
"""

from __future__ import annotations

import os
import struct
import sys

SIZES = (16, 20, 24, 32, 40, 48, 64, 128, 256)


def _qt():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")  # no window, also without a desktop session
    try:
        from PySide6.QtCore import QBuffer, QIODevice
        from PySide6.QtGui import QGuiApplication, QImage, QPainter
        from PySide6.QtSvg import QSvgRenderer
    except ImportError:
        from PyQt5.QtCore import QBuffer, QIODevice
        from PyQt5.QtGui import QGuiApplication, QImage, QPainter
        from PyQt5.QtSvg import QSvgRenderer
    return QBuffer, QIODevice, QGuiApplication, QImage, QPainter, QSvgRenderer


def png_images(svg_path: str, sizes=SIZES) -> list[tuple[int, bytes]]:
    """(size, PNG bytes) of the SVG drawn at each size (transparent background)."""
    QBuffer, QIODevice, QGuiApplication, QImage, QPainter, QSvgRenderer = _qt()
    app = QGuiApplication.instance() or QGuiApplication([sys.argv[0]])  # noqa: F841 (Qt needs it)
    renderer = QSvgRenderer(svg_path)
    if not renderer.isValid():
        raise ValueError(f"not a valid SVG file: {svg_path}")
    out = []
    for size in sizes:
        img = QImage(size, size, QImage.Format.Format_ARGB32)
        img.fill(0)
        painter = QPainter(img)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        renderer.render(painter)
        painter.end()
        buf = QBuffer()
        buf.open(QIODevice.OpenModeFlag.WriteOnly)
        if not img.save(buf, "PNG"):
            raise RuntimeError("Qt cannot write PNG images")
        out.append((size, bytes(buf.data())))
    return out


def ico_bytes(images: list[tuple[int, bytes]]) -> bytes:
    """ICO file of PNG images: 6-byte header, 16-byte entry per image, then the images."""
    head = struct.pack("<HHH", 0, 1, len(images))  # reserved, type 1 = icon, count
    offset = len(head) + 16 * len(images)
    entries, blobs = [], []
    for size, png in images:
        # width, height (0 = 256), colors, reserved, planes, bits per pixel, size, offset
        entries.append(struct.pack("<BBBBHHII", size % 256, size % 256, 0, 0, 1, 32, len(png), offset))
        blobs.append(png)
        offset += len(png)
    return head + b"".join(entries) + b"".join(blobs)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 2:
        print("usage: make_ico.py ICON.svg OUTPUT.ico", file=sys.stderr)
        return 2
    data = ico_bytes(png_images(args[0]))
    tmp = args[1] + ".part"
    with open(tmp, "wb") as fh:
        fh.write(data)
    os.replace(tmp, args[1])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
