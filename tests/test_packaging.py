"""Packaging tests: Windows installer files, icon, launcher entry, command line without a console."""

from __future__ import annotations

import os
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PACKAGING = ROOT / "packaging"


def _load_make_ico():
    sys.path.insert(0, str(PACKAGING))
    try:
        import make_ico
    finally:
        sys.path.remove(str(PACKAGING))
    return make_ico


def test_make_ico_writes_all_sizes(tmp_path):
    """The .ico holds PNG images of 16 to 256 px; each image is the icon at that size."""
    from pyqtgraph.Qt.QtGui import QImage

    make_ico = _load_make_ico()
    out = tmp_path / "tdmsviewer.ico"
    assert make_ico.main([str(ROOT / "tdmsviewer" / "icon.svg"), str(out)]) == 0
    data = out.read_bytes()
    reserved, kind, count = struct.unpack_from("<HHH", data)
    assert (reserved, kind, count) == (0, 1, len(make_ico.SIZES))
    end = 6 + 16 * count
    for i, size in enumerate(make_ico.SIZES):
        w, h, colors, _r, planes, bpp, length, offset = struct.unpack_from("<BBBBHHII", data, 6 + 16 * i)
        assert (w or 256, h or 256, colors, planes, bpp) == (size, size, 0, 1, 32)
        assert offset == end and data[offset:offset + 8] == b"\x89PNG\r\n\x1a\n"
        end += length
        img = QImage()
        assert img.loadFromData(data[offset:offset + length], "PNG")
        assert (img.width(), img.height()) == (size, size)
        assert img.pixelColor(0, 0).alpha() == 0  # transparent corner (rounded frame)
        assert img.pixelColor(size // 2, size // 2).alpha() == 255
    assert end == len(data)
    assert not (tmp_path / "tdmsviewer.ico.part").exists()


def test_make_ico_refuses_bad_svg(tmp_path):
    make_ico = _load_make_ico()
    bad = tmp_path / "bad.svg"
    bad.write_text("not svg")
    with pytest.raises(ValueError):
        make_ico.main([str(bad), str(tmp_path / "x.ico")])
    assert make_ico.main([]) == 2


def test_gui_launcher_entry():
    """pip makes tdmsviewer-gui.exe (no console) from this entry; the installer needs it."""
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    section = text.split("[project.gui-scripts]", 1)[1].split("\n[", 1)[0]
    assert re.search(r'^tdmsviewer-gui = "tdmsviewer\.app:main"$', section, re.M)
    assert re.search(r'^tdmsviewer = "tdmsviewer\.app:main"$', text, re.M)  # console command for --to


def test_windows_scripts_are_plain_ascii_and_crlf():
    """Windows PowerShell 5.1 reads a file without BOM as ANSI: ASCII only. cmd.exe needs CRLF."""
    ps1 = (PACKAGING / "install-windows.ps1").read_bytes()
    cmd = (PACKAGING / "install-windows.cmd").read_bytes()
    assert ps1.isascii() and cmd.isascii()
    assert b"\r\n" in cmd and cmd.count(b"\n") == cmd.count(b"\r\n")
    assert b"[pyside6,hdf5]" in ps1  # installs the HDF5 output too
    assert b"install-windows.ps1" in cmd


def test_installer_parses_in_powershell():
    """No syntax error (Windows PowerShell or PowerShell 7, where installed)."""
    shell = shutil.which("powershell") or shutil.which("pwsh")
    if shell is None:
        pytest.skip("PowerShell not installed")
    script = str(PACKAGING / "install-windows.ps1").replace("'", "''")
    code = (f"$e = $null; [void][System.Management.Automation.Language.Parser]::ParseFile('{script}', "
            "[ref]$null, [ref]$e); if ($e) { $e | ForEach-Object { $_.ToString() }; exit 1 }")
    r = subprocess.run([shell, "-NoProfile", "-NonInteractive", "-Command", code], capture_output=True, text=True,
                       timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr


def test_cli_without_console(tmp_path, scenario):
    """tdmsviewer-gui.exe has no console: sys.stdout and sys.stderr are None. --to must still work."""
    path, _b, _n = scenario("waveform")
    out = tmp_path / "o.tdms"
    code = ("import sys; sys.stdout = sys.stderr = None; from tdmsviewer.app import main; "
            "rc1 = main(['--to', 'tdms', sys.argv[1], '-o', sys.argv[2]]); "
            "rc2 = main(['--to', 'tdms', sys.argv[1], '-o', sys.argv[2]]); "  # exists: error message to None
            "rc3 = main(['--version']); "
            "open(sys.argv[3], 'w').write(f'{rc1} {rc2} {rc3}')")
    flag = tmp_path / "rc.txt"
    r = subprocess.run([sys.executable, "-c", code, path, str(out), str(flag)], cwd=ROOT, capture_output=True,
                       text=True, timeout=120, env=dict(os.environ, QT_QPA_PLATFORM="offscreen"))
    assert r.returncode == 0, r.stderr
    assert flag.read_text() == "0 1 0"
    assert out.exists()
