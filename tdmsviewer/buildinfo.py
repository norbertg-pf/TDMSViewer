"""Build number of the running viewer: which code runs, for the About box and --version.

Summary
    Build text: "build 35 (a967505, 2026-11-30)". The build number is the
    git commit count of the code; the hash and the date name the commit.
    ", local changes" is added if the files differ from that commit.

Sources (first that exists)
    1. Source folder (git checkout, also the DAQ Universal submodule): git.
    2. Installed copy (packaging/install-ubuntu.sh): the file _build.txt
       that the installer writes next to this module.
    3. Neither: "" (unknown build).

The git calls run on a background thread at start-up (capture()), so the
text names the code that was loaded, also if the folder changes later.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import threading

_PKG_DIR = os.path.dirname(os.path.abspath(__file__))
_STAMP = os.path.join(_PKG_DIR, "_build.txt")
_TIMEOUT_S = 3.0

_lock = threading.Lock()
_done = threading.Event()
_text = ""
_started = False


def _git(root: str, *args: str) -> str:
    """Output of one git command in root ("" on any error). Takes no git locks."""
    env = dict(os.environ, GIT_OPTIONAL_LOCKS="0", LC_ALL="C")
    try:
        r = subprocess.run(["git", "-C", root, *args], capture_output=True, text=True, timeout=_TIMEOUT_S,
                           env=env, stdin=subprocess.DEVNULL,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))  # Windows: no console flash
    except (OSError, subprocess.SubprocessError):
        return ""
    return r.stdout.strip() if r.returncode == 0 else ""


def git_text(root: str) -> str:
    """Build text of the git checkout in root, or "" if root is not one.

    Args:
        root: folder that holds .git (the TDMSViewer folder).

    Returns:
        For example "build 35 (a967505, 2026-11-30)" or "" (no git, no repository).
    """
    count = _git(root, "rev-list", "--count", "HEAD")
    head = _git(root, "log", "-1", "--format=%h %cs")
    if not count.isdigit() or not head:
        return ""
    sha, _, date = head.partition(" ")
    text = f"build {count} ({sha}, {date})" if date else f"build {count} ({sha})"
    if _git(root, "status", "--porcelain", "--untracked-files=no"):
        text = text[:-1] + ", local changes)"
    return text


def _compute() -> str:
    root = os.path.dirname(_PKG_DIR)
    if os.path.exists(os.path.join(root, ".git")):  # this package is the tdmsviewer/ folder of a checkout
        text = git_text(root)
        if text:
            return text
    try:
        with open(_STAMP, encoding="utf-8") as fh:
            return fh.read().strip()
    except OSError:
        return ""


def _run() -> None:
    global _text
    try:
        _text = _compute()
    finally:
        _done.set()


def capture() -> None:
    """Start to read the build text on a background thread (at start-up, does not block)."""
    global _started
    with _lock:
        if _started:
            return
        _started = True
    threading.Thread(target=_run, name="tdms-buildinfo", daemon=True).start()


def text(wait_s: float = _TIMEOUT_S) -> str:
    """Build text, for example "build 35 (a967505, 2026-11-30)"; "" if unknown.

    Args:
        wait_s: longest wait for the background read of capture().
    """
    capture()
    _done.wait(wait_s)
    return _text


def version_text() -> str:
    """Version and build, for example "1.1.0, build 35 (a967505, 2026-11-30)"."""
    from . import __version__

    build = text()
    return f"{__version__}, {build}" if build else __version__


def _main(argv: list[str] | None = None) -> int:
    """Installer helper: write the build text of a source folder into this installed copy."""
    ap = argparse.ArgumentParser(prog="python -m tdmsviewer.buildinfo")
    ap.add_argument("--stamp", metavar="SOURCE_DIR", required=True,
                    help="TDMSViewer source folder (git checkout) that this copy was installed from")
    args = ap.parse_args(argv)
    build = git_text(os.path.abspath(args.stamp))
    if os.path.exists(os.path.join(os.path.dirname(_PKG_DIR), ".git")):
        print("not stamped: this is a source folder (git gives the build)", file=sys.stderr)
        return 0
    with open(_STAMP, "w", encoding="utf-8") as fh:
        fh.write(build + "\n")
    print(build or "unknown build (no git repository)")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
