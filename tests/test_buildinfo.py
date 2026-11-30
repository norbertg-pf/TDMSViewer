"""Build number: git checkout, installed copy (stamp), --version and the About box."""

from __future__ import annotations

import os
import shutil
import subprocess

import pytest

from tdmsviewer import __version__, buildinfo

pytest.importorskip("pytestqt")

import test_gui  # noqa: E402

win = test_gui.win  # main window fixture (own settings folder)

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")


def _git(root, *args) -> str:
    env = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t", GIT_COMMITTER_NAME="t",
               GIT_COMMITTER_EMAIL="t@t", GIT_AUTHOR_DATE="2026-11-30T12:00:00Z",
               GIT_COMMITTER_DATE="2026-11-30T12:00:00Z")
    return subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True, text=True,
                          env=env).stdout.strip()


@pytest.fixture
def repo(tmp_path):
    """A git checkout with 2 commits and a tdmsviewer/ folder."""
    root = tmp_path / "TDMSViewer"
    (root / "tdmsviewer").mkdir(parents=True)
    _git(root, "init", "-q")
    for k in range(2):
        (root / "tdmsviewer" / "a.py").write_text(f"x = {k}\n")
        _git(root, "add", "-A")
        _git(root, "commit", "-q", "-m", f"c{k}")
    return root


def test_git_text_names_the_commit(repo):
    sha = _git(repo, "log", "-1", "--format=%h")
    assert buildinfo.git_text(str(repo)) == f"build 2 ({sha}, 2026-11-30)"
    (repo / "tdmsviewer" / "a.py").write_text("x = 9\n")  # edited, not committed
    assert buildinfo.git_text(str(repo)) == f"build 2 ({sha}, 2026-11-30, local changes)"


def test_git_text_outside_a_repository_is_empty(tmp_path):
    assert buildinfo.git_text(str(tmp_path)) == ""


def test_source_folder_uses_git_and_copy_uses_stamp(repo, tmp_path, monkeypatch):
    pkg = repo / "tdmsviewer"
    monkeypatch.setattr(buildinfo, "_PKG_DIR", str(pkg))
    monkeypatch.setattr(buildinfo, "_STAMP", str(pkg / "_build.txt"))
    assert buildinfo._compute().startswith("build 2 (")
    # An installed copy: no .git next to the package, the installer's stamp names the build.
    copy = tmp_path / "site-packages" / "tdmsviewer"
    copy.mkdir(parents=True)
    monkeypatch.setattr(buildinfo, "_PKG_DIR", str(copy))
    monkeypatch.setattr(buildinfo, "_STAMP", str(copy / "_build.txt"))
    assert buildinfo._compute() == ""  # unknown: no git, no stamp
    assert buildinfo._main(["--stamp", str(repo)]) == 0
    assert buildinfo._compute() == buildinfo.git_text(str(repo))


def test_stamp_is_never_written_into_a_source_folder(repo, monkeypatch):
    pkg = repo / "tdmsviewer"
    monkeypatch.setattr(buildinfo, "_PKG_DIR", str(pkg))
    monkeypatch.setattr(buildinfo, "_STAMP", str(pkg / "_build.txt"))
    assert buildinfo._main(["--stamp", str(repo)]) == 0
    assert not (pkg / "_build.txt").exists()


def test_version_option_prints_version_and_build(capsys, monkeypatch):
    from tdmsviewer import app

    monkeypatch.setattr(buildinfo, "text", lambda wait_s=3.0: "build 7 (abc1234, 2026-11-30)")
    assert app.main(["--version"]) == 0
    assert capsys.readouterr().out.strip() == f"tdmsviewer {__version__}, build 7 (abc1234, 2026-11-30)"


def test_this_checkout_has_a_build_number():
    root = os.path.dirname(os.path.dirname(os.path.abspath(buildinfo.__file__)))
    if not os.path.exists(os.path.join(root, ".git")):
        pytest.skip("not a git checkout")
    assert buildinfo.text().startswith("build ")


def test_about_box_shows_the_build(qtbot, win, monkeypatch):
    from tdmsviewer import mainwindow

    shown = []
    monkeypatch.setattr(buildinfo, "text", lambda wait_s=3.0: "build 7 (abc1234, 2026-11-30)")
    monkeypatch.setattr(mainwindow.QMessageBox, "about", staticmethod(lambda parent, title, text: shown.append(text)))
    win._show_about()
    assert shown and f"TDMS Viewer {__version__}" in shown[0] and "build 7 (abc1234, 2026-11-30)" in shown[0]
