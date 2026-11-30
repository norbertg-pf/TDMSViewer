"""Slow and half-synced files (for example a Google Drive mount).

Summary
    A network drive can need seconds per read, and a file that is still
    syncing can have parts that are not on the disk yet. The window must
    never wait for such a read, an open must show progress and stop when
    the user opens another file, and missing parts must never show as data.
"""

from __future__ import annotations

import os
import threading
import time

import numpy as np
import pytest
from nptdms import ChannelObject, TdmsWriter
from nptdms.reader import TdmsReader

pytest.importorskip("pytestqt")

import test_gui  # noqa: E402

from tdmsviewer import engine as eng  # noqa: E402
from tdmsviewer import fastread  # noqa: E402
from tdmsviewer import tdmsfile  # noqa: E402
from tdmsviewer.fastread import WouldBlock  # noqa: E402
from tdmsviewer.tdmsfile import OpenCancelled, TdmsSource  # noqa: E402

# Fixtures and helpers of test_gui.py.
win = test_gui.win
gui_file = test_gui.gui_file
_open = test_gui._open


def _write(path, segments=8, n=100_000, channels=3) -> str:
    """`segments` segments of `channels` float64 channels; values = sample index + channel * 1e9."""
    with TdmsWriter(str(path)) as w:
        for s in range(segments):
            i = np.arange(s * n, (s + 1) * n, dtype=np.float64)
            w.write_segment([ChannelObject("G", f"c{k}", i + k * 1e9) for k in range(channels)])
    return str(path)


def _drop_cache(path: str) -> bool:
    """Drop the file from the OS page cache. False if this OS cannot."""
    if not hasattr(os, "posix_fadvise"):
        return False
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)
    return True


# -- nowait reads -------------------------------------------------------------------------

def test_nowait_read_gives_cached_bytes_and_never_waits(tmp_path):
    path = _write(tmp_path / "a.tdms")
    src = TdmsSource(path)
    try:
        r = src.fast_reader(1)
        assert r is not None
        ref = r.read(0, r.length)  # normal read: fills the page cache
        np.testing.assert_array_equal(ref, np.arange(r.length) + 1e9)
        if fastread._RWF_NOWAIT is None:  # no non-blocking read on this OS: always WouldBlock
            with pytest.raises(WouldBlock):
                r.read(0, 10, nowait=True)
            return
        np.testing.assert_array_equal(r.read(0, r.length, nowait=True), ref)
        if not _drop_cache(path):
            return
        try:
            r.read(r.length - 1000, r.length, nowait=True)
        except WouldBlock:
            pass
        else:  # pragma: no cover - file system keeps every page (tmpfs)
            pytest.skip("this file system keeps the file in the page cache")
    finally:
        src.close()


def test_nowait_errors_mean_would_block(monkeypatch, tmp_path):
    """EAGAIN (not cached) and EOPNOTSUPP (FUSE, NFS) both mean: read it on another thread."""
    import errno

    path = _write(tmp_path / "a.tdms", segments=2, n=1000)
    src = TdmsSource(path)
    try:
        r = src.fast_reader(0)
        for code in (errno.EAGAIN, errno.EOPNOTSUPP):
            def fail(*a, code=code):
                raise OSError(code, os.strerror(code))

            monkeypatch.setattr(fastread, "_RWF_NOWAIT", 8)
            monkeypatch.setattr(fastread.os, "preadv", fail)
            with pytest.raises(WouldBlock):
                r.read(0, 10, nowait=True)
        monkeypatch.undo()

        def eio(*a):
            raise OSError(errno.EIO, "I/O error")

        monkeypatch.setattr(fastread, "_RWF_NOWAIT", 8)
        monkeypatch.setattr(fastread.os, "preadv", eio)
        with pytest.raises(OSError) as ei:  # a real read error is not hidden as "not cached"
            r.read(0, 10, nowait=True)
        assert not isinstance(ei.value, WouldBlock)
    finally:
        src.close()


# -- the window never waits for the disk -----------------------------------------------------

@pytest.fixture
def slow_reads(monkeypatch):
    """Every blocking fast read waits 50 ms (a network drive). Records the threads that read."""
    readers: list[threading.Thread] = []
    real = fastread._readinto_at

    def slow(fd, mv, off):
        readers.append(threading.current_thread())
        time.sleep(0.05)
        return real(fd, mv, off)

    monkeypatch.setattr(fastread, "_readinto_at", slow)
    monkeypatch.setattr(fastread, "_RWF_NOWAIT", None)  # nothing counts as cached (like FUSE)
    return readers


def test_window_thread_never_waits_for_reads(qtbot, win, slow_reads, tmp_path, monkeypatch):
    """Table, Start index, cursor and copy: every disk read runs on the engine threads."""
    monkeypatch.setattr(eng, "ram_budget_bytes", lambda: 0)  # all channels stay on disk
    path = _write(tmp_path / "slow.tdms", segments=4, n=50_000)
    with qtbot.waitSignal(win.engine.opened, timeout=20_000):
        win.open_file(path)
    m = win.values_model
    qtbot.waitUntil(lambda: m.rowCount() > 0 and m.data(m.index(0, 2)) is not None, timeout=20_000)
    assert m.data(m.index(0, 2)) == repr(2e9)
    win.start_spin.setValue(150_000)  # rows in the last segment
    qtbot.waitUntil(lambda: m.start == 150_000 and m.data(m.index(0, 0)) is not None, timeout=20_000)
    assert m.data(m.index(0, 0)) == repr(150_000.0)
    win.values_view.selectAll()
    win._copy_values()  # async copy: the worker reads
    qtbot.waitUntil(lambda: win._copy_job is None, timeout=20_000)
    assert slow_reads, "the test must read through the slow path"
    assert threading.main_thread() not in slow_reads


def test_values_table_fills_without_cached_bytes(qtbot, win, gui_file, monkeypatch):
    """No page cache read possible (FUSE, Windows): the table fills from the worker."""
    monkeypatch.setattr(fastread, "_RWF_NOWAIT", None)
    monkeypatch.setattr(eng, "ram_budget_bytes", lambda: 0)
    _open(qtbot, win, gui_file)
    m = win.values_model
    qtbot.waitUntil(lambda: m.rowCount() > 0 and m.data(m.index(1, 1)) is not None, timeout=10_000)
    assert m.data(m.index(1, 1)) == repr(0.1)  # ramp


# -- half-synced files: holes are never data ---------------------------------------------------

def _sparse_copy(src: str, dst: str, keep: int, tail_from: int | None = None) -> None:
    """Copy of src with only bytes [0, keep) (and [tail_from, end)) written; the rest is a hole."""
    data = open(src, "rb").read()
    with open(dst, "wb") as f:
        f.write(data[:keep])
        if tail_from is not None:
            f.seek(tail_from)
            f.write(data[tail_from:])
        f.truncate(len(data))


def _has_hole(path: str) -> bool:
    """True if the file system reports a hole before the end of this file."""
    if not hasattr(os, "SEEK_HOLE"):
        return False
    fd = os.open(path, os.O_RDONLY)
    try:
        return os.lseek(fd, 0, os.SEEK_HOLE) < os.fstat(fd).st_size
    finally:
        os.close(fd)


@pytest.mark.parametrize("middle", [False, True], ids=["tail_missing", "middle_missing"])
def test_half_synced_file_shows_only_bytes_on_disk(tmp_path, middle):
    """A full-size file with a hole (sync in progress): data stops before the hole, no zeros."""
    full = _write(tmp_path / "full.tdms", segments=8, n=100_000)
    size = os.path.getsize(full)
    keep = size // 2 + 12_345  # inside a segment
    half = str(tmp_path / "half.tdms")
    _sparse_copy(full, half, keep, tail_from=(size * 3 // 4) // 65536 * 65536 if middle else None)
    if not _has_hole(half):
        pytest.skip("this file system does not report holes")
    src = TdmsSource(half)
    try:
        end = src.model.missing_from
        assert end is not None and keep - 4096 <= end <= keep
        assert any("not complete on this disk" in w for w in src.model.warnings)
        cut = str(tmp_path / "cut.tdms")  # the same bytes as a cut-off file (no hole): the reference
        with open(full, "rb") as f, open(cut, "wb") as g:
            g.write(f.read(end))
        ref = TdmsSource(cut)
        try:
            assert [c.length for c in src.model.channels] == [c.length for c in ref.model.channels]
        finally:
            ref.close()
        assert all(c.fast for c in src.model.channels)
        for c in src.model.channels:
            k = int(c.name[1:])
            a = src.read(c.id, 0, c.length)
            np.testing.assert_array_equal(a, np.arange(c.length) + k * 1e9)  # no fake zeros at the end
    finally:
        src.close()


def test_complete_file_with_zero_holes_is_not_cut(tmp_path):
    """Real zero data stored as holes (ZFS compression, cp --sparse=always): the file is complete."""
    path = str(tmp_path / "zeros.tdms")
    n = 100_000
    with TdmsWriter(path) as w:
        for s in range(4):
            w.write_segment([ChannelObject("G", "ramp", np.arange(s * n, (s + 1) * n, dtype=np.float64)),
                             ChannelObject("G", "zero", np.zeros(n))])  # 800 kB of zeros per segment
    data = open(path, "rb").read()
    sparse = str(tmp_path / "sparse.tdms")
    blk = 4096
    with open(sparse, "wb") as f:  # like cp --sparse=always: zero blocks become holes
        for i in range(0, len(data), blk):
            b = data[i:i + blk]
            if b.count(0) == len(b):
                f.seek(len(b), os.SEEK_CUR)
            else:
                f.write(b)
        f.truncate(len(data))
    if not _has_hole(sparse):
        pytest.skip("this file system does not report holes")
    src = TdmsSource(sparse)
    try:
        assert src.model.missing_from is None and not src.model.warnings
        assert [c.length for c in src.model.channels] == [4 * n, 4 * n]
        np.testing.assert_array_equal(src.read(0, 0, 4 * n), np.arange(4 * n, dtype=np.float64))
        assert not src.read(1, 0, 4 * n).any()
    finally:
        src.close()


def test_file_without_holes_is_not_cut(tmp_path):
    path = _write(tmp_path / "a.tdms", segments=3, n=10_000)
    src = TdmsSource(path)
    try:
        assert src.model.missing_from is None and not src.model.warnings
    finally:
        src.close()


# -- open: progress and cancel ---------------------------------------------------------------

def test_open_reports_progress_in_file_order(tmp_path):
    path = _write(tmp_path / "a.tdms", segments=20, n=10_000)
    size = os.path.getsize(path)
    calls = []
    src = TdmsSource(path, progress=lambda done, total, text: calls.append((done, total, text)))
    try:
        table = [(d, t) for d, t, text in calls if text == "Reading the segment table"]
        assert len(table) >= 20 and all(t == size for _d, t in table)
        assert [d for d, _t in table] == sorted(d for d, _t in table)
        checks = [(d, t) for d, t, text in calls if text.startswith("Checking")]
        assert checks and all(0 <= d < t for d, t in checks)
        assert src._progress is None  # no callback after the open
    finally:
        src.close()


def test_open_can_be_cancelled_and_cleans_up(tmp_path):
    path = _write(tmp_path / "a.tdms", segments=20, n=10_000)
    fd_dir = "/proc/self/fd"
    before = len(os.listdir(fd_dir)) if os.path.isdir(fd_dir) else None
    for stop_at in (1, 10, "Checking"):
        n = [0]

        def progress(done, total, text, stop_at=stop_at):
            n[0] += 1
            if n[0] == stop_at or (isinstance(stop_at, str) and text.startswith(stop_at)):
                raise OpenCancelled

        with pytest.raises(OpenCancelled):
            TdmsSource(path, progress=progress)
        assert getattr(tdmsfile._segment_hook, "fn", None) is None
    if before is not None:
        assert len(os.listdir(fd_dir)) == before  # every file handle is closed
    src = TdmsSource(path)  # a normal open after the cancelled ones
    try:
        assert not src.model.warnings and all(c.fast for c in src.model.channels)
    finally:
        src.close()


def test_checks_run_in_file_order(tmp_path, monkeypatch):
    """Verification reads in one forward pass over the file, not one pass per channel."""
    path = str(tmp_path / "a.tdms")
    with TdmsWriter(path) as w:  # segment sizes vary like DAQ batches: no merged runs, many probes
        for s in range(40):
            n = 2_000 + s % 3
            w.write_segment([ChannelObject("G", f"c{k}", np.full(n, float(s))) for k in range(4)])
    seen = []
    real = fastread._probe

    def probe(fh, seg, *a):
        seen.append(seg.data_position)
        return real(fh, seg, *a)

    monkeypatch.setattr(fastread, "_probe", probe)
    src = TdmsSource(path)
    try:
        assert all(c.fast for c in src.model.channels)
        assert len(seen) > 40 and seen == sorted(seen)
    finally:
        src.close()


@pytest.fixture
def stuck_open(monkeypatch):
    """TdmsSource of files named 'stuck*' blocks (like a read on a stalled network drive)."""
    release = threading.Event()
    closed = []
    real = eng.TdmsSource

    class Src(real):
        def __init__(self, path, *a, **kw):
            if os.path.basename(path).startswith("stuck"):
                release.wait(30)
            super().__init__(path, *a, **kw)

        def close(self):
            closed.append(self.path)
            super().close()

    monkeypatch.setattr(eng, "TdmsSource", Src)
    yield release, closed
    release.set()


def test_new_open_does_not_wait_for_a_stuck_open(qtbot, win, tmp_path, stuck_open):
    release, closed = stuck_open
    stuck = _write(tmp_path / "stuck.tdms", segments=2, n=1000)
    good = _write(tmp_path / "good.tdms", segments=2, n=1000)
    opened = []
    win.engine.opened.connect(lambda gen, model: opened.append(model.path))
    win.open_file(stuck)
    qtbot.wait(200)
    assert "Opening stuck.tdms" in win.status_label.text()
    t = time.perf_counter()
    with qtbot.waitSignal(win.engine.opened, timeout=5000):
        win.open_file(good)
    assert time.perf_counter() - t < 3.0
    assert win.model is not None and win.model.path == os.path.abspath(good)
    release.set()  # the stuck read returns: its source must be closed, never shown
    qtbot.waitUntil(lambda: os.path.abspath(stuck) in closed, timeout=5000)
    qtbot.wait(200)
    assert opened == [os.path.abspath(good)]
    assert win.model.path == os.path.abspath(good)


def test_quit_does_not_wait_for_a_stuck_open(qtbot, tmp_path, stuck_open):
    stuck = _write(tmp_path / "stuck.tdms", segments=2, n=1000)
    engine = eng.DataEngine()
    engine.open(stuck)
    time.sleep(0.2)
    t = time.perf_counter()
    engine.shutdown()
    assert time.perf_counter() - t < 1.0
    assert not engine._thread.is_alive()
    # The stuck open thread holds no reference: the engine (a QObject) is deleted
    # here, on its own thread, not later on the open thread.
    import gc
    import weakref

    ref = weakref.ref(engine)
    del engine
    gc.collect()
    assert ref() is None
    assert any(t.name == "tdms-open" and t.is_alive() for t in threading.enumerate())


def test_open_progress_shows_in_the_status_line(qtbot, win, tmp_path, monkeypatch):
    path = _write(tmp_path / "a.tdms", segments=30, n=1000)
    real = TdmsReader._read_segment_metadata  # with the progress hook of tdmsfile

    def slow(self, *a, **k):  # 30 segments x 30 ms: the status line updates while it opens
        time.sleep(0.03)
        return real(self, *a, **k)

    monkeypatch.setattr(TdmsReader, "_read_segment_metadata", slow)
    texts = []
    win.engine.progress.connect(lambda gen, frac, text: texts.append(text))
    with qtbot.waitSignal(win.engine.opened, timeout=10_000):
        win.open_file(path)
        qtbot.waitUntil(lambda: "Reading the segment table" in win.status_label.text(), timeout=5000)
    assert any("Reading the segment table:" in t and " GB" in t for t in texts)


def test_warnings_stay_with_their_thread():
    """An open that was given up (own thread) cannot add warnings to the next file."""
    import logging

    cap = tdmsfile._capture
    cap.clear()
    lg = logging.getLogger("nptdms.tests_threads")
    t = threading.Thread(target=lambda: lg.warning("from the old open"))
    t.start()
    t.join()
    lg.warning("from this thread")
    assert cap.take() == ["from this thread"]
    assert cap.take() == []
    tdmsfile._notes.bad_time = True
    seen = []
    t = threading.Thread(target=lambda: seen.append(tdmsfile._notes.bad_time))
    t.start()
    t.join()
    assert seen == [False]
    tdmsfile.reset_thread_notes()
    assert tdmsfile._notes.bad_time is False
