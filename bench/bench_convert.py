#!/usr/bin/env python3
"""Benchmark of the converter (TDMS -> HDF5, raw binary, TDMS) against npTDMS.

Writes synthetic TDMS files (16 x 4M float64 = 512 MB each by default):
    multi  500 segments (plain data: kernel byte copy)
    small  20000 small segments (small pieces: one pass per channel family)
    inter  interleaved data, 1000 segments (DAQ style)
and measures, for each format:
    ours        Converter with fsync (the GUI default: the data is on the disk)
    ours, no sync
    npTDMS      TdmsFile.read + as_hdf / ndarray.tofile / TdmsWriter (all data in RAM)
Each run is a child process (peak RAM per run); the page cache is warm,
outputs are deleted and the disk is synced before each run. Output is
markdown on stdout; progress goes to stderr. No Qt needed.

    python3 bench/bench_convert.py > bench_convert.md
    python3 bench/bench_convert.py --samples 1000000 --files multi   # quick
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for p in (str(ROOT), str(ROOT / "tests")):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402

perf = time.perf_counter
SUFFIX = {"hdf5": ".h5", "bin": ".bin", "tdms": ".tdms"}


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


# -- synthetic files ------------------------------------------------------------

def _data(nch: int, n: int) -> list[np.ndarray]:
    rng = np.random.default_rng(1)
    i = np.arange(n, dtype=np.float64)
    return [100.0 * c + np.sin(i / (4096.0 + 97 * c)) + rng.standard_normal(n) for c in range(nch)]


def write_segments(path: str, nch: int, n: int, nseg: int) -> None:
    from nptdms import ChannelObject, GroupObject, RootObject, TdmsWriter

    data = _data(nch, n)
    cuts = np.linspace(0, n, nseg + 1).round().astype(np.int64)
    with TdmsWriter(path) as w:
        for k in range(nseg):
            a, b = int(cuts[k]), int(cuts[k + 1])
            objs = [RootObject({"name": "convert benchmark"})] + [GroupObject(f"Group {g}") for g in range(4)] \
                if k == 0 else []
            for c in range(nch):
                props = {"wf_increment": 1e-4, "unit_string": "V"} if k == 0 else None
                objs.append(ChannelObject(f"Group {c % 4}", f"Channel {c:02d}", data[c][a:b], props))
            w.write_segment(objs)


def write_interleaved(path: str, nch: int, n: int, nseg: int) -> None:
    from engine_helpers import write_raw

    chans = [(f"Channel {c:02d}", d, {"wf_increment": 1e-4}) for c, d in enumerate(_data(nch, n))]
    write_raw(path, "DAQ", chans, -(-n // nseg), interleaved=True)


# -- one measurement (child process) ---------------------------------------------

def _mem_kb(key: str) -> float:
    """VmRSS / VmHWM of this process in kB (Linux). ru_maxrss would include the parent
    process (Linux keeps the high-water mark of the forked copy over exec)."""
    try:
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith(key + ":"):
                    return float(line.split()[1])
    except OSError:
        pass
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def child(args) -> None:
    """Convert once; print {"s": seconds, "mb": peak RAM in MB above the start (after imports)}."""
    import h5py  # noqa: F401  (all imports before the baseline: both sides measured the same way)
    from nptdms import RootObject, TdmsFile, TdmsWriter

    from tdmsviewer import convert as cv
    from tdmsviewer.tdmsfile import TdmsSource

    base = _mem_kb("VmRSS")
    src_path, fmt, impl, out = args.child
    if impl.startswith("ours"):
        t0 = perf()
        src = TdmsSource(src_path)
        conv = cv.Converter(src, out, fmt, sync=impl == "ours")
        for _ in conv.run():
            pass
        src.close()
        dt = perf() - t0
    else:
        t0 = perf()
        f = TdmsFile.read(src_path)
        if fmt == "hdf5":
            f.as_hdf(out).close()
        elif fmt == "bin":
            with open(out, "wb") as fh:
                for g in f.groups():
                    for c in g.channels():
                        c[:].tofile(fh)
        else:
            with TdmsWriter(out) as w:
                w.write_segment([RootObject(f.properties)] + list(f.groups())
                                + [c for g in f.groups() for c in g.channels()])
        dt = perf() - t0
    print(json.dumps({"s": dt, "mb": max(0.0, _mem_kb("VmHWM") - base) / 1024.0}))


def warm(path: str) -> None:
    with open(path, "rb", buffering=0) as fh:
        while fh.read(16 << 20):
            pass


def measure(src: str, fmt: str, impl: str, workdir: Path, repeat: int) -> tuple[float, float]:
    best_s, best_mb = float("inf"), 0.0
    for _ in range(repeat):
        for f in workdir.glob("out*"):
            f.unlink()
        os.sync()
        warm(src)
        time.sleep(0.3)
        out = str(workdir / f"out{SUFFIX[fmt]}")
        r = subprocess.run([sys.executable, __file__, "--child", src, fmt, impl, out], capture_output=True, text=True,
                           timeout=3600)
        if r.returncode != 0:
            raise RuntimeError(f"{impl} {fmt} failed:\n{r.stderr}")
        res = json.loads(r.stdout.strip().splitlines()[-1])
        if res["s"] < best_s:
            best_s, best_mb = res["s"], res["mb"]
    return best_s, best_mb


def open_times(src: str, workdir: Path) -> tuple[list, list]:
    """Open time and one 1000-sample read: the source and its TDMS conversion (viewer and npTDMS)."""
    from nptdms import TdmsFile

    from tdmsviewer import convert as cv
    from tdmsviewer.tdmsfile import TdmsSource

    conv_path = str(workdir / "converted.tdms")
    s = TdmsSource(src)
    for _ in cv.Converter(s, conv_path, "tdms", sync=False).run():
        pass
    s.close()
    rows = []
    for path in (src, conv_path):
        warm(path)
        t0 = perf()
        s = TdmsSource(path)
        t_view = perf() - t0
        nseg = s.model.n_segments
        s.close()
        t0 = perf()
        with TdmsFile.open(path) as f:
            ch = f.groups()[0].channels()[0]
            n = len(ch)
            ch[n // 2:n // 2 + 1000]
        t_np = perf() - t0
        rows.append((nseg, t_view, t_np))
    os.remove(conv_path)
    return rows[0], rows[1]


# -- report ----------------------------------------------------------------------------

def environment() -> str:
    import h5py
    import nptdms

    cpu = platform.processor() or "?"
    try:
        with open("/proc/cpuinfo") as fh:
            cpu = next(line.split(":", 1)[1].strip() for line in fh if line.startswith("model name"))
    except (OSError, StopIteration):
        pass
    mem = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    return (f"Python {platform.python_version()}, numpy {np.__version__}, npTDMS {nptdms.__version__}, "
            f"h5py {h5py.__version__} (HDF5 {h5py.version.hdf5_version}); {os.cpu_count()} CPUs ({cpu}), "
            f"{mem:.1f} GiB RAM, kernel {platform.release()}.")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--channels", type=int, default=16)
    ap.add_argument("--samples", type=int, default=4_000_000, help="samples per channel")
    ap.add_argument("--files", default="multi,small,inter", help="multi, small, inter")
    ap.add_argument("--formats", default="hdf5,bin,tdms")
    ap.add_argument("--repeat", type=int, default=2, help="runs per measurement (best is shown)")
    ap.add_argument("--workdir", default=None, help="folder for the files (needs about 3 file sizes free)")
    ap.add_argument("--no-naive", action="store_true", help="skip the npTDMS baseline")
    ap.add_argument("--child", nargs=4, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.child:
        child(args)
        return 0
    workdir = Path(args.workdir or tempfile.mkdtemp(prefix="tdmsconv-"))
    workdir.mkdir(parents=True, exist_ok=True)
    nch, n = args.channels, args.samples
    size_mb = nch * n * 8 / 1e6
    files = {"multi": ("500 segments", lambda p: write_segments(p, nch, n, 500)),
             "small": ("20000 small segments", lambda p: write_segments(p, nch, n, 20_000)),
             "inter": ("interleaved, 1000 segments", lambda p: write_interleaved(p, nch, n, 1000))}
    rows = []
    opens = []
    try:
        for key in [f for f in args.files.split(",") if f]:
            label, make = files[key]
            path = str(workdir / f"{key}.tdms")
            log(f"writing {key} ({size_mb:.0f} MB) ...")
            make(path)
            for fmt in [f for f in args.formats.split(",") if f]:
                log(f"  {key} -> {fmt}")
                s_sync, mb = measure(path, fmt, "ours", workdir, args.repeat)
                s_fast, _ = measure(path, fmt, "ours-nosync", workdir, args.repeat)
                if args.no_naive:
                    s_np, mb_np = float("nan"), float("nan")
                else:
                    s_np, mb_np = measure(path, fmt, "nptdms", workdir, args.repeat)
                rows.append((label, fmt, s_sync, s_fast, s_np, mb, mb_np))
            if key == "small":
                opens.append((label, *open_times(path, workdir)))
            os.remove(path)
    finally:
        if args.workdir is None:
            shutil.rmtree(workdir, ignore_errors=True)
    print(f"Converter benchmark: {nch} channels x {n:,} float64 samples ({size_mb:.0f} MB per file), warm page "
          f"cache, best of {args.repeat}. ours = with fsync (data on the disk); no sync = like npTDMS "
          f"(data may still be in the page cache).\n")
    print("| File | Format | ours | ours, no sync | npTDMS | Gain (no sync) | RAM ours | RAM npTDMS |")
    print("|---|---|---|---|---|---|---|---|")
    for label, fmt, a, b, c, m1, m2 in rows:
        gain = f"{c / b:.1f}x" if c == c else "-"
        print(f"| {label} | {fmt} | {a:.2f} s | {b:.2f} s | {c:.2f} s | {gain} | {m1:.0f} MB | {m2:.0f} MB |")
    for label, (n0, v0, p0), (n1, v1, p1) in opens:
        print(f"\nOpen + read 1000 samples, {label}: source {n0} segments: viewer {v0 * 1e3:.0f} ms, npTDMS "
              f"{p0 * 1e3:.0f} ms. Converted TDMS ({n1} segments): viewer {v1 * 1e3:.0f} ms, npTDMS "
              f"{p1 * 1e3:.0f} ms.")
    print(f"\n{environment()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
