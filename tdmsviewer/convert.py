"""Convert TDMS files to HDF5, raw binary or TDMS: fast, checked, atomic.

Summary
    Converter(source, path, fmt).run() writes channels of an open
    TdmsSource to one new file. run() is a generator: each next() does a
    bounded step (about 32 MB or 50 ms), so the GUI engine can answer
    plot requests between steps. convert_file() and cli() run it to the
    end without Qt. The source file is never written.

Formats
    hdf5  One HDF5 group per TDMS group, one dataset per channel, in file
          order. Properties become attributes with their TDMS types.
          Contiguous datasets without compression: fastest to write and
          to read, and memory-mappable.
    bin   <name>.bin holds only the values: each channel contiguous,
          little endian, at a 64-byte aligned offset. <name>.json holds
          offsets, dtypes, counts, properties and string channels.
          Read it with numpy.fromfile or MATLAB fread.
    tdms  Contiguous blocks of 1 Mi values per channel ("defragmented"),
          one segment per block row. Equal segments have no metadata
          (28-byte header). Every TDMS reader opens it fast and reads any
          range with few large reads (npTDMS reads whole blocks).

Values
    Numbers keep their type and bytes. Timestamps: TDMS keeps the stored
    128-bit values; HDF5 and bin hold int64 ns since 1970-01-01 UTC.
    Scaled and DAQmx channels are written as their scaled values; their
    scaling properties are removed, so no tool scales them twice.
    A sample range moves wf_start_time (exact) by the cut samples.

How it is fast
    1. Plain channels: byte copy in the kernel (copy_file_range) in file
       order: one forward pass over the source. Fallback: merged pread +
       pwrite.
    2. HDF5: the datasets get their disk space when they are made; the
       values go straight to their file offsets (no HDF5 write path).
    3. Interleaved data or small pieces: one pass per channel family.
    4. npTDMS channels (DAQmx, scaled, timestamps): one data_chunks pass
       in interleaved or DAQmx files.

Reliability
    - Written as <path>.part and renamed only when complete, checked and
      on the disk (fsync). Cancel or error: the .part file is removed.
    - The free disk space is checked before the copy starts.
    - An independent reader (h5py, npTDMS, numpy) reads sample windows of
      every channel back and compares them with the source.
"""

from __future__ import annotations

import datetime as _dt
import errno
import fnmatch
import json
import math
import os
import shutil
import struct
import sys
import threading
import time
from concurrent import futures
from dataclasses import dataclass, field

import numpy as np
from nptdms.timestamp import TdmsTimestamp

from . import __version__, fastread
from .tdmsfile import KIND_EMPTY, KIND_STRING, KIND_TIME, RAW_TIME_DTYPE, TdmsSource, _raw_times, tdms_time_to_ns

FORMATS = {"hdf5": ".h5", "bin": ".bin", "tdms": ".tdms"}  # format -> default suffix
FORMAT_NAMES = {"hdf5": "HDF5", "bin": "raw binary", "tdms": "TDMS"}

STEP_BYTES = 32 << 20  # work of one step (one next() of run())
FAMILY_STEP_BYTES = 8 << 20  # family path: output buffers of all channels (one write per channel)
FAMILY_SUB_BYTES = 512 << 10  # family path: rows per read, small enough to stay in the CPU cache
STEP_SECONDS = 0.05  # or this time
COPY_BUF = 4 << 20  # read buffer of the pread + pwrite copy
GAP_MERGE = 64 << 10  # runs closer than this share one read (pread + pwrite copy)
BIN_ALIGN = 64  # each channel in a .bin file starts at a multiple of this
STRING_BLOCK = 1 << 16  # strings per step
TDMS_BLOCK = 1 << 20  # values per channel and TDMS segment
VERIFY_VALUES = 256  # values per check window
TIME_UNITS = "nanoseconds since 1970-01-01T00:00:00Z"
NO_TIME = int(np.iinfo(np.int64).min)  # int64 of NaT (timestamp without a value)
_MAX_IO = 1 << 30  # bytes per system call

# Copy order of plain runs: source file order (one forward pass; best for disks and network
# drives). Windows: output order. NTFS fills the gap before a write past the valid data length
# with zeros; in output order each byte is written once.
_SOURCE_ORDER = os.name != "nt"

# copy_file_range errors that mean "not for these files": use pread + pwrite.
_COPY_FALLBACK = frozenset(getattr(errno, n) for n in ("EXDEV", "ENOSYS", "EOPNOTSUPP", "ENOTSUP", "EINVAL",
                                                        "EPERM", "ETXTBSY") if hasattr(errno, n))

# -- TDMS format ------------------------------------------------------------------

_TOC_META, _TOC_NEWOBJ, _TOC_RAW = 1 << 1, 1 << 2, 1 << 3
_TDMS_VERSION = 4713
_NO_DATA = b"\xff\xff\xff\xff"
T_STRING, T_BOOL, T_TIME, T_C64, T_C128 = 0x20, 0x21, 0x44, 0x08000C, 0x10000D
_DTYPE_CODE = {"i1": 1, "i2": 2, "i4": 3, "i8": 4, "u1": 5, "u2": 6, "u4": 7, "u8": 8, "f4": 9, "f8": 10,
               "b1": T_BOOL, "c8": T_C64, "c16": T_C128}
_PROP_FMT = {1: "<b", 2: "<h", 3: "<i", 4: "<q", 5: "<B", 6: "<H", 7: "<I", 8: "<Q", 9: "<f", 10: "<d",
             0x19: "<f", 0x1A: "<d"}
_EXT_CODES = frozenset((11, 0x1B))  # EXT properties are read as float64: written as DBL
_CODE_NP = {1: np.int8, 2: np.int16, 3: np.int32, 4: np.int64, 5: np.uint8, 6: np.uint16, 7: np.uint32,
            8: np.uint64, 9: np.float32, 10: np.float64, 0x19: np.float32, 0x1A: np.float64, 11: np.float64,
            0x1B: np.float64, T_BOOL: np.bool_, T_C64: np.complex64, T_C128: np.complex128}
_EPOCH_OFFSET_S = 2_082_844_800  # seconds from 1904-01-01 (TDMS) to 1970-01-01 (Unix)
_ABSOLUTE_FROM_S = 366 * 86_400  # TDMS seconds of 1905-01-01: earlier wf_start_time is relative time
_I32 = struct.Struct("<I")


class ConvertError(Exception):
    """A conversion that cannot be done (the message tells why and what to do)."""


@dataclass
class ConvertResult:
    """What a finished conversion wrote."""

    path: str
    fmt: str
    files: list
    channels: int
    data_bytes: int
    seconds: float
    verified: bool
    synced: bool
    notes: list = field(default_factory=list)

    def summary(self) -> str:
        rate = self.data_bytes / self.seconds / 1e6 if self.seconds > 0 else 0.0
        done = ", checked" if self.verified else ""
        chans = f"{self.channels} channel{'' if self.channels == 1 else 's'}"
        return (f"Converted {chans} ({_size(self.data_bytes)}) to "
                f"{os.path.basename(self.path)} in {self.seconds:.2f} s ({rate:.0f} MB/s){done}.")


def _size(n: float) -> str:
    for unit in ("B", "kB", "MB", "GB"):
        if n < 1000 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1000.0
    return f"{n:.1f} TB"  # pragma: no cover


def default_output(src_path: str, fmt: str) -> str:
    """Output path next to the source: same name, new suffix (TDMS: _converted.tdms)."""
    base = os.path.splitext(os.path.abspath(src_path))[0]
    return base + ("_converted.tdms" if fmt == "tdms" else FORMATS[fmt])


def sidecar_path(bin_path: str) -> str:
    """JSON description of a raw binary file: same name, suffix .json."""
    return os.path.splitext(bin_path)[0] + ".json"


def output_files(path: str, fmt: str) -> list[str]:
    """Files that a conversion to `path` writes."""
    return [path, sidecar_path(path)] if fmt == "bin" else [path]


def _backup_path(final: str) -> str:
    """Name of an old output file while a raw binary pair is replaced (see Converter._install)."""
    return f"{final}.{os.getpid()}.old"


def written_paths(path: str, fmt: str) -> list[str]:
    """Every path that a conversion to `path` writes, renames or removes.

    Outputs, their .part files, the old files of a raw binary pair during
    the commit, and (TDMS) an old .tdms_index next to the output.
    """
    files = output_files(os.path.abspath(path), fmt)
    out = files + [p + ".part" for p in files]
    if len(files) > 1:
        out += [_backup_path(p) for p in files]
    if fmt == "tdms":
        out.append(files[0] + "_index")
    return out


# -- value encoding ---------------------------------------------------------------

def _tdms_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return _I32.pack(len(b)) + b


def _ts_parts(value) -> tuple[int, int]:
    """(seconds since 1904, 2**-64 s fractions) of a TDMS timestamp or a datetime64."""
    if isinstance(value, TdmsTimestamp):
        return int(value.seconds), int(value.second_fractions)
    if isinstance(value, np.datetime64) and not np.isnat(value):
        sec, rem = divmod(int(value.astype("datetime64[ns]").astype(np.int64)), 10**9)
        return sec + _EPOCH_OFFSET_S, ((rem << 64) + 500_000_000) // 10**9
    raise TypeError(f"not a timestamp: {value!r}")


def _iso(value) -> str:
    """UTC ISO 8601 text of a timestamp, exact to 1 ns: 2026-07-28T10:05:36.123456789Z."""
    if isinstance(value, TdmsTimestamp):
        t = tdms_time_to_ns(value.seconds, value.second_fractions)[()]
    else:
        t = np.datetime64(value, "ns")
    return "NaT" if np.isnat(t) else np.datetime_as_string(t, unit="ns") + "Z"


def _is_time(value) -> bool:
    return isinstance(value, (TdmsTimestamp, np.datetime64))


def _infer_code(value) -> int:
    """TDMS type code for a property value without a known code."""
    if isinstance(value, (bool, np.bool_)):
        return T_BOOL
    if isinstance(value, np.generic) and value.dtype.kind in "iufc":
        return _DTYPE_CODE.get(f"{value.dtype.kind}{value.dtype.itemsize}", T_STRING)
    if isinstance(value, int):
        if -2**31 <= value < 2**31:
            return 3
        if -2**63 <= value < 2**63:
            return 4
        return 8 if 0 <= value < 2**64 else T_STRING
    if isinstance(value, float):
        return 10
    if isinstance(value, complex):
        return T_C128
    if _is_time(value):
        return T_TIME
    return T_STRING


def _prop_payload(value, code) -> tuple[int, bytes]:
    """(TDMS type code, value bytes) of one property; the original code where it fits."""
    if code in _EXT_CODES:
        code = 10
    for c in (code, _infer_code(value)):
        try:
            if c in _PROP_FMT:
                return c, struct.pack(_PROP_FMT[c], value)
            if c == T_BOOL:
                return c, b"\x01" if value else b"\x00"
            if c == T_TIME:
                sec, frac = _ts_parts(value)
                return c, struct.pack("<Qq", frac, sec)
            if c in (T_C64, T_C128):
                z = complex(value)
                return c, struct.pack("<ff" if c == T_C64 else "<dd", z.real, z.imag)
            if c == T_STRING:
                return c, _tdms_str(value if isinstance(value, str) else str(value))
        except (struct.error, TypeError, ValueError, OverflowError):
            continue
    return T_STRING, _tdms_str(str(value))


def _h5_attr(value, code):
    """HDF5 attribute value of a property: numpy type of its TDMS type, timestamps as ISO text."""
    if code == T_TIME or _is_time(value):
        try:
            return _iso(value)
        except (TypeError, ValueError, OverflowError):
            return str(value)
    if isinstance(value, str):
        return value
    npt = _CODE_NP.get(code)
    if npt is not None:
        try:
            v = npt(value)
            if npt is np.bool_ or v == value or (isinstance(value, float) and math.isnan(value)):
                return v
        except (TypeError, ValueError, OverflowError):
            pass
    if isinstance(value, (bool, np.bool_)):
        return np.bool_(value)
    if isinstance(value, np.generic):
        return value
    if isinstance(value, int):
        return np.int64(value) if -2**63 <= value < 2**63 else (np.uint64(value) if value >= 0 else str(value))
    if isinstance(value, float):
        return np.float64(value)
    if isinstance(value, complex):
        return np.complex128(value)
    return str(value)


def _json_float(f: float):
    if math.isfinite(f):
        return f
    return "NaN" if math.isnan(f) else ("Infinity" if f > 0 else "-Infinity")


def _json_value(value):
    """JSON value of a property (strict JSON: no NaN tokens)."""
    if _is_time(value):
        try:
            return _iso(value)
        except (TypeError, ValueError, OverflowError):
            return str(value)
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return _json_float(float(value))
    if isinstance(value, (complex, np.complexfloating)):
        z = complex(value)
        return [_json_float(z.real), _json_float(z.imag)]
    return value if isinstance(value, str) else str(value)


_TYPE_NAMES = {1: "int8", 2: "int16", 3: "int32", 4: "int64", 5: "uint8", 6: "uint16", 7: "uint32", 8: "uint64",
               9: "float32", 10: "float64", 0x19: "float32", 0x1A: "float64", T_STRING: "string", T_BOOL: "bool",
               T_TIME: "timestamp", T_C64: "complex64", T_C128: "complex128"}


def _json_types(props: dict, codes: dict) -> dict:
    """TDMS type name of each property, the same type that a TDMS output writes (JSON values lose it)."""
    return {k: _TYPE_NAMES.get(_prop_payload(v, codes.get(k))[0], "string") for k, v in props.items()}


def _dtype_code(dt: np.dtype) -> int | None:
    return _DTYPE_CODE.get(f"{dt.kind}{dt.itemsize}")


def _group_path(name: str) -> str:
    return "/'" + name.replace("'", "''") + "'"


def _h5_name(name: str, used: set) -> str:
    """Valid, unique HDF5 link name: '/' and NUL become '_'."""
    s = name.replace("/", "_").replace("\0", "_")
    if s in ("", ".", ".."):
        s = "_" + s
    base, k = s, 2
    while s in used:
        s = f"{base}_{k}"
        k += 1
    used.add(s)
    return s


def _is_scale_key(key: str) -> bool:
    return key in ("NI_Number_Of_Scales", "NI_Scaling_Status") or key.startswith("NI_Scale[")


def _drop_scaling(props: dict, codes: dict) -> bool:
    """Remove NI scaling properties. True if some were removed."""
    keys = [k for k in props if _is_scale_key(k)]
    for k in keys:
        props.pop(k, None)
        codes.pop(k, None)
    return bool(keys)


def _shift_waveform(props: dict, codes: dict, i0: int) -> None:
    """Sample i0 becomes the first sample: move the waveform start by i0 * wf_increment.

    An absolute wf_start_time (1905 or later) moves exactly (to 2**-64 s);
    otherwise wf_start_offset moves (relative time, as LabVIEW writes it).
    """
    if i0 <= 0:
        return
    try:
        dt = float(props.get("wf_increment"))
    except (TypeError, ValueError):
        return
    if not (math.isfinite(dt) and dt > 0):
        return
    t = props.get("wf_start_time")
    if isinstance(t, TdmsTimestamp) and t.seconds >= _ABSOLUTE_FROM_S:
        p, q = dt.as_integer_ratio()  # dt == p / q exactly; q is a power of 2
        shift = q.bit_length() - 1
        add = (i0 * p) << 64
        add = (add + (1 << (shift - 1))) >> shift if shift else add
        total = (int(t.seconds) << 64) + int(t.second_fractions) + add
        props["wf_start_time"] = TdmsTimestamp(total >> 64, total & ((1 << 64) - 1))
        return
    try:
        off = float(props.get("wf_start_offset") or 0.0)
    except (TypeError, ValueError):
        off = 0.0
    props["wf_start_offset"] = off + i0 * dt
    if codes.get("wf_start_offset") not in (9, 10, 0x19, 0x1A):
        codes["wf_start_offset"] = 10


def _same_value(x, y) -> bool:
    if isinstance(x, TdmsTimestamp) or isinstance(y, TdmsTimestamp):
        return isinstance(x, TdmsTimestamp) and isinstance(y, TdmsTimestamp) and x == y
    if isinstance(x, float) and isinstance(y, float) and math.isnan(x) and math.isnan(y):
        return True
    return type(x) is type(y) and x == y


def _check_props(label: str, got: tuple, want: tuple) -> None:
    """Properties read back (values, codes) must be the written ones: names, order, values, types."""
    gp, gc = got
    wp, wc = want
    ok = list(gp) == list(wp) and all(
        _same_value(gp[k], wp[k]) and gc.get(k) == _prop_payload(wp[k], wc.get(k))[0] for k in wp)
    if not ok:
        raise ConvertError(f"Check failed: the properties of {label} differ in the written file.")


def _same_file(a: str, b: str) -> bool:
    try:
        if os.path.exists(a) and os.path.exists(b):
            return os.path.samefile(a, b)
    except OSError:
        pass
    return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def _remove(path: str) -> None:
    try:
        os.remove(path)
    except FileNotFoundError:
        pass


def _fsync_dir(path: str) -> None:
    """Make a rename in this folder durable (POSIX; Windows has no folder fsync)."""
    if os.name == "nt":
        return
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _h5py():
    try:
        import h5py
    except ImportError:
        raise ConvertError("HDF5 needs the Python package h5py. Install it: python3 -m pip install h5py") from None
    return h5py


# -- output file ------------------------------------------------------------------

if hasattr(os, "pwrite"):
    def _pwrite(fd: int, mv, offset: int) -> int:
        return os.pwrite(fd, mv, offset)
else:  # pragma: no cover - Windows (one writer thread per output file)
    def _pwrite(fd: int, mv, offset: int) -> int:
        os.lseek(fd, offset, os.SEEK_SET)
        return os.write(fd, mv)

_SHORT = "The TDMS file is shorter than its segment table (was it changed on the disk?)."


class _Output:
    """One output file: positional writes and byte copies (one writer thread)."""

    def __init__(self, path: str, create: bool):
        flags = os.O_WRONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_CLOEXEC", 0)
        if create:
            flags |= os.O_CREAT | os.O_TRUNC
        self.fd = os.open(path, flags, 0o666)
        self.kernel_copy = hasattr(os, "copy_file_range")
        self._buf = None

    def buffer(self) -> np.ndarray:
        if self._buf is None:
            self._buf = np.empty(COPY_BUF, dtype=np.uint8)
        return self._buf

    def write(self, data, offset: int) -> None:
        """Write all bytes of data (bytes or C-contiguous array) at offset."""
        mv = memoryview(data).cast("B")
        while mv.nbytes:
            n = _pwrite(self.fd, mv[:_MAX_IO], offset)
            if n <= 0:  # pragma: no cover - the OS raises instead
                raise OSError(errno.EIO, "write wrote nothing")
            mv = mv[n:]
            offset += n

    def copy(self, src_fd: int, s: int, d: int, n: int) -> None:
        """Copy n bytes: source offset s -> output offset d. Kernel copy, else read + write."""
        if self.kernel_copy:
            try:
                while n:
                    k = os.copy_file_range(src_fd, self.fd, min(n, _MAX_IO), s, d)
                    if k <= 0:
                        raise ConvertError(_SHORT)
                    s, d, n = s + k, d + k, n - k
                return
            except OSError as exc:
                if exc.errno not in _COPY_FALLBACK:
                    raise
                self.kernel_copy = False  # these files: read + write from here on
        buf = self.buffer()
        while n:
            k = min(n, buf.size)
            fastread.read_exact(src_fd, buf[:k], s)
            self.write(buf[:k], d)
            s, d, n = s + k, d + k, n - k

    def sync(self) -> None:
        os.fsync(self.fd)

    def close(self) -> None:
        if self.fd >= 0:
            fd, self.fd = self.fd, -1
            os.close(fd)


# -- plan ------------------------------------------------------------------------

@dataclass(eq=False)
class _Out:
    """One channel of the output."""

    info: object  # ChannelInfo
    i0: int  # source sample range [i0, i1)
    i1: int
    mode: str  # copy (byte runs), family (fast reader), values (npTDMS), string, empty
    dtype: np.dtype | None  # value type in the output (little endian); None: strings
    code: int | None  # TDMS type code in a TDMS output
    props: dict
    codes: dict
    reader: object = None
    scaled: bool = False
    strings: list | None = None
    blobs: list | None = None  # TDMS raw data of a string channel, one per block
    bvals: int = 1  # values per output block (HDF5, bin: all values in one block)
    dsts: list = field(default_factory=list)  # file offset of each block
    nbytes: int = 0
    name: str = ""  # HDF5 link name

    @property
    def n(self) -> int:
        return self.i1 - self.i0 if self.mode != "empty" else 0

    def place(self, offset: int) -> None:
        """All values in one block from this file offset (HDF5, bin)."""
        self.bvals = max(1, self.n)
        self.dsts = [offset]

    def blocks(self):
        """(first value, stop value, file offset) of each output block."""
        for k, dst in enumerate(self.dsts):
            v0 = k * self.bvals
            yield v0, min(self.n, v0 + self.bvals), dst


@dataclass(eq=False)
class _Group:
    name: str
    path: str
    props: dict
    codes: dict
    outs: list
    h5name: str = ""


# -- converter --------------------------------------------------------------------

class Converter:
    """Write channels of an open TdmsSource to a new HDF5, raw binary or TDMS file.

    Args:
        src: open TdmsSource. Use it only in the thread that runs run().
        path: output file. Existing files are replaced at the end.
        fmt: "hdf5", "bin" or "tdms".
        cids: channel ids to write (None: all channels and groups).
        ranges: {channel id: (first, stop)} sample ranges (default: all samples).
        sync: wait until the data is on the disk before the rename (fsync).
        verify: read sample windows back with an independent reader.
        executor: runs the final fsync and rename (run() yields meanwhile).

    run() yields (done bytes, total bytes, text). After the last step,
    `result` holds a ConvertResult. Closing run() early removes all
    partial output.
    """

    def __init__(self, src: TdmsSource, path: str, fmt: str, cids=None, ranges=None, *, sync: bool = True,
                 verify: bool = True, executor=None):
        if fmt not in FORMATS:
            raise ConvertError(f"Unknown format {fmt!r}. Use one of: {', '.join(FORMATS)}.")
        self.src = src
        self.path = os.path.abspath(path)
        self.fmt = fmt
        self.cids = None if cids is None else sorted({int(c) for c in cids})
        self.ranges = dict(ranges or {})
        self.sync = sync
        self.verify = verify
        self.executor = executor
        self.result: ConvertResult | None = None
        self.notes: list[str] = []
        n = len(src.model.channels)
        if self.cids is not None:
            if not self.cids:
                raise ConvertError("No channels to convert.")
            if self.cids[0] < 0 or self.cids[-1] >= n:
                raise ConvertError("Unknown channel id.")
        self._files = output_files(self.path, fmt)
        if fmt == "bin" and _same_file(self._files[0], self._files[1]):
            raise ConvertError("The binary file cannot have the suffix .json. Use for example .bin.")
        self._parts = [p + ".part" for p in self._files]
        self._part = self._parts[0]
        self._backups = [_backup_path(p) for p in self._files]  # old .bin/.json during the commit
        # No path that the conversion writes, renames or removes may be the source: also not a
        # temporary file (a source named result.h5.part) or the old index that is removed.
        for p in written_paths(self.path, fmt):
            for s in (src.path, src.path + "_index"):
                if _same_file(p, s):
                    raise ConvertError(f"The output would replace the open TDMS file (or its index): "
                                       f"{os.path.basename(p)}. Use another file name.")
        if fmt == "hdf5":
            _h5py()
        self._dir = os.path.dirname(self.path)
        self._outs: list[_Out] = []
        self._groups: list[_Group] = []
        self._root = ({}, {})
        self._out: _Output | None = None
        self._lock = threading.Lock()
        self._job = None
        self._done = False
        self._abort = False
        self._started = False
        self._total = 1
        self._done_bytes = 0
        self._mark = (0, 0.0)
        self._nul = 0
        self._t0 = 0.0
        self._segments = 0
        self._data_bytes = 0

    @property
    def committed(self) -> bool:
        """True when the output files are complete under their final names."""
        return self._done

    # -- steps ----------------------------------------------------------------

    def run(self):
        """Do the conversion (generator: one bounded step per next())."""
        if self._started:
            raise RuntimeError("run() can run only once")
        self._started = True
        self._t0 = time.perf_counter()
        self._mark = (0, self._t0)
        try:
            yield from self._plan()
            self._check_space()
            yield self._progress("Making the output file")
            if self.fmt == "hdf5":
                yield from self._create_hdf5()
            elif self.fmt == "tdms":
                self._create_tdms()
            else:
                self._create_bin()
            yield from self._copy()
            if self.fmt == "bin":
                self._write_json()
            if self.verify:
                yield self._progress("Checking the written file")
                self._verify()
            yield from self._commit_steps()
            self.notes.extend(self.src.drain_warnings())
            if self._nul:
                self.notes.append(f"{self._nul} strings contain NUL characters, which HDF5 strings cannot hold. "
                                  "They were written as U+FFFD.")
            n_ch = len(self._outs)
            self.result = ConvertResult(self.path, self.fmt, list(self._files), n_ch, self._data_bytes,
                                        time.perf_counter() - self._t0, self.verify, self.sync, self.notes)
        finally:
            self._cleanup()

    def _tick(self, nbytes: int) -> bool:
        """Count written bytes. True when the step is full (time to yield)."""
        self._done_bytes += int(nbytes)
        now = time.perf_counter()
        b, t = self._mark
        if self._done_bytes - b >= STEP_BYTES or now - t >= STEP_SECONDS:
            self._mark = (self._done_bytes, now)
            return True
        return False

    def _progress(self, text: str | None = None) -> tuple[int, int, str]:
        done = min(self._done_bytes, self._total)
        if text is None:
            text = (f"Converting to {FORMAT_NAMES[self.fmt]}: {_size(done)} of {_size(self._total)}")
        return done, self._total, text

    # -- plan -----------------------------------------------------------------

    def _plan(self):
        src = self.src
        sel = None if self.cids is None else set(self.cids)
        props, codes = src.object_properties("/")
        self._root = (props, codes)
        scaled_any = False
        for g in src.model.groups:
            chans = [c for c in g.channels if sel is None or c.id in sel]
            if sel is not None and not chans:
                continue
            path = _group_path(g.name)
            gp, gc = src.object_properties(path)
            grp = _Group(g.name, path, gp, gc, [self._plan_channel(c) for c in chans])
            if any(o.scaled for o in grp.outs):
                scaled_any = True
                _drop_scaling(gp, gc)  # inherited scaling: no written channel needs it
            self._groups.append(grp)
            self._outs.extend(grp.outs)
        if scaled_any:
            _drop_scaling(*self._root)
            k = sum(o.scaled for o in self._outs)
            self.notes.append(f"{k} scaled channel{'s' if k > 1 else ''} (NI scaling or DAQmx): the scaled values "
                              "were written and the scaling properties removed, so no tool scales them twice.")
        ext = [o.info.label for o in self._outs if o.info.type_code in _EXT_CODES and o.mode != "empty"]
        if ext:
            self.notes.append(f"{len(ext)} EXT (80-bit) channels were written as float64, as the viewer reads "
                              f"them: {', '.join(ext[:5])}{' ...' if len(ext) > 5 else ''}")
        lost = [o.info.label for o in self._outs if o.mode == "empty" and o.info.kind == KIND_EMPTY
                and o.info.length]
        if lost:
            self.notes.append(f"{len(lost)} channels have values of an unknown type and were written without "
                              f"values: {', '.join(lost[:5])}")
        for o in self._outs:
            if o.mode == "string":
                yield from self._read_strings(o)
            elif o.mode != "empty":
                o.nbytes = o.n * o.dtype.itemsize
        self._data_bytes = sum(o.nbytes for o in self._outs)
        self._total = max(1, self._data_bytes)

    def _range(self, c) -> tuple[int, int]:
        a, b = self.ranges.get(c.id, (0, c.length))
        a = min(max(0, int(a)), c.length)
        return a, max(a, min(int(b), c.length))

    def _plan_channel(self, c) -> _Out:
        src = self.src
        i0, i1 = self._range(c)
        props, codes = src.object_properties(c.path)
        scaled = c.kind not in (KIND_STRING, KIND_EMPTY) and src.is_scaled(c.id)
        if scaled:
            _drop_scaling(props, codes)
        _shift_waveform(props, codes, i0)
        o = _Out(c, i0, i1, "empty", None, None, props, codes, scaled=scaled)
        num = c.dtype if c.dtype.kind in "biufc" else None
        if c.kind == KIND_EMPTY or i1 <= i0:
            o.dtype = num.newbyteorder("<") if num is not None else None
            o.code = T_STRING if c.kind == KIND_STRING else c.type_code
        elif c.kind == KIND_STRING:
            o.mode, o.code = "string", T_STRING
        elif c.kind == KIND_TIME:
            o.mode, o.code = "values", T_TIME
            o.dtype = RAW_TIME_DTYPE if self.fmt == "tdms" else np.dtype("<i8")
        elif src.is_fast(c.id):
            r = src.fast_reader(c.id)
            o.reader = r
            o.dtype = r.dtype.newbyteorder("<")
            o.mode = "copy" if r.plain and not r.fragmented and src.fileno() >= 0 else "family"
            o.code = c.type_code if c.type_code in _CODE_NP else _dtype_code(o.dtype)
        else:
            o.mode = "values"
            o.dtype = c.dtype.newbyteorder("<")
            o.code = _dtype_code(o.dtype)
        return o

    def _read_strings(self, o: _Out):
        vals: list[str] = []
        for a in range(o.i0, o.i1, STRING_BLOCK):
            b = min(o.i1, a + STRING_BLOCK)
            vals.extend(v if isinstance(v, str) else str(v) for v in self.src.read(o.info.id, a, b).tolist())
            yield self._progress(f"Reading strings of {o.info.label}")
        if len(vals) != o.n:
            raise ConvertError(f"{o.info.label}: {len(vals)} of {o.n} strings could be read.")
        if self.fmt == "hdf5" and any("\0" in s for s in vals):
            self._nul += sum("\0" in s for s in vals)
            vals = [s.replace("\0", "�") for s in vals]
        o.strings = vals
        if self.fmt == "tdms":
            # Raw data of one block: end offset of each string (u32), then the UTF-8 bytes.
            o.blobs = []
            for a in range(0, o.n, TDMS_BLOCK):
                enc = [s.encode("utf-8") for s in vals[a:a + TDMS_BLOCK]]
                ends = np.cumsum(np.fromiter(map(len, enc), dtype=np.int64, count=len(enc)))
                if int(ends[-1]) > 0xFFFFFFFF:
                    raise ConvertError(f"{o.info.label}: {TDMS_BLOCK} strings are larger than 4 GiB, more than "
                                       "one TDMS segment can hold. Convert to HDF5.")
                o.blobs.append(ends.astype("<u4").tobytes() + b"".join(enc))
            o.nbytes = sum(map(len, o.blobs))
        else:
            o.nbytes = sum(len(s.encode("utf-8")) for s in vals)

    def _check_space(self) -> None:
        need = self._data_bytes + (1 << 20)
        try:
            free = shutil.disk_usage(self._dir).free
        except OSError:
            return  # unknown: the write gives the error
        if free < need:
            raise ConvertError(f"Not enough free disk space: the output needs {_size(need)}, "
                               f"{_size(free)} are free in {self._dir}.")

    # -- formats ----------------------------------------------------------------

    def _create_tdms(self) -> None:
        """Segment k holds block k (TDMS_BLOCK values) of each channel that has one.

        Segment 0 holds all objects and properties. A segment with the same
        blocks as the one before has no metadata (raw data only).
        """
        def obj(meta: list, path: str, index: bytes, props: dict, codes: dict) -> None:
            meta.append(_tdms_str(path) + index + _I32.pack(len(props)))
            for k, v in props.items():
                code, payload = _prop_payload(v, codes.get(k))
                meta.append(_tdms_str(k) + _I32.pack(code) + payload)

        def index(o: _Out, k: int, cnt: int) -> bytes:
            if o.blobs is not None:
                return struct.pack("<IIIQQ", 28, T_STRING, 1, cnt, len(o.blobs[k]))
            return struct.pack("<IIIQ", 20, o.code, 1, cnt)

        def size(o: _Out, k: int, cnt: int) -> int:
            return len(o.blobs[k]) if o.blobs is not None else cnt * o.dtype.itemsize

        B = TDMS_BLOCK
        data = [o for o in self._outs if o.n]
        heads = []  # (file offset, lead-in + metadata)
        pos = 0
        prev = None
        for k in range(max([-(-o.n // B) for o in data], default=1)):
            row = [(o, min(B, o.n - k * B)) for o in data if o.n > k * B]
            key = [(id(o), cnt, size(o, k, cnt)) for o, cnt in row]
            meta: list = []
            if k == 0:
                first = dict(row)
                obj(meta, "/", _NO_DATA, *self._root)
                for g in self._groups:
                    obj(meta, g.path, _NO_DATA, g.props, g.codes)
                    for o in g.outs:
                        obj(meta, o.info.path, index(o, 0, first[o]) if o in first else _NO_DATA, o.props, o.codes)
                meta.insert(0, _I32.pack(1 + sum(1 + len(g.outs) for g in self._groups)))
                toc = _TOC_META | _TOC_NEWOBJ | (_TOC_RAW if row else 0)
            elif key == prev:
                toc = _TOC_RAW  # same blocks as the segment before: no metadata
            else:
                meta.append(_I32.pack(len(row)))
                for o, cnt in row:
                    obj(meta, o.info.path, index(o, k, cnt), {}, {})
                toc = _TOC_META | _TOC_NEWOBJ | _TOC_RAW
            body = b"".join(meta)
            raw = sum(size(o, k, cnt) for o, cnt in row)
            heads.append((pos, b"TDSm" + struct.pack("<iiQQ", toc, _TDMS_VERSION, len(body) + raw, len(body)) + body))
            pos += len(heads[-1][1])
            for o, cnt in row:
                o.dsts.append(pos)
                pos += size(o, k, cnt)
            prev = key
        for o in self._outs:
            o.bvals = B
        self._segments = len(heads)
        self._out = _Output(self._part, create=True)
        for off, head in heads:
            self._out.write(head, off)
        for o in data:
            if o.blobs is not None:
                for dst, blob in zip(o.dsts, o.blobs):
                    self._out.write(blob, dst)
                self._tick(o.nbytes)
                o.blobs = None

    def _create_bin(self) -> None:
        pos = 0
        for o in self._outs:
            if o.mode in ("copy", "family", "values"):
                pos = -(-pos // BIN_ALIGN) * BIN_ALIGN
                o.place(pos)
                pos += o.nbytes
            else:
                o.place(pos)
        self._out = _Output(self._part, create=True)
        for o in self._outs:
            if o.mode == "string":
                self._tick(o.nbytes)

    def _create_hdf5(self):
        h5py = _h5py()
        # HDF5 1.8 file format: MATLAB, HDFView and other tools read it; large attributes are allowed.
        f = h5py.File(self._part, "w", libver=("v108", "v108"), track_order=True)
        try:
            self._h5_attrs(f, *self._root, "/")
            used: set = set()
            for g in self._groups:
                g.h5name = _h5_name(g.name, used)
                hg = f.create_group(g.h5name, track_order=True)
                self._h5_attrs(hg, g.props, g.codes, g.name)
                if g.h5name != g.name:
                    hg.attrs["tdms_name"] = g.name
                cused: set = set()
                for o in g.outs:
                    o.name = _h5_name(o.info.name, cused)
                    if o.info.kind == KIND_STRING:
                        ds = hg.create_dataset(o.name, shape=(o.n,), dtype=h5py.string_dtype("utf-8"),
                                               track_order=True)
                        for a in range(0, o.n, STRING_BLOCK):
                            b = min(o.n, a + STRING_BLOCK)
                            ds[a:b] = o.strings[a:b]
                            self._tick(o.nbytes * (b - a) // o.n)
                            yield self._progress()
                    elif o.mode == "empty":
                        ds = hg.create_dataset(o.name, shape=(0,), dtype=o.dtype or np.float64, track_order=True)
                    else:
                        # Space now, no fill values: the copy writes the values at the dataset offset.
                        dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
                        dcpl.set_alloc_time(h5py.h5d.ALLOC_TIME_EARLY)
                        dcpl.set_fill_time(h5py.h5d.FILL_TIME_NEVER)
                        ds = hg.create_dataset(o.name, shape=(o.n,), dtype=o.dtype, dcpl=dcpl, track_order=True)
                        off = ds.id.get_offset()
                        if off is None:
                            raise ConvertError(f"{o.info.label}: HDF5 gave no file offset for the dataset.")
                        o.place(int(off))
                    self._h5_attrs(ds, o.props, o.codes, o.info.label)
                    if o.name != o.info.name:
                        ds.attrs["tdms_name"] = o.info.name
                    if o.info.kind == KIND_TIME and o.n and "units" not in o.props:
                        ds.attrs["units"] = TIME_UNITS
                yield self._progress("Making the output file")
        finally:
            f.close()
        self._out = _Output(self._part, create=False)

    def _h5_attrs(self, obj, props: dict, codes: dict, label: str) -> None:
        for k, v in props.items():
            try:
                val = _h5_attr(v, codes.get(k))
                if isinstance(val, str) and "\0" in val:
                    self._nul += 1
                    val = val.replace("\0", "�")
                obj.attrs[k] = val
            except Exception as exc:  # one property must not stop the conversion
                self.notes.append(f"{label}: property {k!r} cannot be stored in HDF5 ({exc}). It was not written.")

    def _write_json(self) -> None:
        def chan(o: _Out) -> dict:
            d = {"name": o.info.name}
            if o.info.kind == KIND_STRING:
                d.update(dtype="str", count=o.n, values=o.strings or [])
            else:
                dt = o.dtype if o.dtype is not None else np.dtype("<f8")
                d.update(dtype=dt.str, type=dt.name, offset=o.dsts[0] if o.dsts else 0, count=o.n, nbytes=o.nbytes)
                if o.info.kind == KIND_TIME:
                    d.update(time_unit=TIME_UNITS, no_value=NO_TIME)
            d["source_range"] = [o.i0, o.i1]
            d["properties"] = {k: _json_value(v) for k, v in o.props.items()}
            d["property_types"] = _json_types(o.props, o.codes)
            return d

        doc = {
            "format": "TDMS Viewer raw binary",
            "version": 1,
            "about": ("Each channel is stored contiguous in data_file: 'count' values of NumPy dtype 'dtype' "
                      "from byte 'offset'. Little endian, no header. Timestamps: int64 ns since "
                      "1970-01-01T00:00:00Z. String channels: 'values' in this file. 'property_types' gives "
                      "the TDMS type of each property (int8 ... uint64, float32, float64, string, bool, "
                      "timestamp); timestamp properties are UTC ISO 8601 texts."),
            "data_file": os.path.basename(self._files[0]),
            "source": {"file": os.path.basename(self.src.path), "converter": f"TDMS Viewer {__version__}",
                       "converted": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")},
            "properties": {k: _json_value(v) for k, v in self._root[0].items()},
            "property_types": _json_types(*self._root),
            "groups": [{"name": g.name, "properties": {k: _json_value(v) for k, v in g.props.items()},
                        "property_types": _json_types(g.props, g.codes),
                        "channels": [chan(o) for o in g.outs]} for g in self._groups],
        }
        text = json.dumps(doc, ensure_ascii=False, indent=1, allow_nan=False).encode("utf-8")
        out = _Output(self._parts[1], create=True)
        try:
            out.write(text, 0)
            if self.sync:
                out.sync()
        finally:
            out.close()

    # -- copy -------------------------------------------------------------------

    def _copy(self):
        runs = [o for o in self._outs if o.mode == "copy"]
        if runs:
            yield from self._copy_runs(*self._byte_runs(runs))
        fam = [o for o in self._outs if o.mode == "family"]
        if fam:
            yield from self._copy_families(fam)
        vals = [o for o in self._outs if o.mode == "values"]
        if vals:
            yield from self._copy_values(vals)

    def _put(self, o: _Out, a: int, vals: np.ndarray) -> None:
        """Write output values vals (first value: output index a) into the blocks of o."""
        isz = o.dtype.itemsize
        p, m = 0, vals.shape[0]
        while p < m:
            k, r = divmod(a + p, o.bvals)
            take = min(m - p, o.bvals - r)
            self._out.write(vals[p:p + take], o.dsts[k] + r * isz)
            p += take

    @staticmethod
    def _byte_runs(outs: list) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(source offset, output offset, bytes) of all plain runs: sorted, neighbors merged."""
        S, D, N = [], [], []
        for o in outs:
            isz = o.dtype.itemsize
            for v0, v1, dst in o.blocks():
                offs, firsts, counts = o.reader.byte_runs(o.i0 + v0, o.i0 + v1)
                S.append(offs)
                D.append(dst + (firsts - o.i0 - v0) * isz)
                N.append(counts * isz)
        S, D, N = np.concatenate(S), np.concatenate(D), np.concatenate(N)
        order = np.argsort(S if _SOURCE_ORDER else D, kind="stable")
        S, D, N = S[order], D[order], N[order]
        if S.size > 1:
            brk = np.flatnonzero((S[1:] != S[:-1] + N[:-1]) | (D[1:] != D[:-1] + N[:-1])) + 1
            first = np.concatenate(([0], brk))
            S, D, N = S[first], D[first], np.add.reduceat(N, first)
        return S, D, N

    def _copy_runs(self, S: np.ndarray, D: np.ndarray, N: np.ndarray):
        out, fd = self._out, self.src.fileno()
        i, m = 0, S.size
        while i < m:
            if out.kernel_copy:
                out.copy(fd, int(S[i]), int(D[i]), int(N[i]))
                nb, i = int(N[i]), i + 1
            else:
                i, nb = self._copy_cluster(fd, S, D, N, i)
            if self._tick(nb):
                yield self._progress()

    def _copy_cluster(self, fd: int, S, D, N, i: int) -> tuple[int, int]:
        """pread + pwrite: runs that are near in the source share one read. Returns (next run, bytes)."""
        out = self._out
        s0 = int(S[i])
        end = s0 + int(N[i])
        j = i + 1
        if end - s0 >= COPY_BUF:
            out.copy(fd, s0, int(D[i]), end - s0)
            return j, end - s0
        while j < S.size:
            a = int(S[j])
            b = a + int(N[j])
            if a < end or a - end >= GAP_MERGE or b - s0 > COPY_BUF:
                break
            end, j = b, j + 1
        buf = out.buffer()[:end - s0]
        fastread.read_exact(fd, buf, s0)
        nb = 0
        for k in range(i, j):
            a, n = int(S[k]) - s0, int(N[k])
            out.write(buf[a:a + n], int(D[k]))
            nb += n
        return j, nb

    def _copy_families(self, outs: list):
        """Channels in small or interleaved pieces: one pass per family and range."""
        groups: dict = {}
        for o in outs:
            groups.setdefault((o.reader.family, o.i0, o.i1), []).append(o)
        for (_family, i0, i1), grp in groups.items():
            readers = [o.reader for o in grp]
            row = sum(r.dtype.itemsize for r in readers)
            step = max(1, FAMILY_STEP_BYTES // row)
            sub = max(1, FAMILY_SUB_BYTES // row)
            bufs = [np.empty(min(step, i1 - i0), dtype=r.dtype) for r in readers]
            for a in range(i0, i1, step):
                k = min(step, i1 - a)
                # Small reads fill large buffers: the values of one read stay in the CPU cache
                # while each channel takes its part (interleaved file: 27 % faster in total).
                for j in range(0, k, sub):
                    m = min(sub, k - j)
                    fastread.read_many(readers, a + j, a + j + m, [b[j:j + m] for b in bufs])
                for o, buf in zip(grp, bufs):
                    self._put(o, a - i0, np.ascontiguousarray(buf[:k], dtype=o.dtype))
                if self._tick(k * row):
                    yield self._progress()

    def _convert(self, o: _Out, a: np.ndarray) -> np.ndarray:
        """Source values (timestamps raw) -> output values (C-contiguous, output dtype)."""
        if o.info.kind == KIND_TIME:
            a = _raw_times(a)
            if self.fmt == "tdms":
                return a
            return tdms_time_to_ns(a["seconds"], a["second_fractions"]).view(np.int64).astype("<i8", copy=False)
        return np.ascontiguousarray(a, dtype=o.dtype)

    def _copy_values(self, outs: list):
        """npTDMS channels: one data_chunks pass in interleaved/DAQmx files, else block reads."""
        if len(outs) > 1 and self.src.has_mixed_layout():
            yield from self._chunk_pass(outs)
            return
        for o in outs:
            step = max(1, STEP_BYTES // max(8, o.dtype.itemsize))
            for a in range(o.i0, o.i1, step):
                b = min(o.i1, a + step)
                vals = self._convert(o, self.src.read(o.info.id, a, b, raw_time=True))
                if vals.shape[0] != b - a:
                    raise ConvertError(f"{o.info.label}: {vals.shape[0]} of {b - a} values could be read.")
                self._put(o, a - o.i0, vals)
                if self._tick(vals.nbytes):
                    yield self._progress()

    def _chunk_pass(self, outs: list):
        by_id = {o.info.id: o for o in outs}
        got = dict.fromkeys(by_id, 0)
        left = sum(o.n for o in outs)
        chunks = self.src.data_chunks(raw_time=True)
        try:
            for cid, off, a in chunks:
                o = by_id.get(cid)
                if o is None:
                    continue
                lo, hi = max(off, o.i0), min(off + a.shape[0], o.i1)
                if hi <= lo:
                    continue
                vals = self._convert(o, a[lo - off:hi - off])
                self._put(o, lo - o.i0, vals)
                got[cid] += hi - lo
                left -= hi - lo
                if self._tick(vals.nbytes):
                    yield self._progress()
                if left <= 0:
                    break  # all ranges are complete: the rest of the file is not needed
        finally:
            chunks.close()
        for cid, o in by_id.items():
            if got[cid] != o.n:
                raise ConvertError(f"{o.info.label}: {got[cid]} of {o.n} values could be read.")

    # -- check ------------------------------------------------------------------

    @staticmethod
    def _windows(n: int) -> list[tuple[int, int]]:
        w = min(n, VERIFY_VALUES)
        return [(a, a + w) for a in sorted({0, (n - w) // 3, 2 * (n - w) // 3, n - w})] if n else []

    def _expected(self, o: _Out, a: int, b: int):
        if o.mode == "string":
            return o.strings[a:b]
        return self._convert(o, self.src.read(o.info.id, o.i0 + a, o.i0 + b, raw_time=True))

    def _same(self, o: _Out, a: int, got, exp) -> None:
        if o.mode == "string":
            ok = [g.decode("utf-8") if isinstance(g, bytes) else g for g in got] == list(exp)
        else:
            g = np.ascontiguousarray(got)
            ok = g.shape == exp.shape and g.astype(exp.dtype, copy=False).tobytes() == exp.tobytes()
        if not ok:
            raise ConvertError(f"Check failed: values {o.i0 + a} to {o.i0 + a + len(exp) - 1} of {o.info.label} "
                               "differ in the written file. No file was written.")

    def _verify(self) -> None:
        """Read sample windows of every channel back with an independent reader."""
        if self.fmt == "hdf5":
            h5py = _h5py()
            with h5py.File(self._part, "r") as f:
                for g in self._groups:
                    hg = f[g.h5name]
                    for o in g.outs:
                        ds = hg[o.name]
                        if ds.shape != (o.n,):
                            raise ConvertError(f"Check failed: {o.info.label} has {ds.shape} values in the "
                                               f"HDF5 file, not {o.n}.")
                        view = ds.asstr() if o.mode == "string" else ds
                        for a, b in self._windows(o.n):
                            self._same(o, a, view[a:b], self._expected(o, a, b))
        elif self.fmt == "bin":
            with open(self._parts[1], encoding="utf-8") as fh:
                doc = json.load(fh)
            chans = [c for g in doc["groups"] for c in g["channels"]]
            if len(chans) != len(self._outs):
                raise ConvertError("Check failed: the JSON file does not list all channels.")
            with open(self._part, "rb") as fh:
                for o, c in zip(self._outs, chans):
                    for a, b in self._windows(o.n):
                        if o.mode == "string":
                            got = c["values"][a:b]
                        else:
                            dt = np.dtype(c["dtype"])
                            fh.seek(c["offset"] + a * dt.itemsize)
                            got = np.frombuffer(fh.read((b - a) * dt.itemsize), dtype=dt)
                        self._same(o, a, got, self._expected(o, a, b))
        else:
            self._verify_tdms()

    def _verify_tdms(self) -> None:
        """npTDMS parses the written metadata; the fast reader (checked against npTDMS at open)
        reads the windows with direct reads (npTDMS would read whole blocks)."""
        self.notes.extend(self.src.drain_warnings())  # a second TdmsSource in this thread resets them
        chk = TdmsSource(self._part)
        try:
            m = chk.model
            if m.n_segments != self._segments:
                raise ConvertError(f"Check failed: the written file has {m.n_segments} segments, "
                                   f"not {self._segments}.")
            _check_props("the file", chk.object_properties("/"), self._root)
            by_path = {c.path: c for c in m.channels}
            for g in self._groups:
                _check_props(g.name, chk.object_properties(g.path), (g.props, g.codes))
                for o in g.outs:
                    c = by_path.get(o.info.path)
                    if c is None or c.length != o.n:
                        raise ConvertError(f"Check failed: {o.info.label} has "
                                           f"{'no channel' if c is None else c.length} values in the written "
                                           f"file, not {o.n}.")
                    _check_props(o.info.label, chk.object_properties(o.info.path), (o.props, o.codes))
                    for a, b in self._windows(o.n):
                        self._same(o, a, chk.read(c.id, a, b, raw_time=True), self._expected(o, a, b))
        finally:
            chk.close()

    # -- finish -----------------------------------------------------------------

    def _commit_steps(self):
        """fsync and rename; on the executor (the GUI worker stays free) or here."""
        if self.executor is None:
            self._commit()
            return
        with self._lock:
            self._job = self.executor.submit(self._commit)
        while not futures.wait([self._job], timeout=STEP_SECONDS)[0]:
            yield self._progress("Saving to the disk")
        self._job.result()

    def _commit(self) -> None:
        """Make the output final: fsync, close, rename. Removes the parts if run() was given up."""
        err = None
        try:
            if self.sync and self._out is not None:
                self._out.sync()
        except BaseException as exc:  # the parts are removed below
            err = exc
        finally:
            if self._out is not None:
                self._out.close()
        with self._lock:
            if err is not None or self._abort:
                for p in self._parts:
                    _remove(p)
                if err is not None:
                    raise err
                return
            self._install()
            self._done = True
        if self.fmt == "tdms" and os.path.exists(self.path + "_index"):
            # An old index next to the new file gives wrong data in other TDMS readers.
            try:
                os.remove(self.path + "_index")
                self.notes.append(f"The old index file {os.path.basename(self.path)}_index was removed: "
                                  "it described the replaced file.")
            except OSError as exc:
                self.notes.append(f"The old index file {self.path}_index cannot be removed ({exc}). "
                                  "Remove it: other TDMS readers would use it.")
        if self.sync:
            _fsync_dir(self._dir)

    def _install(self) -> None:
        """Rename the parts to their final names: all files or none.

        One file (HDF5, TDMS): os.replace is atomic. Raw binary (.bin + .json):
        the old files move aside first; on any error the new files go back to
        .part and the old files come back, so the old pair stays complete.
        """
        if len(self._files) == 1:
            os.replace(self._parts[0], self._files[0])
            return
        moved, placed = [], []
        try:
            for final, backup in zip(self._files, self._backups):
                if os.path.lexists(final):
                    os.replace(final, backup)
                    moved.append((final, backup))
            for part, final in zip(self._parts, self._files):
                os.replace(part, final)
                placed.append((part, final))
        except BaseException as exc:
            for part, final in reversed(placed):
                try:
                    os.replace(final, part)  # the cleanup removes it
                except OSError:
                    _remove(final)
            kept = []
            for final, backup in reversed(moved):
                try:
                    os.replace(backup, final)
                except OSError:
                    kept.append(backup)
            if kept:
                raise ConvertError(f"The output files cannot be renamed ({exc}), and the old files cannot be put "
                                   f"back. They are kept as: {', '.join(kept)}") from exc
            raise
        for _final, backup in moved:
            try:
                os.remove(backup)
            except OSError as exc:
                self.notes.append(f"The old file {backup} cannot be removed ({exc}). Remove it.")

    def _cleanup(self) -> None:
        """End of run(): remove partial output (unless the commit job owns it)."""
        with self._lock:
            if self._done:
                return
            self._abort = True
            job = self._job
            if job is not None and not job.cancel() and not job.done():
                return  # the commit job is running: it removes the parts
        if self._out is not None:
            self._out.close()
        for p in self._parts:
            _remove(p)


# -- headless use --------------------------------------------------------------------

def select_channels(model, patterns) -> list[int] | None:
    """Ids of the channels whose 'group/channel' matches one of the glob patterns (None: all)."""
    if not patterns:
        return None
    return [c.id for c in model.channels if any(fnmatch.fnmatchcase(c.label, p) for p in patterns)]


def convert_file(path: str, out: str, fmt: str, channels=None, sync: bool = True, verify: bool = True,
                 progress=None) -> ConvertResult:
    """Open a TDMS file, convert it, close it. Raises ConvertError (or OSError) on failure.

    channels: glob patterns on 'group/channel' (None: all). progress(done, total, text).
    """
    src = TdmsSource(path)
    try:
        cids = select_channels(src.model, channels)
        if cids is not None and not cids:
            raise ConvertError(f"No channel matches {', '.join(channels)}.")
        conv = Converter(src, out, fmt, cids, sync=sync, verify=verify)
        for step in conv.run():
            if progress is not None:
                progress(*step)
        res = conv.result
        res.notes[:0] = list(src.model.warnings)
        return res
    finally:
        src.close()


def cli(args) -> int:
    """`tdmsviewer --to FORMAT file.tdms ...`: convert without a window. Exit code 0 = all done."""
    files = list(args.files or [])
    if not files:
        print("tdmsviewer: --to needs at least one TDMS file", file=sys.stderr)
        return 2
    out_dir = None
    if args.output and (len(files) > 1 or os.path.isdir(args.output)):
        out_dir = args.output
        if not os.path.isdir(out_dir):
            print(f"tdmsviewer: -o must be an existing folder for {len(files)} files: {out_dir}", file=sys.stderr)
            return 2
    plan = []
    for path in files:
        if out_dir is not None:
            out = os.path.join(out_dir, os.path.basename(default_output(path, args.to)))
        else:
            out = args.output or default_output(path, args.to)
        plan.append((path, os.path.abspath(out)))
    # Each input needs its own output: refuse a collision before anything is written
    # (dir1/run.tdms and dir2/run.tdms into one folder, or an output that is an input).
    key = lambda p: os.path.normcase(os.path.abspath(p))  # noqa: E731
    inputs = {key(p): p for p, _out in plan}
    taken: dict = {}
    for path, out in plan:
        for p in output_files(out, args.to):
            if key(p) in taken:
                print(f"tdmsviewer: {taken[key(p)]} and {path} give the same output file {p}. Convert them in "
                      "separate runs or into different folders.", file=sys.stderr)
                return 2
            if key(p) in inputs:
                print(f"tdmsviewer: the output {p} of {path} is an input file. Use another output.", file=sys.stderr)
                return 2
            taken[key(p)] = path
    tty = sys.stderr is not None and sys.stderr.isatty()  # None: started without a console (Windows)
    rc = 0
    for path, out in plan:
        exists = [p for p in output_files(out, args.to) if os.path.exists(p)]
        if exists and not args.force:
            print(f"{path}: {exists[0]} exists. Use --force to replace it.", file=sys.stderr)
            rc = 1
            continue

        def show(done, total, text):
            if tty:
                print(f"\r{text} ({100 * done / max(1, total):.0f} %)\033[K", end="", file=sys.stderr, flush=True)

        try:
            res = convert_file(path, out, args.to, channels=args.channels, sync=not args.no_sync, progress=show)
        except (ConvertError, OSError, ValueError, RuntimeError) as exc:
            if tty:
                print("\r\033[K", end="", file=sys.stderr)
            print(f"{path}: conversion failed: {exc}", file=sys.stderr)
            rc = 1
            continue
        if tty:
            print("\r\033[K", end="", file=sys.stderr)
        print(f"{path}: {res.summary()}")
        for note in res.notes:
            print(f"  note: {note}")
    return rc
