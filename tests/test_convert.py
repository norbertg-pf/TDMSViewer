"""Converter tests: TDMS -> HDF5, raw binary + JSON, TDMS.

Each output is read back with an independent reader (h5py, numpy + json,
npTDMS) and compared with the source values: bytes, types, order and
properties. Then: block layout, sample ranges, scaling, cancel and
errors (the old file stays, no .part file), copy paths, CLI, engine, GUI.
"""

from __future__ import annotations

import errno
import json
import os
import struct
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction

import numpy as np
import pytest
from nptdms import TdmsFile
from nptdms.timestamp import TdmsTimestamp

import tdms_builders as tb
from tdms_builders import Obj, Prop, RawTime, TdmsBuilder, obj_path
from tdmsviewer import convert as cv
from tdmsviewer import fastread
from tdmsviewer.tdmsfile import KIND_STRING, KIND_TIME, _raw_times, tdms_time_to_ns

h5py = pytest.importorskip("h5py")

FORMATS = ("hdf5", "bin", "tdms")
G = "Group"


# -- helpers ----------------------------------------------------------------------

def run(src, out, fmt, **kw):
    conv = cv.Converter(src, str(out), fmt, **kw)
    steps = list(conv.run())
    assert steps, "run() yields progress"
    assert conv.committed
    return conv.result


def expected(src, c, fmt, i0=0, i1=None):
    """Values of channel c [i0, i1) as the output must hold them."""
    i1 = c.length if i1 is None else i1
    raw = src.read(c.id, i0, i1, raw_time=True)
    if c.kind == KIND_STRING:
        return list(raw)
    if c.kind == KIND_TIME:
        if fmt == "tdms":
            return _raw_times(raw)
        return tdms_time_to_ns(raw["seconds"], raw["second_fractions"]).view(np.int64)
    if raw.dtype.kind in "biufc":
        return raw.astype(raw.dtype.newbyteorder("<"))
    return raw


def same(got, want, msg=""):
    if isinstance(want, list):
        got = [g.decode() if isinstance(g, bytes) else g for g in list(got)]
        assert got == want, msg
        return
    got = np.ascontiguousarray(got)
    assert got.shape == want.shape, f"{msg}: shape {got.shape} != {want.shape}"
    assert got.astype(want.dtype).tobytes() == want.tobytes(), f"{msg}: values differ"


def written_props(src, c):
    """Properties the output must hold for channel c (scaling removed from scaled channels)."""
    props, codes = src.object_properties(c.path)
    if c.kind not in (KIND_STRING, "empty") and src.is_scaled(c.id):
        cv._drop_scaling(props, codes)
    return props


def read_hdf5(path):
    """{label: (values, attrs)} and the group/dataset order."""
    out, order = {}, []
    with h5py.File(path, "r") as f:
        root = dict(f.attrs)
        for gname, g in f.items():
            gl = g.attrs.get("tdms_name", gname)
            order.append((gl, []))
            for dname, ds in g.items():
                cl = ds.attrs.get("tdms_name", dname)
                order[-1][1].append(cl)
                vals = ds.asstr()[()] if h5py.check_string_dtype(ds.dtype) else ds[()]
                out[f"{gl}/{cl}"] = (vals, dict(ds.attrs), ds.dtype)
    return out, order, root


def read_bin(path):
    with open(cv.sidecar_path(str(path)), encoding="utf-8") as fh:
        doc = json.load(fh)
    out = {}
    with open(path, "rb") as fh:
        data = fh.read()
    for g in doc["groups"]:
        for c in g["channels"]:
            if c["dtype"] == "str":
                vals = c["values"]
            else:
                dt = np.dtype(c["dtype"])
                vals = np.frombuffer(data, dtype=dt, count=c["count"], offset=c["offset"])
            out[f"{g['name']}/{c['name']}"] = (vals, c)
    return out, doc


def read_tdms(path):
    out = {}
    f = TdmsFile.read(str(path), raw_timestamps=True)
    for g in f.groups():
        for c in g.channels():
            vals = c.read_data() if len(c) else np.empty(0)
            if c.data_type is not None and c.data_type.__name__ == "TimeStamp":
                vals = _raw_times(vals)
            out[f"{g.name}/{c.name}"] = (vals, dict(c.properties))
    return out, f


def check_output(src, out, fmt):
    """Every channel and property of src is in the output, exact (independent readers)."""
    m = src.model
    if fmt == "hdf5":
        got, order, root = read_hdf5(out)
        assert order == [(g.name, [c.name for c in g.channels]) for g in m.groups]
        assert set(root) == set(written_root(src))
        for c in m.channels:
            vals, attrs, dtype = got[c.label]
            same(vals, expected(src, c, fmt), c.label)
            want = written_props(src, c)
            assert set(want) <= set(attrs), c.label
            if c.kind == KIND_TIME and c.length:
                assert attrs["units"] == cv.TIME_UNITS
    elif fmt == "bin":
        got, doc = read_bin(out)
        assert [g["name"] for g in doc["groups"]] == [g.name for g in m.groups]
        for c in m.channels:
            vals, meta = got[c.label]
            same(vals, expected(src, c, fmt), c.label)
            assert set(meta["properties"]) == set(written_props(src, c))
            if meta["dtype"] != "str":
                assert meta["offset"] % cv.BIN_ALIGN == 0
    else:
        got, f = read_tdms(out)
        assert [g.name for g in f.groups()] == [g.name for g in m.groups]
        assert dict(f.properties).keys() == written_root(src).keys()
        for c in m.channels:
            vals, props = got[c.label]
            want = written_props(src, c)
            assert list(props) == list(want), c.label
            for k, v in want.items():
                assert cv._same_value(props[k], v), (c.label, k, props[k], v)
            if c.length == 0:
                assert len(vals) == 0
                continue
            same(vals, expected(src, c, fmt), c.label)


def written_root(src):
    props, codes = src.object_properties("/")
    if any(src.is_scaled(c.id) for c in src.model.channels if c.kind not in (KIND_STRING, "empty")):
        cv._drop_scaling(props, codes)
    return props


# -- round trip ---------------------------------------------------------------------

@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("name", tb.ALL_SCENARIOS)
def test_round_trip_all_scenarios(name, fmt, scenario, open_source, tmp_path):
    path, builder, notes = scenario(name)
    src = open_source(path)
    out = tmp_path / f"out{cv.FORMATS[fmt]}"
    res = run(src, out, fmt)
    assert res.verified and res.synced
    assert res.channels == len(src.model.channels)
    files = sorted(f for f in os.listdir(tmp_path) if os.path.isfile(tmp_path / f))
    assert files == sorted(os.path.basename(p) for p in res.files)  # no .part file left
    check_output(src, out, fmt)


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("name", ["contiguous", "interleaved", "big_endian", "all_dtypes", "strings_mixed"])
def test_values_match_written_ground_truth(name, fmt, scenario, open_source, tmp_path):
    """Numbers and strings equal the values the builder wrote (not only what the reader gives)."""
    path, builder, notes = scenario(name)
    src = open_source(path)
    out = tmp_path / f"out{cv.FORMATS[fmt]}"
    run(src, out, fmt)
    got = {"hdf5": lambda: read_hdf5(out)[0], "bin": lambda: read_bin(out)[0], "tdms": lambda: read_tdms(out)[0]}[fmt]()
    for c in src.model.channels:
        exp = builder.expected(c.path)
        if c.kind == KIND_TIME or len(exp) == 0:
            continue
        if isinstance(exp, list):
            same(got[c.label][0], [str(s) for s in exp], c.label)
        else:
            same(got[c.label][0], np.asarray(exp).astype(np.asarray(exp).dtype.newbyteorder("<")), c.label)


def test_timestamps_lossless_in_tdms_and_ns_elsewhere(tmp_path, open_source):
    """TDMS keeps all 64 fraction bits; HDF5 and bin hold int64 ns (rounded, NaT for no value)."""
    raw = [RawTime(3_868_085_137, 0x123456789ABCDEF1), RawTime(3_868_085_138, (1 << 64) - 1),
           RawTime(3_868_085_139, 0)]
    b = TdmsBuilder()
    b.segment(tb.header_objects([G]) + [Obj(obj_path(G, "t"), raw, type_code=tb.T_TIME)])
    path = b.write(tmp_path / "t.tdms")
    src = open_source(path)
    run(src, tmp_path / "t_out.tdms", "tdms")
    got = _raw_times(TdmsFile.read(str(tmp_path / "t_out.tdms"), raw_timestamps=True)[G]["t"].read_data())
    assert [(int(s), int(f)) for f, s in got.tolist()] == [(r.seconds, r.fractions) for r in raw]
    run(src, tmp_path / "t.h5", "hdf5")
    with h5py.File(tmp_path / "t.h5") as f:
        ns = f[G]["t"][()]
        assert f[G]["t"].dtype == np.int64 and f[G]["t"].attrs["units"] == cv.TIME_UNITS
    want = [((r.seconds - 2_082_844_800) * 10**9 + round(Fraction(r.fractions * 10**9, 2**64))) for r in raw]
    assert ns.tolist() == want


# -- TDMS layout ----------------------------------------------------------------------

@pytest.mark.parametrize("name", ["contiguous", "growing", "all_dtypes", "strings_mixed", "interleaved", "daqmx",
                                  "truncated_mid_chunk"])
def test_tdms_blocks_many_segments(name, scenario, open_source, tmp_path, monkeypatch):
    """Small blocks: many segments, raw-only segments, strings split over blocks; npTDMS reads all."""
    monkeypatch.setattr(cv, "TDMS_BLOCK", 7)
    path, builder, notes = scenario(name)
    src = open_source(path)
    out = tmp_path / "out.tdms"
    run(src, out, "tdms")
    check_output(src, out, "tdms")
    longest = max(c.length for c in src.model.channels)
    out_src = open_source(out)
    assert out_src.model.n_segments == max(1, -(-longest // 7))
    assert not [w for w in out_src.model.warnings if "segment" in w or "bytes" in w]
    for c in out_src.model.channels:
        if src.model.channels[c.id].fast:
            assert c.fast, c.label  # the converted file reads with the fast reader too


def test_tdms_equal_segments_have_no_metadata(scenario, open_source, tmp_path, monkeypatch):
    monkeypatch.setattr(cv, "TDMS_BLOCK", 100)
    path, builder, notes = scenario("contiguous")  # 3 channels, equal lengths
    src = open_source(path)
    run(src, tmp_path / "out.tdms", "tdms")
    data = (tmp_path / "out.tdms").read_bytes()
    pos, tocs = 0, []
    while pos < len(data):
        assert data[pos:pos + 4] == b"TDSm"
        toc, _ver, nxt, _raw = struct.unpack("<iiQQ", data[pos + 4:pos + 28])
        tocs.append(toc)
        pos += 28 + nxt
    assert pos == len(data)
    n = src.model.channels[0].length
    assert len(tocs) == -(-n // 100)
    raw_only = [t for t in tocs[1:] if t == cv._TOC_RAW]
    assert len(raw_only) >= len(tocs) - 3  # only the first and the last (partial) segments have metadata
    # One part per channel for the equal segments: the fast reader merges them.
    out_src = open_source(tmp_path / "out.tdms")
    for c in out_src.model.channels:
        assert out_src.fast_reader(c.id).n_parts <= 2


def test_converted_tdms_opens_fast(tmp_path, open_source):
    """A file of 2000 small segments becomes a few large blocks: every channel fast, few segments."""
    from engine_helpers import split_channels, write_segments

    n = 40_000
    chans = [(G, f"c{i}", np.arange(n, dtype=np.float64) + i, {"wf_increment": 0.001}) for i in range(4)]
    path = tmp_path / "small_segments.tdms"
    write_segments(path, split_channels(chans, list(range(20, n, 20))))
    src = open_source(path)
    assert src.model.n_segments == n // 20
    run(src, tmp_path / "out.tdms", "tdms")
    out = open_source(tmp_path / "out.tdms")
    assert out.model.n_segments == 1 and all(c.fast for c in out.model.channels)
    for c in out.model.channels:
        assert out.fast_reader(c.id).n_parts == 1
        assert np.array_equal(out.read(c.id, 0, n), np.arange(n, dtype=np.float64) + c.id)


# -- properties -------------------------------------------------------------------------

def _typed_props():
    return {
        "i8": Prop(tb.T_I8, -5), "i16": Prop(tb.T_I16, -300), "i32": Prop(tb.T_I32, 70_000),
        "i64": Prop(tb.T_I64, -2**40), "u8": Prop(tb.T_U8, 200), "u16": Prop(tb.T_U16, 60_000),
        "u32": Prop(tb.T_U32, 4_000_000_000), "u64": Prop(tb.T_U64, 2**63 + 5), "f32": Prop(tb.T_F32, 0.25),
        "f64": 1e-300, "nan": float("nan"), "text": "Grüße µV", "yes": True,
        "stamp": RawTime(3_868_085_137, 0x8000000000000001),
    }


def test_property_types_preserved(tmp_path, open_source):
    props = _typed_props()
    b = TdmsBuilder()
    b.segment(tb.header_objects([G], file_props=props, group_props={G: props}) +
              [Obj(obj_path(G, "x"), np.arange(10.0), props=props)])
    path = b.write(tmp_path / "p.tdms")
    src = open_source(path)
    run(src, tmp_path / "out.tdms", "tdms")
    out = open_source(tmp_path / "out.tdms")
    for p in ("/", obj_path(G), obj_path(G, "x")):
        got, gcodes = out.object_properties(p)
        want, wcodes = src.object_properties(p)
        assert list(got) == list(want)
        assert gcodes == wcodes, p  # I8 stays I8, U64 stays U64, ...
        assert all(cv._same_value(got[k], want[k]) for k in want), p
    run(src, tmp_path / "out.h5", "hdf5")
    with h5py.File(tmp_path / "out.h5") as f:
        a = f[G]["x"].attrs
        assert a["i8"].dtype == np.int8 and a["i8"] == -5
        assert a["u64"].dtype == np.uint64 and int(a["u64"]) == 2**63 + 5
        assert a["f32"].dtype == np.float32 and a["u32"].dtype == np.uint32
        assert a["text"] == "Grüße µV" and bool(a["yes"]) is True and np.isnan(a["nan"])
        assert a["stamp"] == cv._iso(TdmsTimestamp(3_868_085_137, 0x8000000000000001))
        assert list(f.attrs) == list(props)
    run(src, tmp_path / "out.bin", "bin")
    doc = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
    jp = doc["groups"][0]["channels"][0]["properties"]
    assert jp["u64"] == 2**63 + 5 and jp["nan"] == "NaN" and jp["yes"] is True
    assert jp["stamp"].endswith("Z") and jp["text"] == "Grüße µV"
    want = {"i8": "int8", "i16": "int16", "i32": "int32", "i64": "int64", "u8": "uint8", "u16": "uint16",
            "u32": "uint32", "u64": "uint64", "f32": "float32", "f64": "float64", "nan": "float64",
            "text": "string", "yes": "bool", "stamp": "timestamp"}
    for types in (doc["property_types"], doc["groups"][0]["property_types"],
                  doc["groups"][0]["channels"][0]["property_types"]):
        assert types == want  # JSON numbers lose the TDMS type: property_types keeps it


def test_hdf5_names_nul_and_large_attributes(tmp_path, open_source):
    big = "x" * 100_000
    b = TdmsBuilder()
    b.segment(tb.header_objects(["a/b", "."]) + [
        Obj(obj_path("a/b", "I/O 1"), np.arange(5.0), props={"note": big}),
        Obj(obj_path("a/b", "I_O 1"), np.arange(3.0)),
        Obj(obj_path(".", ".."), ["ok", "nul\0inside"]),
    ])
    path = b.write(tmp_path / "n.tdms")
    src = open_source(path)
    res = run(src, tmp_path / "n.h5", "hdf5")
    with h5py.File(tmp_path / "n.h5") as f:
        assert list(f) == ["a_b", "_."]
        g = f["a_b"]
        assert g.attrs["tdms_name"] == "a/b"
        assert list(g) == ["I_O 1", "I_O 1_2"]  # unique link names, original names kept
        assert g["I_O 1"].attrs["tdms_name"] == "I/O 1" and g["I_O 1"].attrs["note"] == big
        assert "tdms_name" not in g["I_O 1_2"].attrs or g["I_O 1_2"].attrs["tdms_name"] == "I_O 1"
        assert list(f["_."]["_.."].asstr()[()]) == ["ok", "nul�inside"]
    assert any("NUL" in n for n in res.notes)


# -- ranges -----------------------------------------------------------------------------

def test_range_moves_waveform_start_exactly(scenario, open_source, tmp_path):
    path, builder, notes = scenario("waveform")
    src = open_source(path)
    ranges = {c.id: (37, 37 + 200) for c in src.model.channels}
    run(src, tmp_path / "cut.tdms", "tdms", ranges=ranges)
    out = open_source(tmp_path / "cut.tdms")
    for c, oc in zip(src.model.channels, out.model.channels):
        assert oc.length == 200
        same(out.read(oc.id, 0, 200), src.read(c.id, 37, 237), c.label)
        # Absolute time of the first written sample = time of source sample 37 (1 ns).
        before = src.model.t_ref_unix
        after = out.model.t_ref_unix
        if before is not None and c.wf_start_time is not None and c.wf_start_time >= np.datetime64("1905-01-01"):
            t_src = Fraction(before.sec) + Fraction(before.frac) + Fraction(src.model.start_seconds(c)) + \
                37 * Fraction(c.wf_increment)
            t_out = Fraction(after.sec) + Fraction(after.frac) + Fraction(out.model.start_seconds(oc))
            assert abs(float(t_out - t_src)) < 2e-9, c.label
            # wf_start_time moved by 37 * dt exactly (2**-64 s units)
            old = src.object_properties(c.path)[0]["wf_start_time"]
            new = out.object_properties(c.path)[0]["wf_start_time"]
            shift = Fraction(new.seconds - old.seconds) + Fraction(new.second_fractions - old.second_fractions,
                                                                  2**64)
            assert abs(shift - 37 * Fraction(c.wf_increment)) <= Fraction(1, 2**64)
        else:
            assert out.model.start_seconds(oc) == pytest.approx(src.model.start_seconds(c) + 37 * c.wf_increment,
                                                                abs=1e-12)


@pytest.mark.parametrize("fmt", FORMATS)
def test_empty_ranges_and_empty_channels(fmt, scenario, open_source, tmp_path):
    path, builder, notes = scenario("all_dtypes")
    src = open_source(path)
    ranges = {c.id: (5, 5) for c in src.model.channels if c.kind != KIND_STRING}
    out = tmp_path / f"e{cv.FORMATS[fmt]}"
    run(src, out, fmt, ranges=ranges)
    if fmt == "tdms":
        got, _f = read_tdms(out)
    elif fmt == "hdf5":
        got = read_hdf5(out)[0]
    else:
        got = read_bin(out)[0]
    for c in src.model.channels:
        n = c.length if c.kind == KIND_STRING else 0
        assert len(got[c.label][0]) == n, c.label


# -- scaling and subsets -----------------------------------------------------------------

def test_scaled_values_written_and_scaling_removed(scenario, open_source, tmp_path):
    path, builder, notes = scenario("scaled")
    src = open_source(path)
    res = run(src, tmp_path / "s.tdms", "tdms")
    assert any("scaled channels" in n for n in res.notes)
    got, f = read_tdms(tmp_path / "s.tdms")  # npTDMS must not scale a second time
    for c in src.model.channels:
        same(got[c.label][0], expected(src, c, "tdms"), c.label)
        keys = list(got[c.label][1])
        if src.is_scaled(c.id):
            assert not [k for k in keys if cv._is_scale_key(k)], c.label
    assert "NI_Scaling_Status" in got[f"{G}/already_scaled"][1]  # kept: already scaled, not changed
    assert not [k for k in f["GroupScaled"].properties if cv._is_scale_key(k)]


def test_channel_subset_keeps_only_their_groups(scenario, open_source, tmp_path):
    path, builder, notes = scenario("mixed")
    src = open_source(path)
    pick = [c.id for c in src.model.channels][-1:]
    run(src, tmp_path / "one.h5", "hdf5", cids=pick)
    with h5py.File(tmp_path / "one.h5") as f:
        c = src.model.channels[pick[0]]
        assert list(f) == [c.group] and list(f[c.group]) == [c.name]


def test_empty_groups_kept_for_all_channels(tmp_path, open_source):
    b = TdmsBuilder()
    b.segment(tb.header_objects(["Empty", G]) + [Obj(obj_path(G, "x"), np.arange(4.0))])
    src = open_source(b.write(tmp_path / "g.tdms"))
    run(src, tmp_path / "g_out.tdms", "tdms")
    assert [g.name for g in TdmsFile.read(str(tmp_path / "g_out.tdms")).groups()] == ["Empty", G]


# -- cancel, errors, atomic replace --------------------------------------------------------

@pytest.fixture
def big_source(tmp_path, open_source):
    from engine_helpers import split_channels, write_segments

    n = 200_000
    chans = [(G, f"c{i}", np.random.default_rng(i).standard_normal(n), {"wf_increment": 1e-3}) for i in range(4)]
    chans.append((G, "t", np.datetime64("2026-01-01T00:00:00", "us") + np.arange(n).astype("timedelta64[us]"), {}))
    path = tmp_path / "big.tdms"
    write_segments(path, split_channels(chans, [50_000, 100_000, 150_000]))
    return open_source(path)


@pytest.mark.parametrize("fmt", FORMATS)
def test_cancel_keeps_old_file_and_leaves_nothing(fmt, big_source, tmp_path, monkeypatch):
    monkeypatch.setattr(cv, "STEP_BYTES", 64 << 10)
    out = tmp_path / f"o{cv.FORMATS[fmt]}"
    files = cv.output_files(str(out), fmt)
    for p in files:
        with open(p, "wb") as fh:
            fh.write(b"old content")
    before = set(os.listdir(tmp_path))
    conv = cv.Converter(big_source, str(out), fmt)
    steps = conv.run()
    for _ in range(6):
        next(steps)
    steps.close()
    assert not conv.committed and conv.result is None
    assert set(os.listdir(tmp_path)) == before  # no .part file
    for p in files:
        assert open(p, "rb").read() == b"old content"


@pytest.mark.parametrize("fmt", FORMATS)
def test_write_error_keeps_old_file(fmt, big_source, tmp_path, monkeypatch):
    out = tmp_path / f"o{cv.FORMATS[fmt]}"
    out.write_bytes(b"old")
    calls = []
    orig = cv._Output.write

    def write(self, data, offset):
        calls.append(offset)
        if len(calls) == 3:
            raise OSError(errno.ENOSPC, "No space left on device")
        return orig(self, data, offset)

    monkeypatch.setattr(cv._Output, "write", write)
    monkeypatch.setattr(cv._Output, "copy", lambda self, fd, s, d, n: self.write(b"\0" * n, d))
    with pytest.raises(OSError, match="No space"):
        run(big_source, out, fmt)
    assert out.read_bytes() == b"old"
    assert not [f for f in os.listdir(tmp_path) if f.endswith(".part")]


def test_refuses_source_and_bad_requests(big_source, tmp_path):
    src_path = big_source.path
    size, mtime = os.path.getsize(src_path), os.path.getmtime(src_path)
    for path, fmt, kw in ((src_path, "tdms", {}), (src_path + "_index", "tdms", {}),
                          (tmp_path / "x.json", "bin", {}), (tmp_path / "x.h5", "xls", {}),
                          (tmp_path / "x.h5", "hdf5", {"cids": []}), (tmp_path / "x.h5", "hdf5", {"cids": [99]})):
        with pytest.raises(cv.ConvertError):
            cv.Converter(big_source, str(path), fmt, **kw)
    assert (os.path.getsize(src_path), os.path.getmtime(src_path)) == (size, mtime)
    with pytest.raises(OSError):
        run(big_source, tmp_path / "no_dir" / "x.h5", "hdf5")
    assert not os.path.exists(tmp_path / "no_dir")


def test_not_enough_disk_space(big_source, tmp_path, monkeypatch):
    monkeypatch.setattr(cv.shutil, "disk_usage", lambda p: type("U", (), {"free": 1000})())
    with pytest.raises(cv.ConvertError, match="Not enough free disk space"):
        run(big_source, tmp_path / "x.tdms", "tdms")
    assert os.listdir(tmp_path) == ["big.tdms"]


@pytest.mark.parametrize("fmt", FORMATS)
def test_check_finds_a_wrong_byte(fmt, big_source, tmp_path, monkeypatch):
    """A byte that changes after the copy (disk or kernel fault): the check fails, nothing is written."""
    orig = cv.Converter._copy

    def bad_copy(self):
        yield from orig(self)
        o = self._outs[0]
        cv._pwrite(self._out.fd, b"\x5a" * 8, o.dsts[0] + 8)  # os.pwrite does not exist on Windows

    monkeypatch.setattr(cv.Converter, "_copy", bad_copy)
    with pytest.raises(cv.ConvertError, match="Check failed"):
        run(big_source, tmp_path / f"x{cv.FORMATS[fmt]}", fmt)
    assert os.listdir(tmp_path) == ["big.tdms"]


@pytest.mark.parametrize("source_name, out_name, fmt", [
    ("result.h5.part", "result.h5", "hdf5"),       # the temporary file of the output is the source
    ("result.tdms.part", "result.tdms", "tdms"),
    ("x.json.part", "x.bin", "bin"),               # the temporary JSON file is the source
])
def test_source_named_like_a_temporary_file_is_refused(source_name, out_name, fmt, scenario, open_source, tmp_path):
    path, _b, _n = scenario("contiguous")
    src_path = tmp_path / source_name
    src_path.write_bytes(open(path, "rb").read())
    before = src_path.read_bytes()
    src = open_source(src_path)
    with pytest.raises(cv.ConvertError, match="replace the open TDMS file"):
        cv.Converter(src, str(tmp_path / out_name), fmt)
    assert src_path.read_bytes() == before
    assert sorted(os.listdir(tmp_path)) == sorted([source_name, os.path.basename(os.path.dirname(path))])


def test_written_paths_cover_every_touched_file(tmp_path):
    """The source check covers outputs, .part files, rollback copies and the old index (TDMS)."""
    o = str(tmp_path / "o")
    assert cv.written_paths(o + ".h5", "hdf5") == [o + ".h5", o + ".h5.part"]
    assert cv.written_paths(o + ".tdms", "tdms") == [o + ".tdms", o + ".tdms.part", o + ".tdms_index"]
    paths = cv.written_paths(o + ".bin", "bin")
    assert paths[:4] == [o + ".bin", o + ".json", o + ".bin.part", o + ".json.part"]
    assert paths[4:] == [f"{o}.bin.{os.getpid()}.old", f"{o}.json.{os.getpid()}.old"]


def _old_bin_pair(tmp_path):
    out = tmp_path / "o.bin"
    out.write_bytes(b"old bin")
    (tmp_path / "o.json").write_text("old json")
    return out


def _assert_old_pair_only(tmp_path, out):
    assert out.read_bytes() == b"old bin" and (tmp_path / "o.json").read_text() == "old json"
    assert sorted(f for f in os.listdir(tmp_path) if f.startswith("o.")) == ["o.bin", "o.json"]  # no .part, no .old


def test_bin_pair_rolls_back_when_the_second_rename_fails(big_source, tmp_path, monkeypatch):
    """New .bin in place, then the .json rename fails: the old complete pair comes back."""
    out = _old_bin_pair(tmp_path)
    real = os.replace

    def replace(a, b):
        if str(a).endswith("o.json.part"):
            raise PermissionError(errno.EACCES, "locked by another program")
        return real(a, b)

    monkeypatch.setattr(cv.os, "replace", replace)
    with pytest.raises(PermissionError):
        run(big_source, out, "bin")
    _assert_old_pair_only(tmp_path, out)


def test_bin_pair_untouched_when_an_old_file_is_locked(big_source, tmp_path, monkeypatch):
    """The old .bin cannot move aside (open in another program): nothing changes."""
    out = _old_bin_pair(tmp_path)
    real = os.replace

    def replace(a, b):
        if str(a).endswith("o.bin") and str(b).endswith(".old"):
            raise PermissionError(errno.EACCES, "locked by another program")
        return real(a, b)

    monkeypatch.setattr(cv.os, "replace", replace)
    with pytest.raises(PermissionError):
        run(big_source, out, "bin")
    _assert_old_pair_only(tmp_path, out)


def test_bin_pair_keeps_old_files_if_they_cannot_come_back(big_source, tmp_path, monkeypatch):
    """Worst case (the rollback fails too): the error names the old files, which stay on the disk."""
    out = _old_bin_pair(tmp_path)
    real = os.replace

    def replace(a, b):
        if str(a).endswith("o.json.part") or str(a).endswith(".old"):
            raise PermissionError(errno.EACCES, "locked by another program")
        return real(a, b)

    monkeypatch.setattr(cv.os, "replace", replace)
    with pytest.raises(cv.ConvertError, match="kept as") as err:
        run(big_source, out, "bin")
    kept = [f for f in os.listdir(tmp_path) if f.endswith(".old")]
    assert sorted(kept) == sorted(os.path.basename(p) for p in str(err.value).split("kept as: ")[1].split(", "))
    assert sorted(open(tmp_path / f, "rb").read() for f in kept) == [b"old bin", b"old json"]


def test_bin_pair_replaced_together(big_source, tmp_path):
    out = _old_bin_pair(tmp_path)
    run(big_source, out, "bin")
    assert out.read_bytes() != b"old bin" and json.loads((tmp_path / "o.json").read_text())["data_file"] == "o.bin"
    assert not [f for f in os.listdir(tmp_path) if f.endswith((".old", ".part"))]


def test_stale_index_of_old_output_removed(big_source, tmp_path):
    out = tmp_path / "o.tdms"
    out.write_bytes(b"old")
    (tmp_path / "o.tdms_index").write_bytes(b"TDSh old index")
    res = run(big_source, out, "tdms")
    assert not (tmp_path / "o.tdms_index").exists()
    assert any("index" in n for n in res.notes)
    TdmsFile.read(str(out))  # the new file reads without the old index


# -- copy paths ------------------------------------------------------------------------------

def _variant_bytes(src, tmp_path, fmt, tag):
    out = tmp_path / tag / f"o{cv.FORMATS[fmt]}"
    out.parent.mkdir()
    run(src, out, fmt)
    return out.read_bytes()


@pytest.mark.parametrize("fmt", ["bin", "tdms"])
def test_copy_paths_give_the_same_file(fmt, scenario, open_source, tmp_path, monkeypatch):
    path, builder, notes = scenario("chunks")
    src = open_source(path)
    assert any(o == "copy" for o in [cv.Converter(src, str(tmp_path / "p.tdms"), fmt)._plan_channel(c).mode
                                     for c in src.model.channels])
    ref = _variant_bytes(src, tmp_path, fmt, "kernel")
    with monkeypatch.context() as m:  # copy_file_range refused (other file system): pread + pwrite
        def refuse(*a, **k):
            raise OSError(errno.EXDEV, "cross-device")
        m.setattr(cv.os, "copy_file_range", refuse, raising=False)
        assert _variant_bytes(src, tmp_path, fmt, "exdev") == ref
    with monkeypatch.context() as m:  # no copy_file_range (Windows, macOS)
        m.delattr(cv.os, "copy_file_range", raising=False)
        assert _variant_bytes(src, tmp_path, fmt, "none") == ref
    with monkeypatch.context() as m:  # Windows: output order, seek + read, seek + write
        m.setattr(cv, "_SOURCE_ORDER", False)
        m.setattr(fastread, "_readinto_at", fastread._seek_readinto)
        m.setattr(cv, "_pwrite", lambda fd, mv, off: (os.lseek(fd, off, os.SEEK_SET), os.write(fd, mv))[1])
        m.delattr(cv.os, "copy_file_range", raising=False)
        assert _variant_bytes(src, tmp_path, fmt, "windows") == ref


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("name", ["interleaved", "truncated_interleaved", "big_endian", "growing"])
def test_family_small_reads_into_large_buffers(name, fmt, scenario, open_source, tmp_path, monkeypatch):
    """Family path with tiny sizes: many partial reads per buffer, partial last buffer."""
    monkeypatch.setattr(cv, "FAMILY_STEP_BYTES", 600)
    monkeypatch.setattr(cv, "FAMILY_SUB_BYTES", 56)
    monkeypatch.setattr(cv, "TDMS_BLOCK", 13)
    path, builder, notes = scenario(name)
    src = open_source(path)
    out = tmp_path / f"f{cv.FORMATS[fmt]}"
    run(src, out, fmt)
    check_output(src, out, fmt)


def test_cluster_reads_merge_near_runs(scenario, open_source, tmp_path, monkeypatch):
    """pread + pwrite path: runs that are close in the source share one read."""
    path, builder, notes = scenario("contiguous")
    src = open_source(path)
    monkeypatch.delattr(cv.os, "copy_file_range", raising=False)
    reads = []
    orig = fastread.read_exact
    monkeypatch.setattr(fastread, "read_exact", lambda fd, buf, off: (reads.append(len(buf)), orig(fd, buf, off)))
    conv = cv.Converter(src, str(tmp_path / "o.bin"), "bin", verify=False)
    for _ in conv.run():
        pass
    runs = conv._byte_runs([o for o in conv._outs if o.mode == "copy"])[0].size
    assert conv.committed and runs == 15  # 3 channels x 5 segments
    assert 0 < len(reads) < runs
    check_output(src, tmp_path / "o.bin", "bin")


# -- commit on an executor ---------------------------------------------------------------------

def test_cancel_during_sync_removes_part(big_source, tmp_path, monkeypatch):
    gate = threading.Event()
    started = threading.Event()
    orig = cv._Output.sync

    def slow_sync(self):
        started.set()
        gate.wait(10)
        orig(self)

    monkeypatch.setattr(cv._Output, "sync", slow_sync)
    out = tmp_path / "o.tdms"
    with ThreadPoolExecutor(1) as ex:
        conv = cv.Converter(big_source, str(out), "tdms", executor=ex)
        steps = conv.run()
        text = ""
        while not started.is_set() or "Saving" not in text:
            text = next(steps)[2]
        steps.close()  # cancel while the job waits in fsync
        gate.set()
    assert not out.exists()
    assert os.listdir(tmp_path) == ["big.tdms"]


def test_sync_on_executor(big_source, tmp_path):
    with ThreadPoolExecutor(1) as ex:
        conv = cv.Converter(big_source, str(tmp_path / "o.h5"), "hdf5", executor=ex)
        for _ in conv.run():
            pass
    assert conv.committed and (tmp_path / "o.h5").exists()
    check_output(big_source, tmp_path / "o.h5", "hdf5")


# -- command line ---------------------------------------------------------------------------------

def test_cli_converts(scenario, tmp_path, capsys):
    from tdmsviewer.app import main

    p1, _b, _n = scenario("waveform")
    p2, _b, _n = scenario("contiguous")
    outdir = tmp_path / "outs"
    outdir.mkdir()
    assert main(["--to", "hdf5", p1, p2, "-o", str(outdir)]) == 0
    assert sorted(os.listdir(outdir)) == ["contiguous.h5", "waveform.h5"]
    assert main(["--to", "hdf5", p1, p2, "-o", str(outdir)]) == 1  # exists, no --force
    assert main(["--to", "hdf5", "--force", p1, p2, "-o", str(outdir)]) == 0
    assert main(["--to", "tdms", "--channels", "Wave/s*", p1]) == 0
    assert TdmsFile.read(cv.default_output(p1, "tdms"))["Wave"].channels()[0].name == "sine"
    assert len(TdmsFile.read(cv.default_output(p1, "tdms"))["Wave"].channels()) == 1
    assert main(["--to", "bin", "--channels", "nothing/*", p1]) == 1
    assert main(["--to", "bin", str(tmp_path / "missing.tdms")]) == 1
    out = capsys.readouterr()
    assert "Converted 3 channels" in out.out and "exists" in out.err and "No channel matches" in out.err
    with pytest.raises(SystemExit):
        main(["-o", "x.h5", p1])  # -o without --to


def test_cli_refuses_colliding_outputs(scenario, tmp_path, capsys):
    """Two inputs must never write the same output; an output must never be an input."""
    from tdmsviewer.app import main

    p1, _b, _n = scenario("waveform")
    d2 = tmp_path / "other"
    d2.mkdir()
    p2 = d2 / os.path.basename(p1)  # the same file name in another folder
    p2.write_bytes(open(p1, "rb").read())
    outdir = tmp_path / "outs"
    outdir.mkdir()
    before = open(p1, "rb").read()
    assert main(["--to", "hdf5", "--force", p1, str(p2), "-o", str(outdir)]) == 2  # same name, one folder
    assert main(["--to", "tdms", "--force", p1, p1, "-o", str(outdir)]) == 2  # the same input twice
    assert main(["--to", "tdms", "--force", p1, "-o", p1]) == 2  # the output is the input
    assert os.listdir(outdir) == []  # nothing written
    assert open(p1, "rb").read() == before
    err = capsys.readouterr().err
    assert "give the same output file" in err and "is an input file" in err
    p3, _b, _n = scenario("contiguous")
    assert main(["--to", "hdf5", p1, "-o", str(outdir), p3]) == 0  # files after -o are inputs too
    assert sorted(os.listdir(outdir)) == ["contiguous.h5", "waveform.h5"]


def test_cli_runs_without_qt(scenario, tmp_path):
    """Conversion on a server: no Qt module is imported."""
    p, _b, _n = scenario("all_dtypes")
    code = ("import sys; from tdmsviewer.app import main; rc = main(['--to', 'tdms', sys.argv[1], '-o', sys.argv[2]]);"
            "bad = [m for m in sys.modules if m.split('.')[0] in ('pyqtgraph', 'PySide6', 'PyQt5', 'PyQt6')];"
            "print(bad); sys.exit(rc or bool(bad))")
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    r = subprocess.run([sys.executable, "-c", code, p, str(tmp_path / "o.tdms")], cwd=root, capture_output=True,
                       text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.strip().endswith("[]")


# -- engine and GUI ------------------------------------------------------------------------------------

@pytest.fixture
def engine_driver(qtbot):
    from engine_helpers import Driver
    from tdmsviewer.engine import DataEngine

    eng = DataEngine()
    yield Driver(qtbot, eng)
    eng.shutdown()


def test_engine_convert_cancel_and_new_file(engine_driver, scenario, tmp_path, monkeypatch, qtbot):
    from tdmsviewer.engine import ConvertRequest

    drv = engine_driver
    path, _b, _n = scenario("waveform")
    gen, model = drv.open(path)
    out = tmp_path / "e.h5"
    seq = drv.seq()
    drv.eng.request_convert(ConvertRequest(seq, str(out), "hdf5"))
    ok, msg, notes = drv.wait("convertDone", lambda g, s, r: g == gen and s == seq)[2]
    assert ok and msg.startswith("Converted 3 channels") and out.exists()
    assert drv.rec.find("progress", lambda g, f, t: g == gen and f == 1.0 and t == msg)
    # Cancel while the worker is inside the conversion (a gate holds it at the copy: no timing
    # race; the same point on all systems, also where there is no kernel copy).
    entered, gate = threading.Event(), threading.Event()
    orig = cv.Converter._copy

    def held_copy(self):
        entered.set()
        gate.wait(10)
        yield from orig(self)

    monkeypatch.setattr(cv.Converter, "_copy", held_copy)
    out2 = tmp_path / "e2.tdms"
    seq2 = drv.seq()
    drv.eng.request_convert(ConvertRequest(seq2, str(out2), "tdms", ranges=None))
    qtbot.waitUntil(entered.is_set, timeout=10_000)
    drv.eng.cancel_convert()
    gate.set()
    ok, msg, _ = drv.wait("convertDone", lambda g, s, r: g == gen and s == seq2)[2]
    assert not ok and "cancelled" in msg
    qtbot.waitUntil(lambda: not [f for f in os.listdir(tmp_path) if f.endswith(".part")], timeout=5000)
    assert not out2.exists()
    # A refused output answers at once (no exception in the worker).
    seq3 = drv.seq()
    drv.eng.request_convert(ConvertRequest(seq3, path, "tdms"))
    ok, msg, _ = drv.wait("convertDone", lambda g, s, r: g == gen and s == seq3)[2]
    assert not ok and "replace the open TDMS file" in msg
    assert not drv.rec.errors()


def _gui_file(tmp_path):
    from nptdms import ChannelObject, GroupObject, TdmsWriter

    path = str(tmp_path / "gui.tdms")
    n = 20_000
    props = {"wf_increment": 1e-3, "wf_start_offset": 0.0, "unit_string": "V"}
    with TdmsWriter(path) as w:
        w.write_segment([GroupObject("A"), ChannelObject("A", "sine", np.sin(np.arange(n) / 50.0), props),
                         ChannelObject("A", "ramp", np.arange(n) * 0.5, props),
                         ChannelObject("B", "text", np.array([f"s{i}" for i in range(10)]))])
    return path


@pytest.fixture
def gui(qtbot, tmp_path):
    from pyqtgraph.Qt.QtCore import QSettings

    from tdmsviewer.engine import DataEngine
    from tdmsviewer.mainwindow import MainWindow

    for f in (QSettings.NativeFormat, QSettings.IniFormat):
        QSettings.setPath(f, QSettings.UserScope, str(tmp_path / "cfg"))
    QSettings("tdmsviewer", "tdmsviewer").clear()
    eng = DataEngine()
    w = MainWindow(eng)
    qtbot.addWidget(w)
    w.resize(1200, 800)
    w.show()
    yield w
    eng.shutdown()


def _gui_open(qtbot, w, path):
    with qtbot.waitSignal(w.engine.opened, timeout=10_000):
        w.open_file(path)
    qtbot.waitUntil(lambda: all(s.done for s in w.engine._stores), timeout=20_000)
    qtbot.wait(200)


def _fake_dialog(monkeypatch, values):
    from pyqtgraph.Qt.QtWidgets import QDialog

    import tdmsviewer.mainwindow as mw

    class Fake:
        def __init__(self, *a, **k):
            self.kw = k

        def exec(self):
            return QDialog.Accepted

        def values(self):
            return values

    monkeypatch.setattr(mw, "ConvertDialog", Fake)


def test_gui_convert_whole_file(qtbot, gui, tmp_path, monkeypatch):
    path = _gui_file(tmp_path)
    _gui_open(qtbot, gui, path)
    out = str(tmp_path / "g.h5")
    _fake_dialog(monkeypatch, ("hdf5", out, False, False))
    with qtbot.waitSignal(gui.engine.convertDone, timeout=20_000):
        gui.convert_file()
        assert gui.cancel_btn.isVisibleTo(gui) and not gui.act_convert.isEnabled()
    assert not gui.cancel_btn.isVisibleTo(gui) and gui.act_convert.isEnabled()
    assert gui.status_label.text().startswith("Converted 3 channels")
    with h5py.File(out) as f:
        assert list(f) == ["A", "B"] and f["A"]["sine"].shape == (20_000,)
    assert gui.settings.value("convert/format") == "hdf5"


def test_gui_convert_visible_range(qtbot, gui, tmp_path, monkeypatch):
    path = _gui_file(tmp_path)
    _gui_open(qtbot, gui, path)
    gui.plot.set_view(2.0, 3.0)  # seconds: samples 2000 .. 3000 at 1 ms
    qtbot.wait(200)
    out = str(tmp_path / "cut.tdms")
    _fake_dialog(monkeypatch, ("tdms", out, False, True))
    monkeypatch.setattr("tdmsviewer.mainwindow.QMessageBox.information", lambda *a, **k: None)
    with qtbot.waitSignal(gui.engine.convertDone, timeout=20_000) as sig:
        gui.convert_file()
    ok, msg, notes = sig.args[2]
    assert ok, msg
    f = TdmsFile.read(out)
    sine = f["A"]["sine"]
    assert len(sine) == 1001  # x in [2.0, 3.0] inclusive
    assert sine.properties["wf_start_offset"] == pytest.approx(2.0)
    assert np.array_equal(sine[:], np.sin(np.arange(2000, 3001) / 50.0))
    assert len(f["B"]["text"]) == 10  # no X axis: all samples


def test_gui_cancel_and_open_confirm(qtbot, gui, tmp_path, monkeypatch):
    from pyqtgraph.Qt.QtWidgets import QMessageBox

    path = _gui_file(tmp_path)
    _gui_open(qtbot, gui, path)
    gate = threading.Event()  # holds the worker in the copy until the cancel is sent
    orig = cv.Converter._copy

    def held_copy(self):
        gate.wait(10)
        yield from orig(self)

    monkeypatch.setattr(cv.Converter, "_copy", held_copy)
    out = str(tmp_path / "c.bin")
    _fake_dialog(monkeypatch, ("bin", out, False, False))
    with qtbot.waitSignal(gui.engine.convertDone, timeout=20_000) as sig:
        gui.convert_file()
        gui.cancel_conversion()
        gate.set()
    assert not sig.args[2][0] and "cancelled" in sig.args[2][1]
    assert not os.path.exists(out) and not os.path.exists(out + ".part")
    assert not gui.cancel_btn.isVisibleTo(gui)
    # While a conversion runs, opening another file asks first.
    asked = []
    monkeypatch.setattr("tdmsviewer.mainwindow.QMessageBox.question",
                        lambda *a, **k: asked.append(a[2]) or QMessageBox.No)
    gui._set_converting(True)
    gui.open_file(path)
    assert asked and "conversion is running" in asked[0]
    gui._set_converting(False)


def test_convert_dialog(qtbot, tmp_path, monkeypatch):
    from tdmsviewer.convertdialog import ConvertDialog

    src = str(tmp_path / "m.tdms")
    open(src, "wb").close()
    d = ConvertDialog(None, src, 10, 3, fmt="hdf5")
    qtbot.addWidget(d)
    assert d.path().endswith("m.h5") and d.rb_sel.isChecked()
    d.fmt_combo.setCurrentIndex(d.fmt_combo.findData("tdms"))
    assert d.path().endswith("m_converted.tdms")
    d.fmt_combo.setCurrentIndex(d.fmt_combo.findData("bin"))
    assert d.path().endswith("m.bin")
    assert d.values() == ("bin", str(tmp_path / "m.bin"), True, False)
    warned = []
    monkeypatch.setattr("tdmsviewer.convertdialog.QMessageBox.warning", lambda *a, **k: warned.append(a[2]))
    d.path_edit.setText(src)
    d.fmt_combo.setCurrentIndex(d.fmt_combo.findData("tdms"))
    d.path_edit.setText(src)
    d._accept()
    assert warned and "open TDMS file" in warned[-1]
