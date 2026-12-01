# TDMS Viewer

Fast viewer for NI TDMS files on Ubuntu and Windows. It has the functions of
the NI "TDMS File Viewer", adds tools for fast analysis and a fast converter
to HDF5, raw binary and TDMS. It is free and open source (Python, Qt). DAQ
Universal starts it from its toolbar (git submodule `external/TDMSViewer`).

Run from the source folder, in its own virtual environment (`.venv`):

```bash
./run.sh measurement.tdms    # first start: makes .venv and installs (~1 min, ~760 MB)
python3 main.py              # later: main.py uses .venv automatically
```

Without a virtual environment: `python3 -m pip install -r requirements.txt`,
then `TDMSVIEWER_NO_VENV=1 python3 main.py`. An active virtual environment
of your own is always used as it is.

Windows (PowerShell, Python 3.10 or later):

```powershell
py -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
py main.py measurement.tdms    # main.py uses .venv automatically
```

Qt binding: PySide6 (default, `requirements.txt`) or PyQt5. The viewer uses
the binding that pyqtgraph finds. `PYQTGRAPH_QT_LIB=PyQt5` selects one.

Or install it for your user (command `tdmsviewer`, menu entry, double-click
on `.tdms` files):

```bash
packaging/install-ubuntu.sh
tdmsviewer measurement.tdms
```

The double-click runs the installed copy. Update it after new code
(`git pull`): run `packaging/install-ubuntu.sh --no-apt` again. With
`--link`, the double-click runs this folder: `git pull` is enough.
Help > About and `tdmsviewer --version` show the version and build:
`1.1.0, build 35 (a967505, 2026-11-30)` = commit count, commit, date;
", local changes" if files differ from that commit.

If Qt reports a missing `xcb` plugin, install the system libraries:
`sudo apt-get install libxcb-cursor0 libxkbcommon-x11-0 libegl1`.

### Install on Windows

For your user, no administrator rights: Start menu entry "TDMS Viewer",
double-click on `.tdms` files, and the command `tdmsviewer` (also
`tdmsviewer --to hdf5 file.tdms`). It needs Python 3.10 or later
([python.org](https://www.python.org/downloads/), or
`winget install -e --id Python.Python.3.13`).

Get this folder (`git clone https://github.com/norbertg-pf/TDMSViewer`, or
Code > Download ZIP on GitHub), then double-click
`packaging\install-windows.cmd`, or in PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -File packaging\install-windows.ps1
```

| Option | Use |
|---|---|
| (none) | Install, or update after `git pull` (run it again) |
| `-Link` | The viewer runs this folder: `git pull` is enough |
| `-Uninstall` | Remove the viewer, the Start menu entry, the `.tdms` entries and the command |
| `-NoPath` | No `tdmsviewer` command |
| `-Python "py -3.12"` | Use this Python |
| `-InstallDir D:\Tools\TDMSViewer` | Install into this folder (give it to `-Uninstall` too) |

The viewer goes to `%LOCALAPPDATA%\TDMSViewer` (its own Python packages,
about 760 MB). One installation per user (one Start menu entry).
Windows keeps the program that you chose for `.tdms` files. If another
program opens them (for example the NI viewer): right-click a `.tdms` file >
Open with > TDMS Viewer > Always. Close the viewer before an update.

## Main points

- **Same layout as NI.** File path, "File contents" tree, property table,
  graph with palette and legend, values table, Start index / Samples / All.
- **Any file size.** The graph shows the exact minimum and maximum of each
  screen pixel column. A one-sample spike is never hidden. Zoom and pan stay
  fast on files larger than RAM.
- **Exact values.** Tables show the stored value with full precision.
  Statistics are exact for any range (relative error ~1e-16). Timestamps
  are exact to 1 ns (npTDMS alone rounds to 1 µs). int64/uint64 values stay
  exact integers.
- **Nothing is hidden.** ±Inf samples are drawn as red triangles. Samples
  with NaN (dropouts) break the line, also when zoomed out.
- **Damaged files open.** Garbage or zeros after the last segment (writer
  crash), a `.tdms_index` from another run, names that are not UTF-8, EXT
  (80-bit) values and out-of-range timestamps give one clear warning each,
  never silently wrong data.
- **Network drives and files that still sync.** The window never waits for
  the disk. Open shows its progress; opening another file or Quit stops it
  at once. A file that is not complete on the disk yet (for example Google
  Drive still syncing) shows the part that is there, never zeros for the
  missing part.
- **Fast converter.** TDMS to HDF5, raw binary + JSON, or defragmented TDMS:
  all channels, selected channels or the visible X range. Exact values,
  checked after the write, never a half-written file. Also on the command
  line without a display (see [Convert](#convert)).
- **Read-only.** The viewer never changes a TDMS file. The converter writes
  only new files, never the open file.

## Functions

| Function | How to use |
|---|---|
| Open | `...` button, Ctrl+O, drag and drop, recent files, F5 reload |
| Select data | Tree: file = all channels, group = its channels, channel = one. Ctrl/Shift-click for more |
| Range | Start index, Samples, All (All is on by default) |
| Graph palette | Zoom to fit, zoom box, zoom X, zoom Y, zoom about point, pan, previous view |
| Mouse | Wheel zoom (Shift: X, Ctrl: Y), middle drag pan, double-click fit |
| Legend | Checkbox per plot. Right-click: show all / hide all / show only, color, line width, line / points |
| X axis | Waveform time (`wf_increment`), sample index, or any channel (for example `Time`). Labels: number, relative time (HH:MM:SS.fff), absolute local time |
| X-Y plot | Select a channel that is not monotonic as X (for example current) |
| Cursors | Two cursors (C key). Readout of x, Δx, 1/Δx. Table follows cursor 1 |
| Statistics | Tab "Statistics": N, NaN count, min, max, peak-peak, mean, std dev, RMS, cursor values, C2 − C1, for the visible range or between the cursors |
| Values table | Lazy, one page of 262 144 rows. The page moves to cursor 1; Start index moves it too. Ctrl+C copies with full precision |
| Properties | NI order (ASCII sort), NI_ChannelLength, NI_DataType, filter box |
| Export | Ctrl+E: visible range as CSV (full resolution); graph image: right-click > Export |
| Convert | Ctrl+Shift+E: HDF5, raw binary + JSON, or TDMS. All or selected channels, all samples or the visible X range. ✕ in the status bar cancels |

## Convert

File > Convert (Ctrl+Shift+E) writes a new file. The source file does not change.

| Format | Contents | Read with |
|---|---|---|
| HDF5 `.h5` | One group per TDMS group, one dataset per channel, file order. Properties are attributes with their TDMS types | MATLAB `h5read`, Python `h5py`, HDFView |
| Raw binary `.bin` + `.json` | `.bin`: only values, each channel in one block, little endian, 64-byte aligned. `.json`: offset, dtype, count, properties with their TDMS types, string channels | `numpy.fromfile`, MATLAB `fread` |
| TDMS `.tdms` | Defragmented copy: blocks of 1 Mi values per channel. Equal segments have no metadata | All TDMS tools. Opens fast, reads any range fast |

Rules:

- **Exact.** Numbers keep their type and bits. Timestamps: TDMS keeps the
  128-bit value. HDF5 and binary store int64 ns since 1970-01-01 UTC
  (HDF5 attribute `units`). Property types stay (I16 stays I16).
- **Scaled and DAQmx channels** are written as the scaled values (float64),
  as the viewer shows them. Their scaling properties are removed, so no tool
  scales them twice.
- **Visible X range.** `wf_start_time` moves by the cut samples (exact to
  2^-64 s), so the absolute time axis stays correct.
- **Never a half-written file.** The output is written as `<name>.part`,
  checked, saved to the disk (fsync) and then renamed. Cancel, an error or
  a full disk leave no output, and an old file of the same name stays (raw
  binary: the old `.bin` and `.json` stay together, or both are replaced).
- **Checked.** After the copy, an independent reader (h5py, npTDMS, numpy)
  reads sample windows of each channel back and compares them with the
  source. The free disk space is checked before the copy.

Command line, without a window (no display or Qt needed):

```bash
tdmsviewer --to hdf5 measurement.tdms
```

```bash
tdmsviewer --to tdms -o converted/ *.tdms
```

```bash
tdmsviewer --to bin --channels 'Magnet/*' --force run.tdms
```

Output next to each input (`measurement.h5`, `run.bin` + `run.json`,
`x_converted.tdms`) or in the `-o` folder. `--force` replaces files,
`--no-sync` does not wait for the disk. Exit code 0: all files converted.
From Python: `tdmsviewer.convert.convert_file("run.tdms", "run.h5", "hdf5")`.

Read one raw binary channel (Python):

```python
import json, numpy as np
c = json.load(open("run.json"))["groups"][0]["channels"][0]
y = np.fromfile("run.bin", dtype=c["dtype"], count=c["count"], offset=c["offset"])
```

MATLAB: `fseek` to `offset`, then `fread(f, count, type)` for number
channels (`type` is for example `float64`, `int16`; bool: `uint8`).

How the converter is fast:

1. **Copy in the kernel.** Plain channel data goes from the source to the
   output with `copy_file_range`: no copy through Python, one forward pass
   over the source file.
2. **HDF5 without its write path.** The datasets get their disk space when
   they are made; the values go straight to their file offsets.
3. **One pass for small pieces.** Interleaved data and small segments are
   read in one pass per channel family, with large reads.
4. **Constant memory.** 3 to 60 MB for any file size (more segments: more
   metadata). npTDMS reads the whole file into RAM first.

## Performance

512 MB file (16 channels x 4M float64 samples, 500 segments), warm page
cache, 4-core Xeon 2.1 GHz. Naive = npTDMS `TdmsFile.read` + NumPy min/max.
Full table: `bench/bench_engine.py`.

| Operation | TDMS Viewer | Naive | Gain |
|---|---|---|---|
| Open (metadata, checks) | 49 ms | - | - |
| First full plot | 117 ms | 2008 ms | 17x |
| Plot full view (2000 px, all channels) | 9.7 ms | 83 ms | 9x |
| Statistics, full range, all channels | 0.86 ms | 253 ms | 290x |
| Read 4096 samples of one channel | 15 us | 66 us | 4x |
| Load all channels (RAM mode) | 0.4 s | 1.9 s | 5x |

A file with 20 000 segments opens in 1.5 s (npTDMS parses the segment
table in 1.4 s of it); plots and statistics stay at the same speed.

Large DAQ Universal file: 18.4 GB, 288 segments of 64 MB (1 s each),
8 channels x 288M samples, PyQt5, same machine. Before = version 1.0.0.

| Operation | Before | Now |
|---|---|---|
| Window blocked at open and at each tree click | 1 to 4.9 s | less than 0.1 s |
| File shown in the window | 4.6 to 5.0 s | 0.22 s |
| Background load of all data (disk cache changes it) | 23 to 39 s | 17 to 31 s |
| Peak RAM | 5.85 GB | 5.20 GB |
| Open, half of the file on a slow drive (0.3 s per request) | 88 s, no progress | 76 s, with progress |
| Open another file during that open | waits until that open ends | 0.3 s |

Converter: 512 MB files (16 channels x 4M float64 samples), warm page
cache, same machine. npTDMS = `TdmsFile.read` + `as_hdf` / `tofile` /
`TdmsWriter` (no fsync). Full table: `bench/bench_convert.py`.

| File | Format | Converter | npTDMS | Gain | RAM: converter / npTDMS |
|---|---|---|---|---|---|
| 500 segments | HDF5 | 0.27 s | 0.59 s | 2.2x | 4 MB / 492 MB |
| 500 segments | binary | 0.30 s | 0.56 s | 1.9x | 3 MB / 491 MB |
| 500 segments | TDMS | 0.29 s | 0.69 s | 2.4x | 11 MB / 491 MB |
| interleaved, 1000 segments | HDF5 | 0.68 s | 1.45 s | 2.1x | 16 MB / 493 MB |
| interleaved, 1000 segments | binary | 0.59 s | 1.72 s | 2.9x | 14 MB / 492 MB |
| interleaved, 1000 segments | TDMS | 0.64 s | 1.74 s | 2.7x | 15 MB / 492 MB |
| 20 000 small segments | TDMS | 1.63 s | 3.16 s | 1.9x | 58 MB / 531 MB |

With fsync (the default: the data is on the disk) each conversion takes
about 1 s here: the speed of this disk. The converted 20 000-segment file
has 4 segments: open + read 1000 samples takes 43 ms in the viewer and
20 ms in npTDMS (source: 1526 ms and 1220 ms, 35x and 60x faster).

![File with all channels](docs/screenshot_file.png)
![Group, cursors and statistics](docs/screenshot_cursors_statistics.png)
![Time channel as X axis](docs/screenshot_time_channel_x.png)

## How it is fast

1. **Metadata only at open.** Channel data loads in the background.
2. **Direct reads.** A reader uses the npTDMS segment table and reads with
   `preadv`, 3 to 30 times faster than npTDMS. One pass over the segment
   table builds all channels; equal segments merge into one part.
3. **Checked before use.** npTDMS decodes the first values of the first
   and last segment of each layout kind (and spread segments). The direct
   reader must give the same bytes; if not, npTDMS is used for that channel.
4. **One pass for many channels.** Channels written in small pieces (many
   small segments, interleaved data) load together in one pass over the file.
5. **RAM when it fits.** Channels go to RAM up to 40 % of free memory. Larger
   files stay on disk.
6. **Min/max pyramid.** Per 256 samples: count, min, max, mean and M2. Levels
   of 8x. A view update touches about 2 values per pixel, not all samples.
7. **One worker thread** owns the file. The newest request wins. The window
   never waits for the disk: it reads only RAM and the OS page cache.
8. **Open on its own thread.** A slow read cannot block the next open.
9. **Table in pages.** Qt keeps one header item per table row, so the
   table holds one page of rows, not the whole channel.

## Downsides and limits

- A channel as X axis must fit in RAM (8 bytes per sample).
- DAQmx raw, scaled, string, timestamp and EXT channels use npTDMS (slower
  reads). In files with interleaved or DAQmx data they load in one pass of
  npTDMS `data_chunks()`.
- Opening a file with very many segments is limited by npTDMS: about 65 µs
  per segment (20 000 segments: 1.4 s; with a `.tdms_index` about 0.4 s).
- A file that is still being written is shown as it was at open. Use F5.
- Network drive (for example a Google Drive mount): open reads the header
  of every segment. Each segment that is not on the disk yet costs one
  network request (a 36 GB DAQ file has about 600 segments).
- A file that is not complete on the disk shows only the data before its
  first missing part, also if later parts are already on the disk.
- The values table shows one page (262 144 rows). Ctrl+A selects that page.
- The graph shows the envelope (min/max) when zoomed out. Zoom in to see
  single samples (markers appear when points are far apart).
- Windows has no `pread`: reads from several threads run one after the other
  (seek + read). Reads are about 25 % slower than on Linux. Windows also has
  no read that only takes cached bytes: table values of channels on disk
  come from the worker thread (a short delay, the window does not wait).

Converter:

- The fsync waits until the data is on the disk: on a slow disk this save
  step takes the longest (it is the real write time). `--no-sync` skips it
  on the command line (not safe at a power loss).
- HDF5 output needs `h5py` (in `requirements.txt`). HDF5 files are not
  compressed: they are as large as the data (and fastest to read).
- Scaled and DAQmx channels become float64 (8 bytes per value, also if the
  raw data was int16). EXT (80-bit) channels become float64.
- String channels stay in RAM during the conversion. In raw binary they are
  in the `.json` file. HDF5 strings cannot hold NUL characters (written as
  U+FFFD, with a note). HDF5 names cannot hold `/` (written as `_`; the
  attribute `tdms_name` has the original name).
- A cut TDMS file starts at the cut (`wf_start_time` moves). A tool that
  shows only `wf_start_offset` shows time from the cut.
- A file with very many segments still opens slowly (npTDMS, see above):
  most of its conversion time is the open. The converted TDMS file opens
  in milliseconds.
- Windows and macOS have no `copy_file_range`: the converter reads and
  writes through a buffer (about 20 % slower in Linux tests). On Windows
  the copy writes the output in order (NTFS fills gaps with zeros).

## Develop

```bash
python3 -m pip install -e ".[pyside6,test]"          # or ".[pyqt5,test]"
QT_QPA_PLATFORM=offscreen python3 -m pytest
QT_QPA_PLATFORM=offscreen PYQTGRAPH_QT_LIB=PyQt5 python3 -m pytest   # the DAQ Universal binding
python3 -m tdmsviewer file.tdms
```

Windows CI (`.github/workflows/windows.yml`, every pull request): installs
with `install-windows.ps1` as a user does, uses the installed viewer
(command, conversion, window), runs the tests on Windows, then updates and
uninstalls.

Dependencies: NumPy (BSD), npTDMS (LGPL-3.0), pyqtgraph (MIT), and one Qt
binding: PySide6 (LGPL-3.0) or PyQt5 (GPL-3.0). h5py (BSD) only for HDF5
output (`pip install -e ".[hdf5]"`). The test suite passes with the oldest and the newest
allowed versions: NumPy 1.26 and 2.4, npTDMS 1.11, PySide6 6.8 and 6.11,
pyqtgraph 0.13.7 and 0.14. npTDMS and pyqtgraph are capped below their next
minor version, because the viewer uses their internals.
