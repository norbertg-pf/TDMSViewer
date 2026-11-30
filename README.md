# TDMS Viewer

Fast, read-only viewer for NI TDMS files on Ubuntu and Windows. It has the
functions of the NI "TDMS File Viewer" and adds tools for fast analysis. It is
free and open source (Python, Qt). DAQ Universal starts it from its toolbar
(git submodule `external/TDMSViewer`).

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
- **Read-only.** The viewer never writes to a TDMS file.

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

## Develop

```bash
python3 -m pip install -e ".[pyside6,test]"          # or ".[pyqt5,test]"
QT_QPA_PLATFORM=offscreen python3 -m pytest
QT_QPA_PLATFORM=offscreen PYQTGRAPH_QT_LIB=PyQt5 python3 -m pytest   # the DAQ Universal binding
python3 -m tdmsviewer file.tdms
```

Dependencies: NumPy (BSD), npTDMS (LGPL-3.0), pyqtgraph (MIT), and one Qt
binding: PySide6 (LGPL-3.0) or PyQt5 (GPL-3.0). The test suite passes with the oldest and the newest
allowed versions: NumPy 1.26 and 2.4, npTDMS 1.11, PySide6 6.8 and 6.11,
pyqtgraph 0.13.7 and 0.14. npTDMS and pyqtgraph are capped below their next
minor version, because the viewer uses their internals.
