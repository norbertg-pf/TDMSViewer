"""Program entry: `tdmsviewer [file.tdms]` or `python -m tdmsviewer [file.tdms]`."""

from __future__ import annotations

import argparse
import signal
import sys


def main(argv: list[str] | None = None) -> int:
    from . import buildinfo

    parser = argparse.ArgumentParser(
        prog="tdmsviewer", description="Fast viewer for NI TDMS files (never changes them).",
        epilog="Convert without a window: tdmsviewer --to hdf5 a.tdms b.tdms (outputs next to the inputs).")
    parser.add_argument("files", nargs="*", metavar="file", help="TDMS file to open (with --to: files to convert)")
    parser.add_argument("--version", action="store_true", help="print the version and build number, then quit")
    conv = parser.add_argument_group("convert (no window, no display needed)")
    conv.add_argument("--to", choices=("hdf5", "bin", "tdms"),
                      help="convert the files to HDF5, raw binary + JSON, or defragmented TDMS, then quit")
    conv.add_argument("-o", "--output", metavar="PATH",
                      help="output file (one input) or existing folder (default: next to each input)")
    conv.add_argument("--channels", action="append", metavar="GLOB",
                      help="only channels whose 'group/channel' matches, for example 'Group 1/*' (repeatable)")
    conv.add_argument("--force", action="store_true", help="replace existing output files")
    conv.add_argument("--no-sync", action="store_true",
                      help="do not wait until the data is on the disk (faster; not safe at a power loss)")
    args, qt_args = parser.parse_known_intermixed_args(argv)  # files may also follow -o PATH
    if args.version:  # before Qt starts: fast, also without a display
        print(f"tdmsviewer {buildinfo.version_text()}")
        return 0
    if args.to:  # no Qt import: runs on a server without a display or Qt libraries
        if qt_args:
            parser.error(f"unknown arguments: {' '.join(qt_args)}")
        from .convert import cli

        return cli(args)
    if args.output or args.channels or args.force or args.no_sync:
        parser.error("-o, --channels, --force and --no-sync need --to")
    buildinfo.capture()  # build number for the About box, read on a background thread

    from pyqtgraph.Qt import QT_LIB
    from pyqtgraph.Qt.QtCore import Qt
    from pyqtgraph.Qt.QtWidgets import QApplication

    # GUI and engine threads share the GIL: switch more often (default 5 ms).
    sys.setswitchinterval(0.002)

    if QT_LIB in ("PyQt5", "PySide2"):  # Qt 6 does this by default
        QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
        QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
        QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    app = QApplication([sys.argv[0], *qt_args])
    app.setApplicationName("TDMS Viewer")
    app.setOrganizationName("tdmsviewer")
    app.setDesktopFileName("tdmsviewer")
    if app.style().objectName().lower() not in ("fusion", "breeze", "adwaita"):
        app.setStyle("Fusion")
    import os

    from pyqtgraph.Qt.QtGui import QIcon

    app.setWindowIcon(QIcon(os.path.join(os.path.dirname(__file__), "icon.svg")))

    from .engine import DataEngine
    from .mainwindow import MainWindow

    engine = DataEngine()
    win = MainWindow(engine)
    app.aboutToQuit.connect(engine.shutdown)
    signal.signal(signal.SIGINT, signal.SIG_DFL)  # Ctrl+C in the terminal quits
    win.show()
    if args.files:
        win.open_file(args.files[0])
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
