"""Convert dialog: output format, channels, sample range and output file."""

from __future__ import annotations

import os

from pyqtgraph.Qt.QtWidgets import (
    QButtonGroup, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit,
    QMessageBox, QRadioButton, QToolButton, QVBoxLayout,
)

from . import convert

FORMAT_ITEMS = (
    ("hdf5", "HDF5 (.h5)",
     "One dataset per channel, properties as attributes. Opens in MATLAB, Python (h5py), HDFView."),
    ("bin", "Raw binary + JSON (.bin, .json)",
     "Values only, each channel in one block. The .json file gives offsets, types and properties. "
     "Read with numpy.fromfile or MATLAB fread."),
    ("tdms", "TDMS, defragmented (.tdms)",
     "Large blocks per channel: opens and reads fast in every TDMS tool. Also repairs damaged files."),
)
FILTERS = {"hdf5": "HDF5 files (*.h5 *.hdf5)", "bin": "Raw binary files (*.bin)", "tdms": "TDMS files (*.tdms)"}
_SUFFIXES = (".h5", ".hdf5", ".bin", ".tdms", ".json")


class ConvertDialog(QDialog):
    """Ask what to convert and where. values() gives (fmt, path, selected only, visible range)."""

    def __init__(self, parent, src_path: str, n_all: int, n_selected: int, fmt: str = "hdf5",
                 out_dir: str = "", can_visible: bool = True):
        super().__init__(parent)
        self.setWindowTitle("Convert")
        self._src = src_path
        self._confirmed = ""  # path that the file dialog already confirmed for replacing
        lay = QVBoxLayout(self)
        form = QFormLayout()
        self.fmt_combo = QComboBox()
        for key, text, _info in FORMAT_ITEMS:
            self.fmt_combo.addItem(text, key)
        self.info = QLabel()
        self.info.setWordWrap(True)
        form.addRow("Format:", self.fmt_combo)
        form.addRow("", self.info)

        self.rb_all = QRadioButton(f"All channels ({n_all})")
        self.rb_sel = QRadioButton(f"Selected channels ({n_selected})")
        self._chan_group = QButtonGroup(self)
        for rb in (self.rb_all, self.rb_sel):
            self._chan_group.addButton(rb)
        self.rb_sel.setEnabled(0 < n_selected < n_all)
        (self.rb_sel if 0 < n_selected < n_all else self.rb_all).setChecked(True)
        chans = QHBoxLayout()
        chans.addWidget(self.rb_all)
        chans.addWidget(self.rb_sel)
        chans.addStretch(1)
        form.addRow("Channels:", chans)

        self.rb_whole = QRadioButton("All samples")
        self.rb_visible = QRadioButton("Visible X range of the graph")
        self.rb_visible.setToolTip("Only the samples inside the X range of the graph. The waveform start time "
                                   "moves with the first sample, so the time axis stays correct.")
        self._range_group = QButtonGroup(self)
        for rb in (self.rb_whole, self.rb_visible):
            self._range_group.addButton(rb)
        self.rb_whole.setChecked(True)
        self.rb_visible.setEnabled(can_visible)
        rng = QHBoxLayout()
        rng.addWidget(self.rb_whole)
        rng.addWidget(self.rb_visible)
        rng.addStretch(1)
        form.addRow("Samples:", rng)

        self.path_edit = QLineEdit()
        self.path_edit.setMinimumWidth(460)
        browse = QToolButton()
        browse.setText("...")
        browse.setToolTip("Choose the output file")
        browse.clicked.connect(self._browse)
        row = QHBoxLayout()
        row.addWidget(self.path_edit, 1)
        row.addWidget(browse)
        form.addRow("Output file:", row)
        lay.addLayout(form)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("Convert")
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)

        i = self.fmt_combo.findData(fmt)
        self.fmt_combo.setCurrentIndex(max(0, i))
        name = os.path.basename(convert.default_output(src_path, self.fmt()))
        folder = out_dir if out_dir and os.path.isdir(out_dir) else os.path.dirname(os.path.abspath(src_path))
        self.path_edit.setText(os.path.join(folder, name))
        self._format_changed()
        self.fmt_combo.currentIndexChanged.connect(self._format_changed)

    def fmt(self) -> str:
        return self.fmt_combo.currentData()

    def values(self) -> tuple[str, str, bool, bool]:
        """(format, output path, selected channels only, visible range only)."""
        return self.fmt(), self.path(), self.rb_sel.isChecked(), self.rb_visible.isChecked()

    def path(self) -> str:
        p = os.path.expanduser(self.path_edit.text().strip())
        if p and not os.path.splitext(os.path.basename(p))[1]:
            p += convert.FORMATS[self.fmt()]
        return os.path.abspath(p) if p else ""

    def _format_changed(self, *args) -> None:
        fmt = self.fmt()
        self.info.setText(next(info for key, _t, info in FORMAT_ITEMS if key == fmt))
        p = self.path_edit.text().strip()
        if not p:
            return
        base, ext = os.path.splitext(p)
        if ext.lower() in _SUFFIXES or not ext:
            if base.endswith("_converted"):
                base = base[:-len("_converted")]
            if fmt == "tdms":
                base += "_converted"
            self.path_edit.setText(base + convert.FORMATS[fmt])

    def _browse(self) -> None:
        fmt = self.fmt()
        path, _ = QFileDialog.getSaveFileName(self, "Convert to", self.path() or self._src, FILTERS[fmt])
        if path:
            if not os.path.splitext(os.path.basename(path))[1]:
                path += convert.FORMATS[fmt]
            else:
                self._confirmed = os.path.abspath(path)  # the file dialog asked before replacing it
            self.path_edit.setText(path)

    def _accept(self) -> None:
        fmt, path = self.fmt(), self.path()
        if not path:
            QMessageBox.warning(self, "Convert", "Enter the output file.")
            return
        folder = os.path.dirname(path)
        if not os.path.isdir(folder):
            QMessageBox.warning(self, "Convert", f"The folder does not exist:\n{folder}")
            return
        for s in (self._src, self._src + "_index"):
            if any(convert._same_file(p, s) for p in convert.written_paths(path, fmt)):
                QMessageBox.warning(self, "Convert", "The output would replace the open TDMS file. "
                                                     "Use another file name.")
                return
        exists = [p for p in convert.output_files(path, fmt) if os.path.exists(p) and p != self._confirmed]
        if exists and QMessageBox.question(
                self, "Convert", "Replace the existing file?\n\n" + "\n".join(exists)) != QMessageBox.Yes:
            return
        self.accept()
