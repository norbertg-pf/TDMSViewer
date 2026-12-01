"""Exact absolute time origin (no Qt): whole Unix seconds + fraction.

The reader (tdmsfile) and the converter use it without a display;
xaxis re-exports it for the GUI.
"""

from __future__ import annotations

import datetime as _dt
import math

import numpy as np


class TimeRef:
    """Absolute time origin: whole Unix seconds + fraction (exact to 1 ns).

    A float of Unix seconds has only ~0.2 us resolution; this keeps the
    fraction separate so that labels stay exact at us zoom.
    """

    __slots__ = ("sec", "frac")

    def __init__(self, sec: int, frac: float = 0.0):
        w = math.floor(frac)
        self.sec = int(sec) + int(w)
        self.frac = float(frac - w)

    @classmethod
    def of(cls, value):
        """TimeRef from a TimeRef, a float of Unix seconds, or None."""
        if value is None or isinstance(value, TimeRef):
            return value
        f = float(value)
        w = math.floor(f)
        return cls(int(w), f - w)

    @classmethod
    def from_datetime64(cls, t: np.datetime64):
        ns = int(np.datetime64(t, "ns").astype(np.int64))
        s, r = divmod(ns, 1_000_000_000)
        return cls(s, r / 1e9)

    def __float__(self) -> float:
        return self.sec + self.frac

    def split(self, v: float) -> tuple[int, float]:
        """(whole Unix seconds, fraction in [0, 1)) of the time t_ref + v."""
        f = self.frac + v
        w = math.floor(f)
        return self.sec + int(w), f - w

    def label(self, v: float, decimals: int, fmt: str = "%H:%M:%S") -> str:
        """Local time text of t_ref + v, rounded to `decimals` digits."""
        sec, frac = self.split(v)
        scale = 10 ** decimals
        units = round(frac * scale)
        if units >= scale:  # rounding carries into the seconds
            sec += 1
            units -= scale
        t = _dt.datetime.fromtimestamp(sec)
        return t.strftime(fmt) + (f".{units:0{decimals}d}" if decimals else "")
