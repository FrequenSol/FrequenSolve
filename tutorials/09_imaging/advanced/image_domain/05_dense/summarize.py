"""Replayable pressure sensitivity statistics. Retain every shot and receiver's squared norm."""

import sys
from pathlib import Path

import numpy as np


def summarize(work, dest):
    def read(k):
        return np.load(work / (k + ".npy")).astype(float)

    a = np.load(work / "time.npz")
    sx, rx = a["sx"], a["rx"]
    data = dict(sx=sx, rx=rx, dt=a["dt"], separation=abs(sx[:, None] - rx[None, :]))
    baseline = read("truth")
    echo = baseline - read("direct")

    def keep(k, arr):
        data[k + "_norm2"] = np.sum(arr * arr, axis=0)
        data[k + "_central"] = arr[:, len(sx) // 2, :].astype("f4")

    keep("total", baseline)
    keep("echo", echo)
    for prop in ("vp", "vs"):
        update = read(prop)
        keep("total_" + prop, update - baseline)
        keep("echo_" + prop, update - read(prop + "_direct") - echo)
    np.savez_compressed(dest, **data)


if __name__ == "__main__":
    summarize(Path(sys.argv[1]), Path(sys.argv[2]))
