"""Helper script to attempt solving tasks 1-20."""
import sys
import os
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import onnx
import numpy as np
from solver import core, primitives


BUILD_DIR = pathlib.Path("C:/Users/sarav/Neuoro/build/onnx")


def try_save(n, model, validate=True):
    task = core.load_task(n)
    ok, p, tot, ff = core.try_network_on_task(model, task, include_arc_gen=True)
    print(f"task{n:03d}: ok={ok} {p}/{tot}")
    if ok:
        out_path = BUILD_DIR / f"task{n:03d}.onnx"
        onnx.save(model, str(out_path))
        print(f"   saved to {out_path}")
        return True
    else:
        if isinstance(ff, tuple):
            print(f"   fail: {ff[:2]}")
        return False


def task_015():
    # 2 at (r,c) => 4 at 4 diagonals
    # 1 at (r,c) => 7 at 4 orthogonals
    # preserve input
    def weight_fn(oc, ic, offset):
        dr, dc = offset
        if oc == ic and (dr, dc) == (0, 0):
            return 1.0
        if oc == 4 and ic == 2 and (dr, dc) in [(-1, -1), (-1, 1), (1, -1), (1, 1)]:
            return 1.0
        if oc == 7 and ic == 1 and (dr, dc) in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            return 1.0
        return 0.0

    return primitives.single_layer_conv(weight_fn, 3)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        which = sys.argv[1]
    else:
        which = "15"
    if which == "15":
        try_save(15, task_015())
