"""Extended primitives: rot90, rot270, invert_colors, and compound (color+geom) builders."""
import numpy as np
import onnx

from . import core
from . import primitives


# ---------------------------------------------------------------------------
# New geometric primitives
# ---------------------------------------------------------------------------

def rot90_cw() -> onnx.ModelProto:
    """90° clockwise rotation for full 30×30 grids.

    Derivation: output[r,c] = input[H-1-c, r]
    Achieved by: vflip(H axis) then transpose(HW).
    """
    starts = onnx.numpy_helper.from_array(np.array([29], dtype=np.int64), name="S90")
    ends   = onnx.numpy_helper.from_array(np.array([-31], dtype=np.int64), name="E90")
    axes   = onnx.numpy_helper.from_array(np.array([2], dtype=np.int64), name="A90")
    steps  = onnx.numpy_helper.from_array(np.array([-1], dtype=np.int64), name="P90")
    flip_node  = onnx.helper.make_node("Slice", ["input", "S90", "E90", "A90", "P90"], ["flipped90"])
    trans_node = onnx.helper.make_node("Transpose", ["flipped90"], ["output"], perm=[0, 1, 3, 2])
    return core.make_model([flip_node, trans_node], [starts, ends, axes, steps], name="rot90cw")


def rot90_ccw() -> onnx.ModelProto:
    """90° counter-clockwise rotation for full 30×30 grids.

    Derivation: output[r,c] = input[c, W-1-r]
    Achieved by: hflip(W axis) then transpose(HW).
    """
    starts = onnx.numpy_helper.from_array(np.array([29], dtype=np.int64), name="S270")
    ends   = onnx.numpy_helper.from_array(np.array([-31], dtype=np.int64), name="E270")
    axes   = onnx.numpy_helper.from_array(np.array([3], dtype=np.int64), name="A270")
    steps  = onnx.numpy_helper.from_array(np.array([-1], dtype=np.int64), name="P270")
    flip_node  = onnx.helper.make_node("Slice", ["input", "S270", "E270", "A270", "P270"], ["flipped270"])
    trans_node = onnx.helper.make_node("Transpose", ["flipped270"], ["output"], perm=[0, 1, 3, 2])
    return core.make_model([flip_node, trans_node], [starts, ends, axes, steps], name="rot90ccw")


def invert_colors() -> onnx.ModelProto:
    """Map color C → 9-C (perm=[9,8,7,6,5,4,3,2,1,0])."""
    return primitives.color_swap([9, 8, 7, 6, 5, 4, 3, 2, 1, 0])


# ---------------------------------------------------------------------------
# Compound: color_swap + geometric
# ---------------------------------------------------------------------------

def _color_then_transpose(perm: list[int]) -> onnx.ModelProto:
    """color_swap(perm) followed by transpose_hw."""
    assert len(perm) == core.CHANNELS
    idx = np.array(perm, dtype=np.int64)
    idx_init = onnx.numpy_helper.from_array(idx, name="IDX_CT")
    gather_node = onnx.helper.make_node("Gather", ["input", "IDX_CT"], ["swapped"], axis=1)
    trans_node  = onnx.helper.make_node("Transpose", ["swapped"], ["output"], perm=[0, 1, 3, 2])
    return core.make_model([gather_node, trans_node], [idx_init], name="cs_transpose")


def _color_then_hflip(perm: list[int]) -> onnx.ModelProto:
    """color_swap(perm) followed by hflip (full 30 cols)."""
    assert len(perm) == core.CHANNELS
    idx = np.array(perm, dtype=np.int64)
    idx_init = onnx.numpy_helper.from_array(idx, name="IDX_CH")
    S = onnx.numpy_helper.from_array(np.array([29], dtype=np.int64), name="SCH")
    E = onnx.numpy_helper.from_array(np.array([-31], dtype=np.int64), name="ECH")
    A = onnx.numpy_helper.from_array(np.array([3], dtype=np.int64), name="ACH")
    P = onnx.numpy_helper.from_array(np.array([-1], dtype=np.int64), name="PCH")
    gather_node = onnx.helper.make_node("Gather", ["input", "IDX_CH"], ["swapped"], axis=1)
    flip_node   = onnx.helper.make_node("Slice", ["swapped", "SCH", "ECH", "ACH", "PCH"], ["output"])
    return core.make_model([gather_node, flip_node], [idx_init, S, E, A, P], name="cs_hflip")


def _color_then_vflip(perm: list[int]) -> onnx.ModelProto:
    """color_swap(perm) followed by vflip (full 30 rows)."""
    assert len(perm) == core.CHANNELS
    idx = np.array(perm, dtype=np.int64)
    idx_init = onnx.numpy_helper.from_array(idx, name="IDX_CV")
    S = onnx.numpy_helper.from_array(np.array([29], dtype=np.int64), name="SCV")
    E = onnx.numpy_helper.from_array(np.array([-31], dtype=np.int64), name="ECV")
    A = onnx.numpy_helper.from_array(np.array([2], dtype=np.int64), name="ACV")
    P = onnx.numpy_helper.from_array(np.array([-1], dtype=np.int64), name="PCV")
    gather_node = onnx.helper.make_node("Gather", ["input", "IDX_CV"], ["swapped"], axis=1)
    flip_node   = onnx.helper.make_node("Slice", ["swapped", "SCV", "ECV", "ACV", "PCV"], ["output"])
    return core.make_model([gather_node, flip_node], [idx_init, S, E, A, P], name="cs_vflip")


def _color_then_rot180(perm: list[int]) -> onnx.ModelProto:
    """color_swap(perm) followed by rot180 (full 30×30)."""
    assert len(perm) == core.CHANNELS
    idx = np.array(perm, dtype=np.int64)
    idx_init = onnx.numpy_helper.from_array(idx, name="IDX_CR")
    S = onnx.numpy_helper.from_array(np.array([29, 29], dtype=np.int64), name="SCR")
    E = onnx.numpy_helper.from_array(np.array([-31, -31], dtype=np.int64), name="ECR")
    A = onnx.numpy_helper.from_array(np.array([2, 3], dtype=np.int64), name="ACR")
    P = onnx.numpy_helper.from_array(np.array([-1, -1], dtype=np.int64), name="PCR")
    gather_node = onnx.helper.make_node("Gather", ["input", "IDX_CR"], ["swapped"], axis=1)
    flip_node   = onnx.helper.make_node("Slice", ["swapped", "SCR", "ECR", "ACR", "PCR"], ["output"])
    return core.make_model([gather_node, flip_node], [idx_init, S, E, A, P], name="cs_rot180")


# ---------------------------------------------------------------------------
# Helper: generate all candidate models for a brute-force sweep
# ---------------------------------------------------------------------------

def all_candidates():
    """Yield (name, model) for all expanded primitive candidates."""
    # New geometric
    yield "rot90_cw",  rot90_cw()
    yield "rot90_ccw", rot90_ccw()
    yield "invert_colors", invert_colors()

    # All 45 single-pair color swaps + compound with each geometric transform
    geom_fns = [
        ("transpose", _color_then_transpose),
        ("hflip",     _color_then_hflip),
        ("vflip",     _color_then_vflip),
        ("rot180",    _color_then_rot180),
    ]
    # Common color remaps
    color_perms = []
    # All C(10,2) = 45 single-pair swaps
    for i in range(core.CHANNELS):
        for j in range(i + 1, core.CHANNELS):
            perm = list(range(core.CHANNELS))
            perm[i], perm[j] = perm[j], perm[i]
            color_perms.append(perm)
    # Invert + shift variants
    color_perms.append([9, 8, 7, 6, 5, 4, 3, 2, 1, 0])           # full invert
    color_perms.append([1, 2, 3, 4, 5, 6, 7, 8, 9, 0])           # shift +1 mod10
    color_perms.append([9, 0, 1, 2, 3, 4, 5, 6, 7, 8])           # shift -1 mod10

    for perm in color_perms:
        for geom_name, geom_fn in geom_fns:
            perm_str = "".join(str(p) for p in perm)
            try:
                model = geom_fn(perm)
                yield f"cs{perm_str}_{geom_name}", model
            except Exception:
                pass
