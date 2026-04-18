"""Content-aware primitives: geometric transforms that work for any-sized content
at the top-left of a 30x30 canvas.

All models use Slice+Pad (opset 10) — no float params, cost ≈ 35,500 → ~14.52 pts.

Supported transforms:
  hflip, vflip, rot180, transpose, rot90_cw, rot90_ccw
  + compound (color_swap + any of the above)
"""
import numpy as np
import onnx
from onnx import numpy_helper, helper

from . import core

_FULL = core.HEIGHT  # 30


def detect_sizes(task: dict):
    """Return (in_H, in_W, out_H, out_W) if consistent across ALL examples, else None."""
    examples = (list(task.get("train", []))
                + list(task.get("test", []))
                + list(task.get("arc-gen", [])))
    in_sizes, out_sizes = set(), set()
    for e in examples:
        inp, out = e["input"], e["output"]
        ih = len(inp)
        iw = max(len(r) for r in inp) if inp else 0
        oh = len(out)
        ow = max(len(r) for r in out) if out else 0
        in_sizes.add((ih, iw))
        out_sizes.add((oh, ow))
    if len(in_sizes) == 1 and len(out_sizes) == 1:
        ih, iw = next(iter(in_sizes))
        oh, ow = next(iter(out_sizes))
        return ih, iw, oh, ow
    return None


def _crop_nodes(H: int, W: int, in_name: str, out_name: str, pfx: str):
    """Slice [1,10,30,30] → [1,10,H,W]."""
    cs = numpy_helper.from_array(np.array([0, 0], dtype=np.int64), f"{pfx}_cs")
    ce = numpy_helper.from_array(np.array([H, W], dtype=np.int64), f"{pfx}_ce")
    ca = numpy_helper.from_array(np.array([2, 3], dtype=np.int64), f"{pfx}_ca")
    cp = numpy_helper.from_array(np.array([1, 1], dtype=np.int64), f"{pfx}_cp")
    nd = helper.make_node("Slice",
                          [in_name, f"{pfx}_cs", f"{pfx}_ce", f"{pfx}_ca", f"{pfx}_cp"],
                          [out_name])
    return [nd], [cs, ce, ca, cp]


def _pad_nodes(out_H: int, out_W: int, in_name: str, out_name: str):
    """Pad [1,10,out_H,out_W] → [1,10,30,30] with zeros."""
    nd = helper.make_node("Pad", [in_name], [out_name],
                          pads=[0, 0, 0, 0, 0, 0, _FULL - out_H, _FULL - out_W])
    return [nd], []


def _flip_axis_nodes(dim: int, axis: int,
                     in_name: str, out_name: str, pfx: str):
    """Reverse `dim` elements along `axis` of a cropped tensor."""
    fs = numpy_helper.from_array(np.array([dim - 1], dtype=np.int64), f"{pfx}_fs")
    fe = numpy_helper.from_array(np.array([-dim - 1], dtype=np.int64), f"{pfx}_fe")
    fa = numpy_helper.from_array(np.array([axis], dtype=np.int64), f"{pfx}_fa")
    fp = numpy_helper.from_array(np.array([-1], dtype=np.int64), f"{pfx}_fp")
    nd = helper.make_node("Slice",
                          [in_name, f"{pfx}_fs", f"{pfx}_fe", f"{pfx}_fa", f"{pfx}_fp"],
                          [out_name])
    return [nd], [fs, fe, fa, fp]


def _color_swap_gather(perm: list, in_name: str, out_name: str, pfx: str):
    """Gather channel permutation."""
    idx = numpy_helper.from_array(np.array(perm, dtype=np.int64), f"{pfx}_idx")
    nd = helper.make_node("Gather", [in_name, f"{pfx}_idx"], [out_name], axis=1)
    return [nd], [idx]


# ---------------------------------------------------------------------------
# Pure content-aware geometric transforms
# ---------------------------------------------------------------------------

def content_hflip(H: int, W: int) -> onnx.ModelProto:
    nodes, inits = [], []
    n1, n2 = _crop_nodes(H, W, "input", "cropped", "ch")
    nodes += n1; inits += n2
    n1, n2 = _flip_axis_nodes(W, 3, "cropped", "flipped", "fh")
    nodes += n1; inits += n2
    n1, n2 = _pad_nodes(H, W, "flipped", "output")
    nodes += n1; inits += n2
    return core.make_model(nodes, inits, name="ca_hflip")


def content_vflip(H: int, W: int) -> onnx.ModelProto:
    nodes, inits = [], []
    n1, n2 = _crop_nodes(H, W, "input", "cropped", "cv")
    nodes += n1; inits += n2
    n1, n2 = _flip_axis_nodes(H, 2, "cropped", "flipped", "fv")
    nodes += n1; inits += n2
    n1, n2 = _pad_nodes(H, W, "flipped", "output")
    nodes += n1; inits += n2
    return core.make_model(nodes, inits, name="ca_vflip")


def content_rot180(H: int, W: int) -> onnx.ModelProto:
    nodes, inits = [], []
    n1, n2 = _crop_nodes(H, W, "input", "cropped", "cr")
    nodes += n1; inits += n2
    n1, n2 = _flip_axis_nodes(H, 2, "cropped", "flipped_h", "rh")
    nodes += n1; inits += n2
    n1, n2 = _flip_axis_nodes(W, 3, "flipped_h", "flipped_hw", "rw")
    nodes += n1; inits += n2
    n1, n2 = _pad_nodes(H, W, "flipped_hw", "output")
    nodes += n1; inits += n2
    return core.make_model(nodes, inits, name="ca_rot180")


def content_transpose(H: int, W: int) -> onnx.ModelProto:
    """Transpose H×W → W×H."""
    nodes, inits = [], []
    n1, n2 = _crop_nodes(H, W, "input", "cropped", "ct")
    nodes += n1; inits += n2
    nd = helper.make_node("Transpose", ["cropped"], ["transposed"], perm=[0, 1, 3, 2])
    nodes.append(nd)
    n1, n2 = _pad_nodes(W, H, "transposed", "output")  # note W,H swapped
    nodes += n1; inits += n2
    return core.make_model(nodes, inits, name="ca_trans")


def content_rot90_cw(H: int, W: int) -> onnx.ModelProto:
    """90° CW: H×W → W×H.  out[r,c] = in[H-1-c, r]  = vflip then transpose."""
    nodes, inits = [], []
    n1, n2 = _crop_nodes(H, W, "input", "cropped", "c90")
    nodes += n1; inits += n2
    n1, n2 = _flip_axis_nodes(H, 2, "cropped", "vflipped", "v90")
    nodes += n1; inits += n2
    nd = helper.make_node("Transpose", ["vflipped"], ["rotated"], perm=[0, 1, 3, 2])
    nodes.append(nd)
    n1, n2 = _pad_nodes(W, H, "rotated", "output")
    nodes += n1; inits += n2
    return core.make_model(nodes, inits, name="ca_rot90cw")


def content_rot90_ccw(H: int, W: int) -> onnx.ModelProto:
    """90° CCW: H×W → W×H.  out[r,c] = in[c, W-1-r] = hflip then transpose."""
    nodes, inits = [], []
    n1, n2 = _crop_nodes(H, W, "input", "cropped", "c270")
    nodes += n1; inits += n2
    n1, n2 = _flip_axis_nodes(W, 3, "cropped", "hflipped", "h270")
    nodes += n1; inits += n2
    nd = helper.make_node("Transpose", ["hflipped"], ["rotated"], perm=[0, 1, 3, 2])
    nodes.append(nd)
    n1, n2 = _pad_nodes(W, H, "rotated", "output")
    nodes += n1; inits += n2
    return core.make_model(nodes, inits, name="ca_rot90ccw")


# ---------------------------------------------------------------------------
# Compound: color_swap then content-aware geom
# ---------------------------------------------------------------------------

def _compound(perm: list, geom_fn, H: int, W: int, name: str) -> onnx.ModelProto:
    nodes, inits = [], []
    n1, n2 = _color_swap_gather(perm, "input", "swapped", "csg")
    nodes += n1; inits += n2
    # Now apply geom using 'swapped' as the input
    # Rebuild the geom fn manually
    geom_model = geom_fn(H, W)
    # Patch: replace first node's input from "input" to "swapped"
    geom_nodes  = list(geom_model.graph.node)
    geom_inits  = list(geom_model.graph.initializer)
    first_inputs = list(geom_nodes[0].input)
    first_inputs[0] = "swapped"
    # Rebuild first node with patched input
    new_first = helper.make_node(geom_nodes[0].op_type,
                                 first_inputs,
                                 list(geom_nodes[0].output),
                                 **{a.name: onnx.helper.get_attribute_value(a)
                                    for a in geom_nodes[0].attribute})
    nodes.append(new_first)
    nodes += geom_nodes[1:]
    inits += geom_inits
    return core.make_model(nodes, inits, name=name)


# ---------------------------------------------------------------------------
# Generate all candidates for a given task size
# ---------------------------------------------------------------------------

def all_content_candidates(in_H: int, in_W: int, out_H: int, out_W: int):
    """Yield (name, model) for all content-aware candidates."""
    same_size = (in_H == out_H and in_W == out_W)
    flip_size  = (in_H == out_W and in_W == out_H)  # transpose/rot90

    # Pure geometric same-size
    if same_size:
        try: yield "ca_hflip",  content_hflip(in_H, in_W)
        except Exception: pass
        try: yield "ca_vflip",  content_vflip(in_H, in_W)
        except Exception: pass
        try: yield "ca_rot180", content_rot180(in_H, in_W)
        except Exception: pass

    # Transpose / rot90 (in_H×in_W → out_W×out_H)
    if flip_size and in_H != in_W:  # skip square (ambiguous same-size vs flip-size)
        try: yield "ca_trans",    content_transpose(in_H, in_W)
        except Exception: pass
        try: yield "ca_rot90cw",  content_rot90_cw(in_H, in_W)
        except Exception: pass
        try: yield "ca_rot90ccw", content_rot90_ccw(in_H, in_W)
        except Exception: pass

    # Square: try all 6 geoms
    if same_size and in_H == in_W:
        try: yield "ca_trans",    content_transpose(in_H, in_W)
        except Exception: pass
        try: yield "ca_rot90cw",  content_rot90_cw(in_H, in_W)
        except Exception: pass
        try: yield "ca_rot90ccw", content_rot90_ccw(in_H, in_W)
        except Exception: pass

    # Color swaps × geometric transforms
    geom_fns = []
    if same_size:
        geom_fns += [
            ("hflip",  content_hflip),
            ("vflip",  content_vflip),
            ("rot180", content_rot180),
        ]
    if flip_size or (same_size and in_H == in_W):
        geom_fns += [
            ("trans",    content_transpose),
            ("rot90cw",  content_rot90_cw),
            ("rot90ccw", content_rot90_ccw),
        ]

    # All 45 single-pair swaps + invert + shift variants
    color_perms = []
    for i in range(core.CHANNELS):
        for j in range(i + 1, core.CHANNELS):
            perm = list(range(core.CHANNELS))
            perm[i], perm[j] = perm[j], perm[i]
            color_perms.append(perm)
    color_perms.append([9, 8, 7, 6, 5, 4, 3, 2, 1, 0])
    color_perms.append([1, 2, 3, 4, 5, 6, 7, 8, 9, 0])
    color_perms.append([9, 0, 1, 2, 3, 4, 5, 6, 7, 8])

    for perm in color_perms:
        for geom_name, geom_fn in geom_fns:
            pstr = "".join(str(p) for p in perm)
            try:
                yield f"ca_cs{pstr}_{geom_name}", _compound(perm, geom_fn, in_H, in_W, f"ca_cs_{geom_name}")
            except Exception:
                pass
