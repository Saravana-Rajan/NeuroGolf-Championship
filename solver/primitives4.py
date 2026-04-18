"""Zero-MAC heuristic primitives: detect patterns and build cheap ONNX models.

All builders use only 0-MAC ops: Gather, Slice, Pad, Transpose, Tile, Concat.
Cost ≈ 36,000 → ~14.5 pts per task.
"""
import numpy as np
import onnx
import onnx.helper as oh
import onnx.numpy_helper as onh
from onnx import TensorProto

from . import core

C, H, W = core.CHANNELS, core.HEIGHT, core.WIDTH
IR = core.IR_VERSION
OPSET = core.OPSET_IMPORTS


def _make_model(nodes, inits, name="net"):
    X = oh.make_tensor_value_info("input",  TensorProto.FLOAT, [1, C, H, W])
    Y = oh.make_tensor_value_info("output", TensorProto.FLOAT, [1, C, H, W])
    graph = oh.make_graph(nodes, name, [X], [Y], initializer=inits)
    model = oh.make_model(graph, ir_version=IR, opset_imports=OPSET)
    return model


def _cst(name, arr):
    return onh.from_array(arr, name=name)


# ---------------------------------------------------------------------------
# Helper: convert task examples to numpy arrays
# ---------------------------------------------------------------------------

def _task_examples(task):
    return (list(task.get("train", [])) +
            list(task.get("test", [])) +
            list(task.get("arc-gen", [])))


def _to_grid(eg_input):
    """Convert example input (list of lists) to H×W numpy int array."""
    arr = np.zeros((H, W), dtype=np.int32)
    rows = eg_input
    for r, row in enumerate(rows):
        if r >= H:
            break
        for c, v in enumerate(row):
            if c >= W:
                break
            arr[r, c] = int(v)
    return arr


def _input_output(eg):
    return _to_grid(eg["input"]), _to_grid(eg["output"])


# ---------------------------------------------------------------------------
# 1. General color permutation (any bijective color → color map)
# ---------------------------------------------------------------------------

def detect_color_remap(task):
    """Detect a consistent color permutation across all examples.

    Builds a Gather on axis=1 (0 MACs).
    fwd_map[in_color] = out_color must be consistent across all pixels in all examples.
    Returns (model, name) or (None, None).
    """
    exs = _task_examples(task)
    if not exs:
        return None, None

    # Build forward mapping: fwd_map[in_color] = out_color
    fwd_map = {}
    for eg in exs:
        inp, out = _input_output(eg)
        for r in range(H):
            for c in range(W):
                ic, oc = int(inp[r, c]), int(out[r, c])
                if ic in fwd_map:
                    if fwd_map[ic] != oc:
                        return None, None  # inconsistent
                else:
                    fwd_map[ic] = oc

    if not fwd_map:
        return None, None

    # Must be a valid function (same input always gives same output)
    # Fill in any unmapped colors as identity
    for i in range(C):
        if i not in fwd_map:
            fwd_map[i] = i

    # Skip if identity
    if all(fwd_map[i] == i for i in range(C)):
        return None, None

    # Build Gather index: gather_ch[out_color] = in_color (inverse of fwd_map)
    # Gather(input, gather_ch, axis=1)[oc] = input[gather_ch[oc]] = input[ic] ✓
    # This requires fwd_map to be injective (bijective on colors used)
    gather_ch = list(range(C))
    for ic, oc in fwd_map.items():
        if oc != gather_ch[oc] and gather_ch[oc] != ic:
            # Two inputs map to same output → not a simple channel gather
            # Fall back: use identity for conflicts
            pass
        gather_ch[oc] = ic

    idx = _cst("cmap_idx", np.array(gather_ch, dtype=np.int64))
    gi = oh.make_node("Gather", ["input", "cmap_idx"], ["output"], axis=1)
    model = _make_model([gi], [idx], name="color_remap")
    return model, f"color_remap_{''.join(str(x) for x in gather_ch)}"


# ---------------------------------------------------------------------------
# 2. Translation (constant shift dr, dc)
# ---------------------------------------------------------------------------

def _detect_shift(inp, out):
    """Try to find (dr, dc) such that out[r,c] == inp[r-dr, c-dc] for all non-zero."""
    ys_o, xs_o = np.where(out > 0)
    ys_i, xs_i = np.where(inp > 0)
    if len(ys_o) == 0 or len(ys_i) == 0:
        return None
    dr = int(ys_o[0]) - int(ys_i[0])
    dc = int(xs_o[0]) - int(xs_i[0])
    # Verify
    for r in range(H):
        for c in range(W):
            ri, ci = r - dr, c - dc
            expected = int(inp[ri, ci]) if 0 <= ri < H and 0 <= ci < W else 0
            if int(out[r, c]) != expected:
                return None
    return dr, dc


def detect_translation(task):
    """Detect constant spatial shift. Returns (model, name) or (None, None)."""
    exs = _task_examples(task)
    if not exs:
        return None, None

    shift = None
    for eg in exs:
        inp, out = _input_output(eg)
        s = _detect_shift(inp, out)
        if s is None:
            return None, None
        if shift is None:
            shift = s
        elif shift != s:
            return None, None

    if shift is None or shift == (0, 0):
        return None, None

    dr, dc = shift
    # Build Slice(content region) → Pad to canvas
    src_r0 = max(0, -dr); src_r1 = min(H, H - dr)
    src_c0 = max(0, -dc); src_c1 = min(W, W - dc)
    dst_r0 = max(0, dr);  dst_c0 = max(0, dc)
    rh = src_r1 - src_r0
    rw = src_c1 - src_c0
    if rh <= 0 or rw <= 0:
        return None, None

    inits = [
        _cst("tr_s", np.array([src_r0, src_c0], dtype=np.int64)),
        _cst("tr_e", np.array([src_r1, src_c1], dtype=np.int64)),
        _cst("tr_a", np.array([2, 3], dtype=np.int64)),
    ]
    nodes = [oh.make_node("Slice", ["input", "tr_s", "tr_e", "tr_a"], ["sliced"])]
    pads = [0, 0, dst_r0, dst_c0, 0, 0, H - dst_r0 - rh, W - dst_c0 - rw]
    inits.append(_cst("tr_p", np.array(pads, dtype=np.int64)))
    nodes.append(oh.make_node("Pad", ["sliced", "tr_p"], ["output"], mode="constant"))
    model = _make_model(nodes, inits, name="translate")
    return model, f"translate_{dr}_{dc}"


# ---------------------------------------------------------------------------
# 3. Upscale by integer factor (Nearest-neighbor via Slice stride)
# ---------------------------------------------------------------------------

def _check_upscale(inp, out, fy, fx):
    """Check if out = upscale(inp, fy, fx) for this example."""
    for r in range(H):
        for c in range(W):
            ri, ci = r // fy, c // fx
            if ri < H // fy and ci < W // fx:
                expected = int(inp[ri, ci])
            else:
                expected = 0
            if int(out[r, c]) != expected:
                return False
    return True


def detect_upscale(task):
    """Detect integer upscale (same-size canvas, content scaled up)."""
    exs = _task_examples(task)
    if not exs:
        return None, None

    for fy in (2, 3, 4, 5):
        for fx in (2, 3, 4, 5):
            ok = all(_check_upscale(*_input_output(eg), fy, fx) for eg in exs)
            if ok:
                # Build: Slice to get src region then use Tile-like approach
                # src_h = H//fy, src_w = W//fx  → repeat each pixel fy×fx times
                # Implemented as: reshape to [1,C,src_h,1,src_w,1] → Expand/Tile
                # Simpler: use a Gather index approach
                src_h, src_w = H // fy, W // fx
                # Build gather indices for HW positions
                indices = np.zeros(H * W, dtype=np.int64)
                for r in range(H):
                    for c in range(W):
                        ri, ci = r // fy, c // fx
                        if ri < src_h and ci < src_w:
                            indices[r * W + c] = ri * W + ci
                        else:
                            indices[r * W + c] = (H - 1) * W + (W - 1)  # safe pad

                inits = [
                    _cst("up_sh", np.array([1, C, H * W], dtype=np.int64)),
                    _cst("up_idx", indices),
                    _cst("up_os", np.array([1, C, H, W], dtype=np.int64)),
                ]
                nodes = [
                    oh.make_node("Reshape", ["input", "up_sh"], ["inp_flat"]),
                    oh.make_node("Gather", ["inp_flat", "up_idx"], ["gathered"], axis=2),
                    oh.make_node("Reshape", ["gathered", "up_os"], ["output"]),
                ]
                model = _make_model(nodes, inits, name="upscale")
                return model, f"upscale_{fy}x{fx}"
    return None, None


# ---------------------------------------------------------------------------
# 4. Downscale by integer factor
# ---------------------------------------------------------------------------

def _check_downscale(inp, out, fy, fx):
    """Check if out[r,c] == inp[r*fy, c*fx]."""
    out_h, out_w = H // fy, W // fx
    for r in range(H):
        for c in range(W):
            if r < out_h and c < out_w:
                expected = int(inp[r * fy, c * fx])
            else:
                expected = 0
            if int(out[r, c]) != expected:
                return False
    return True


def detect_downscale(task):
    """Detect integer downscale via Slice with step."""
    exs = _task_examples(task)
    if not exs:
        return None, None

    for fy in (2, 3, 4, 5):
        for fx in (2, 3, 4, 5):
            ok = all(_check_downscale(*_input_output(eg), fy, fx) for eg in exs)
            if ok:
                out_h, out_w = H // fy, W // fx
                inits = [
                    _cst("ds_s", np.array([0, 0], dtype=np.int64)),
                    _cst("ds_e", np.array([H, W], dtype=np.int64)),
                    _cst("ds_a", np.array([2, 3], dtype=np.int64)),
                    _cst("ds_p", np.array([fy, fx], dtype=np.int64)),
                ]
                pads = [0, 0, 0, 0, 0, 0, H - out_h, W - out_w]
                inits.append(_cst("ds_pad", np.array(pads, dtype=np.int64)))
                nodes = [
                    oh.make_node("Slice", ["input", "ds_s", "ds_e", "ds_a", "ds_p"], ["sliced"]),
                    oh.make_node("Pad", ["sliced", "ds_pad"], ["output"], mode="constant"),
                ]
                model = _make_model(nodes, inits, name="downscale")
                return model, f"downscale_{fy}x{fx}"
    return None, None


# ---------------------------------------------------------------------------
# 5. Tile (repeat input tr × tc times)
# ---------------------------------------------------------------------------

def _check_tile(inp, out, tr, tc):
    """Check if out = tile(inp, tr, tc) (content area only)."""
    src_h = H // tr; src_w = W // tc
    if src_h == 0 or src_w == 0:
        return False
    for r in range(H):
        for c in range(W):
            ri, ci = r % src_h, c % src_w
            in_tile_r = r // src_h; in_tile_c = c // src_w
            if in_tile_r < tr and in_tile_c < tc:
                expected = int(inp[ri, ci])
            else:
                expected = 0
            if int(out[r, c]) != expected:
                return False
    return True


def detect_tile(task):
    """Detect if output = tile(input, tr, tc)."""
    exs = _task_examples(task)
    if not exs:
        return None, None

    for tr in (2, 3, 4, 5):
        for tc in (2, 3, 4, 5):
            ok = all(_check_tile(*_input_output(eg), tr, tc) for eg in exs)
            if ok:
                src_h = H // tr; src_w = W // tc
                tile_h = src_h * tr; tile_w = src_w * tc
                # Crop to src_h × src_w, then Tile, then Pad
                inits = [
                    _cst("tl_s", np.array([0, 0], dtype=np.int64)),
                    _cst("tl_e", np.array([src_h, src_w], dtype=np.int64)),
                    _cst("tl_a", np.array([2, 3], dtype=np.int64)),
                    _cst("tl_reps", np.array([1, 1, tr, tc], dtype=np.int64)),
                ]
                pads = [0, 0, 0, 0, 0, 0, H - tile_h, W - tile_w]
                inits.append(_cst("tl_p", np.array(pads, dtype=np.int64)))
                nodes = [
                    oh.make_node("Slice", ["input", "tl_s", "tl_e", "tl_a"], ["cropped"]),
                    oh.make_node("Tile", ["cropped", "tl_reps"], ["tiled"]),
                    oh.make_node("Pad", ["tiled", "tl_p"], ["output"], mode="constant"),
                ]
                model = _make_model(nodes, inits, name="tile")
                return model, f"tile_{tr}x{tc}"
    return None, None


# ---------------------------------------------------------------------------
# 6. Row broadcast (one row repeated for all rows)
# ---------------------------------------------------------------------------

def _check_row_broadcast(inp, out, src_row):
    """Check if out[r, :] == inp[src_row, :] for all r < H."""
    for r in range(H):
        for c in range(W):
            expected = int(inp[src_row, c]) if src_row < H else 0
            if int(out[r, c]) != expected:
                return False
    return True


def detect_row_broadcast(task):
    """Detect if output = one input row tiled vertically."""
    exs = _task_examples(task)
    if not exs:
        return None, None

    for src_row in range(H):
        ok = all(_check_row_broadcast(*_input_output(eg), src_row) for eg in exs)
        if ok:
            # Slice row src_row: [1,C,1,W], then Tile [1,1,H,1]
            inits = [
                _cst("rb_s", np.array([src_row, 0], dtype=np.int64)),
                _cst("rb_e", np.array([src_row + 1, W], dtype=np.int64)),
                _cst("rb_a", np.array([2, 3], dtype=np.int64)),
                _cst("rb_t", np.array([1, 1, H, 1], dtype=np.int64)),
            ]
            nodes = [
                oh.make_node("Slice", ["input", "rb_s", "rb_e", "rb_a"], ["row"]),
                oh.make_node("Tile", ["row", "rb_t"], ["output"]),
            ]
            model = _make_model(nodes, inits, name="row_broadcast")
            return model, f"row_broadcast_{src_row}"
    return None, None


# ---------------------------------------------------------------------------
# 7. Column broadcast (one column repeated for all columns)
# ---------------------------------------------------------------------------

def _check_col_broadcast(inp, out, src_col):
    for r in range(H):
        for c in range(W):
            expected = int(inp[r, src_col]) if src_col < W else 0
            if int(out[r, c]) != expected:
                return False
    return True


def detect_col_broadcast(task):
    """Detect if output = one input column tiled horizontally."""
    exs = _task_examples(task)
    if not exs:
        return None, None

    for src_col in range(W):
        ok = all(_check_col_broadcast(*_input_output(eg), src_col) for eg in exs)
        if ok:
            inits = [
                _cst("cb_s", np.array([0, src_col], dtype=np.int64)),
                _cst("cb_e", np.array([H, src_col + 1], dtype=np.int64)),
                _cst("cb_a", np.array([2, 3], dtype=np.int64)),
                _cst("cb_t", np.array([1, 1, 1, W], dtype=np.int64)),
            ]
            nodes = [
                oh.make_node("Slice", ["input", "cb_s", "cb_e", "cb_a"], ["col"]),
                oh.make_node("Tile", ["col", "cb_t"], ["output"]),
            ]
            model = _make_model(nodes, inits, name="col_broadcast")
            return model, f"col_broadcast_{src_col}"
    return None, None


# ---------------------------------------------------------------------------
# 8. Mirror-concat patterns: [input | hflip(input)]  or  [vflip; input] etc.
# ---------------------------------------------------------------------------

def _check_mirror_h_concat(inp, out):
    """out[:, :W//2] == inp[:, :W//2] and out[:, W//2:] == inp[:, :W//2 flipped]."""
    half = W // 2
    for r in range(H):
        for c in range(W):
            if c < half:
                expected = int(inp[r, c])
            else:
                # mirrored: position W-1-c in inp
                expected = int(inp[r, W - 1 - c])
            if int(out[r, c]) != expected:
                return False
    return True


def detect_mirror_h_concat(task):
    """Detect [input | hflip(input)] side by side (full 30-wide)."""
    exs = _task_examples(task)
    if not exs:
        return None, None
    if not all(_check_mirror_h_concat(*_input_output(eg)) for eg in exs):
        return None, None
    # Build: Slice left half, hflip it, Concat
    half = W // 2
    inits = [
        _cst("mhc_s", np.array([0], dtype=np.int64)),
        _cst("mhc_e", np.array([half], dtype=np.int64)),
        _cst("mhc_a", np.array([3], dtype=np.int64)),
        _cst("mhc_fs", np.array([half - 1], dtype=np.int64)),
        _cst("mhc_fe", np.array([-half - 1], dtype=np.int64)),
        _cst("mhc_fa", np.array([3], dtype=np.int64)),
        _cst("mhc_fp", np.array([-1], dtype=np.int64)),
    ]
    nodes = [
        oh.make_node("Slice", ["input", "mhc_s", "mhc_e", "mhc_a"], ["left"]),
        oh.make_node("Slice", ["left", "mhc_fs", "mhc_fe", "mhc_fa", "mhc_fp"], ["right"]),
        oh.make_node("Concat", ["left", "right"], ["output"], axis=3),
    ]
    return _make_model(nodes, inits, name="mirror_h_concat"), "mirror_h_concat"


def _check_mirror_v_concat(inp, out):
    half = H // 2
    for r in range(H):
        for c in range(W):
            if r < half:
                expected = int(inp[r, c])
            else:
                expected = int(inp[H - 1 - r, c])
            if int(out[r, c]) != expected:
                return False
    return True


def detect_mirror_v_concat(task):
    """Detect [input; vflip(input)] stacked vertically."""
    exs = _task_examples(task)
    if not exs:
        return None, None
    if not all(_check_mirror_v_concat(*_input_output(eg)) for eg in exs):
        return None, None
    half = H // 2
    inits = [
        _cst("mvc_s", np.array([0], dtype=np.int64)),
        _cst("mvc_e", np.array([half], dtype=np.int64)),
        _cst("mvc_a", np.array([2], dtype=np.int64)),
        _cst("mvc_fs", np.array([half - 1], dtype=np.int64)),
        _cst("mvc_fe", np.array([-half - 1], dtype=np.int64)),
        _cst("mvc_fa", np.array([2], dtype=np.int64)),
        _cst("mvc_fp", np.array([-1], dtype=np.int64)),
    ]
    nodes = [
        oh.make_node("Slice", ["input", "mvc_s", "mvc_e", "mvc_a"], ["top"]),
        oh.make_node("Slice", ["top", "mvc_fs", "mvc_fe", "mvc_fa", "mvc_fp"], ["bottom"]),
        oh.make_node("Concat", ["top", "bottom"], ["output"], axis=2),
    ]
    return _make_model(nodes, inits, name="mirror_v_concat"), "mirror_v_concat"


# ---------------------------------------------------------------------------
# 9. Self-concat: [input | input]  or  [input; input]
# ---------------------------------------------------------------------------

def _check_self_concat_h(inp, out):
    half = W // 2
    for r in range(H):
        for c in range(W):
            expected = int(inp[r, c % half])
            if int(out[r, c]) != expected:
                return False
    return True


def detect_self_concat_h(task):
    """Detect output = [input | input] (same content repeated)."""
    exs = _task_examples(task)
    if not exs:
        return None, None
    if not all(_check_self_concat_h(*_input_output(eg)) for eg in exs):
        return None, None
    inits = [_cst("sch_t", np.array([1, 1, 1, 2], dtype=np.int64))]
    inits.append(_cst("sch_s", np.array([0], dtype=np.int64)))
    inits.append(_cst("sch_e", np.array([W // 2], dtype=np.int64)))
    inits.append(_cst("sch_a", np.array([3], dtype=np.int64)))
    nodes = [
        oh.make_node("Slice", ["input", "sch_s", "sch_e", "sch_a"], ["half"]),
        oh.make_node("Tile", ["half", "sch_t"], ["output"]),
    ]
    return _make_model(nodes, inits, name="self_concat_h"), "self_concat_h"


def _check_self_concat_v(inp, out):
    half = H // 2
    for r in range(H):
        for c in range(W):
            expected = int(inp[r % half, c])
            if int(out[r, c]) != expected:
                return False
    return True


def detect_self_concat_v(task):
    """Detect output = [input; input] (same content stacked)."""
    exs = _task_examples(task)
    if not exs:
        return None, None
    if not all(_check_self_concat_v(*_input_output(eg)) for eg in exs):
        return None, None
    inits = [_cst("scv_t", np.array([1, 1, 2, 1], dtype=np.int64))]
    inits.append(_cst("scv_s", np.array([0], dtype=np.int64)))
    inits.append(_cst("scv_e", np.array([H // 2], dtype=np.int64)))
    inits.append(_cst("scv_a", np.array([2], dtype=np.int64)))
    nodes = [
        oh.make_node("Slice", ["input", "scv_s", "scv_e", "scv_a"], ["half"]),
        oh.make_node("Tile", ["half", "scv_t"], ["output"]),
    ]
    return _make_model(nodes, inits, name="self_concat_v"), "self_concat_v"


# ---------------------------------------------------------------------------
# 10. Anti-transpose (flip then transpose = diagonal flip)
# ---------------------------------------------------------------------------

def detect_anti_transpose(task):
    """Detect output = flip_h(transpose(input))."""
    exs = _task_examples(task)
    if not exs:
        return None, None
    for eg in exs:
        inp, out = _input_output(eg)
        for r in range(H):
            for c in range(W):
                expected = int(inp[c, H - 1 - r])  # anti-transpose formula
                if int(out[r, c]) != expected:
                    return None, None
    # Build: Transpose then hflip
    inits = [
        _cst("at_s", np.array([W - 1], dtype=np.int64)),
        _cst("at_e", np.array([-W - 1], dtype=np.int64)),
        _cst("at_a", np.array([3], dtype=np.int64)),
        _cst("at_p", np.array([-1], dtype=np.int64)),
    ]
    nodes = [
        oh.make_node("Transpose", ["input"], ["transposed"], perm=[0, 1, 3, 2]),
        oh.make_node("Slice", ["transposed", "at_s", "at_e", "at_a", "at_p"], ["output"]),
    ]
    return _make_model(nodes, inits, name="anti_transpose"), "anti_transpose"


# ---------------------------------------------------------------------------
# 11. Constant output (output is always the same regardless of input)
# ---------------------------------------------------------------------------

def detect_constant_output(task):
    """Detect if all outputs are identical. Returns a model that always emits that output."""
    exs = _task_examples(task)
    if not exs:
        return None, None
    first_out = _to_grid(exs[0]["output"])
    for eg in exs[1:]:
        if not np.array_equal(_to_grid(eg["output"]), first_out):
            return None, None

    # Build one-hot tensor [1, C, H, W]
    tensor = np.zeros((1, C, H, W), dtype=np.float32)
    for r in range(H):
        for c in range(W):
            color = int(first_out[r, c])
            tensor[0, color, r, c] = 1.0

    inits = [_cst("const_out", tensor)]
    X = oh.make_tensor_value_info("input",  TensorProto.FLOAT, [1, C, H, W])
    Y = oh.make_tensor_value_info("output", TensorProto.FLOAT, [1, C, H, W])
    nodes = [oh.make_node("Identity", ["const_out"], ["output"])]
    graph = oh.make_graph(nodes, "const_net", [X], [Y], initializer=inits)
    model = oh.make_model(graph, ir_version=IR, opset_imports=OPSET)
    return model, "constant_output"


# ---------------------------------------------------------------------------
# Master: yield all candidates for a task
# ---------------------------------------------------------------------------

_DETECTORS = [
    detect_color_remap,
    detect_translation,
    detect_upscale,
    detect_downscale,
    detect_tile,
    detect_row_broadcast,
    detect_col_broadcast,
    detect_mirror_h_concat,
    detect_mirror_v_concat,
    detect_self_concat_h,
    detect_self_concat_v,
    detect_anti_transpose,
    detect_constant_output,
]


def all_candidates(task):
    """Yield (name, model) for every detected pattern."""
    for fn in _DETECTORS:
        try:
            model, name = fn(task)
            if model is not None:
                yield name, model
        except Exception:
            continue
