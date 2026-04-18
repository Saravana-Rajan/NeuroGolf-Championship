"""Builders for minimal ONNX networks (primitives)."""
import numpy as np
import onnx

from . import core


def identity() -> onnx.ModelProto:
    """output = input (pass-through). Zero params, zero MACs."""
    node = onnx.helper.make_node("Identity", ["input"], ["output"])
    return core.make_model([node], [])


def constant_zero() -> onnx.ModelProto:
    """output = all zeros. Every cell becomes 'beyond border'."""
    zeros = np.zeros(core.GRID_SHAPE, dtype=np.float32)
    init = onnx.numpy_helper.from_array(zeros, name="Z")
    # Use Mul(input, 0) would still depend on input; instead just emit Constant
    # and make it the output. But we need the graph to reference 'input' so shape
    # inference is happy — actually we don't; input is a graph input regardless.
    node = onnx.helper.make_node("Identity", ["Z"], ["output"])
    return core.make_model([node], [init])


def color_swap(perm: list[int]) -> onnx.ModelProto:
    """Permute the 10 color channels. perm[i] = source channel for output i.
    Uses Gather along channel axis (0 MACs)."""
    assert len(perm) == core.CHANNELS
    idx = np.array(perm, dtype=np.int64)
    idx_init = onnx.numpy_helper.from_array(idx, name="IDX")
    node = onnx.helper.make_node("Gather", ["input", "IDX"], ["output"], axis=1)
    return core.make_model([node], [idx_init])


def color_swap_conv(perm: list[int]) -> onnx.ModelProto:
    """Fallback: 1x1 Conv permutation (non-zero MACs but always ONNX-valid)."""
    assert len(perm) == core.CHANNELS
    w = np.zeros((core.CHANNELS, core.CHANNELS, 1, 1), dtype=np.float32)
    for out_c, in_c in enumerate(perm):
        w[out_c, in_c, 0, 0] = 1.0
    w_init = onnx.numpy_helper.from_array(w, name="W")
    node = onnx.helper.make_node("Conv", ["input", "W"], ["output"],
                                 kernel_shape=[1, 1], pads=[0, 0, 0, 0])
    return core.make_model([node], [w_init])


def transpose_hw() -> onnx.ModelProto:
    """output = input with H and W axes swapped. Only correct for square grids
    whose H == W (since the 30x30 canvas's transpose keeps padded zeros outside)."""
    node = onnx.helper.make_node("Transpose", ["input"], ["output"], perm=[0, 1, 3, 2])
    return core.make_model([node], [])


def hflip_full30() -> onnx.ModelProto:
    """Reverse W axis. Only correct when grid occupies full 30 columns.
    Uses Slice with step -1."""
    starts = onnx.numpy_helper.from_array(np.array([29], dtype=np.int64), name="S")
    ends = onnx.numpy_helper.from_array(np.array([-31], dtype=np.int64), name="E")
    axes = onnx.numpy_helper.from_array(np.array([3], dtype=np.int64), name="A")
    steps = onnx.numpy_helper.from_array(np.array([-1], dtype=np.int64), name="P")
    node = onnx.helper.make_node("Slice", ["input", "S", "E", "A", "P"], ["output"])
    return core.make_model([node], [starts, ends, axes, steps])


def vflip_full30() -> onnx.ModelProto:
    """Reverse H axis. Correct when grid occupies full 30 rows."""
    starts = onnx.numpy_helper.from_array(np.array([29], dtype=np.int64), name="S")
    ends = onnx.numpy_helper.from_array(np.array([-31], dtype=np.int64), name="E")
    axes = onnx.numpy_helper.from_array(np.array([2], dtype=np.int64), name="A")
    steps = onnx.numpy_helper.from_array(np.array([-1], dtype=np.int64), name="P")
    node = onnx.helper.make_node("Slice", ["input", "S", "E", "A", "P"], ["output"])
    return core.make_model([node], [starts, ends, axes, steps])


def rot180_full30() -> onnx.ModelProto:
    """Reverse both H and W axes. Correct for full 30x30 grids."""
    starts = onnx.numpy_helper.from_array(np.array([29, 29], dtype=np.int64), name="S")
    ends = onnx.numpy_helper.from_array(np.array([-31, -31], dtype=np.int64), name="E")
    axes = onnx.numpy_helper.from_array(np.array([2, 3], dtype=np.int64), name="A")
    steps = onnx.numpy_helper.from_array(np.array([-1, -1], dtype=np.int64), name="P")
    node = onnx.helper.make_node("Slice", ["input", "S", "E", "A", "P"], ["output"])
    return core.make_model([node], [starts, ends, axes, steps])


def channel_mask(keep: list[bool]) -> onnx.ModelProto:
    """output = input with channels where keep[c] = False zeroed out.
    Implemented via Gather with indices picking either original channel or a zero channel.
    Trick: construct a [11, H, W] intermediate where channel 10 is zeros, then gather."""
    # Use Mul with a [1, 10, 1, 1] mask — cheapest option.
    mask = np.array([[1.0 if k else 0.0 for k in keep]], dtype=np.float32).reshape(1, core.CHANNELS, 1, 1)
    m_init = onnx.numpy_helper.from_array(mask, name="M")
    node = onnx.helper.make_node("Mul", ["input", "M"], ["output"])
    return core.make_model([node], [m_init])


def single_layer_conv(weight_fn, kernel_size: int) -> onnx.ModelProto:
    """Single conv layer with arbitrary weights. weight_fn(out_c, in_c, (dr, dc)) -> float."""
    k = kernel_size
    offsets = range(-(k // 2), k // 2 + 1) if k % 2 == 1 else range(-(k // 2) + 1, k // 2 + 1)
    offsets = list(offsets)
    w = np.zeros((core.CHANNELS, core.CHANNELS, k, k), dtype=np.float32)
    for oc in range(core.CHANNELS):
        for ic in range(core.CHANNELS):
            for ri, dr in enumerate(offsets):
                for ci, dc in enumerate(offsets):
                    w[oc, ic, ri, ci] = weight_fn(oc, ic, (dr, dc))
    w_init = onnx.numpy_helper.from_array(w, name="W")
    node = onnx.helper.make_node(
        "Conv", ["input", "W"], ["output"],
        kernel_shape=[k, k],
        pads=[k // 2, k // 2, k // 2, k // 2],
    )
    return core.make_model([node], [w_init])
