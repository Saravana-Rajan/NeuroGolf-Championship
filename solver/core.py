"""Core helpers: load tasks, convert grids <-> tensors, run+validate ONNX networks, score."""
import json
import math
import pathlib
import tempfile
import os

import numpy as np
import onnx
import onnxruntime
import onnx_tool

CHANNELS, HEIGHT, WIDTH = 10, 30, 30
GRID_SHAPE = [1, CHANNELS, HEIGHT, WIDTH]
DATA_TYPE = onnx.TensorProto.FLOAT
IR_VERSION = 10
OPSET_IMPORTS = [onnx.helper.make_opsetid("", 10)]
FILESIZE_LIMIT = int(1.44 * 1024 * 1024)
EXCLUDED_OPS = {"LOOP", "SCAN", "NONZERO", "UNIQUE", "SCRIPT", "FUNCTION"}

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "Data" / "data.json"


def load_task(task_num: int) -> dict:
    path = DATA_DIR / f"task{task_num:03d}.json"
    with open(path) as f:
        return json.load(f)


def to_tensor(grid) -> np.ndarray:
    t = np.zeros((1, CHANNELS, HEIGHT, WIDTH), dtype=np.float32)
    for r, row in enumerate(grid):
        if r >= HEIGHT:
            break
        for c, color in enumerate(row):
            if c >= WIDTH:
                break
            if 0 <= color < CHANNELS:
                t[0, color, r, c] = 1.0
    return t


def example_to_io(example) -> tuple[np.ndarray, np.ndarray]:
    return to_tensor(example["input"]), to_tensor(example["output"])


def run_onnx(session, x: np.ndarray) -> np.ndarray:
    out = session.run(["output"], {"input": x})[0]
    return (out > 0.0).astype(np.float32)


def try_network_on_task(model: onnx.ModelProto, task: dict,
                        include_arc_gen: bool = True,
                        early_exit: bool = True) -> tuple[bool, int, int, object]:
    """Return (all_pass, passed, total, first_failing_example_or_None).
    With early_exit=True, stops at first failure (faster when just validating)."""
    buf = model.SerializeToString()
    try:
        session = onnxruntime.InferenceSession(buf, providers=["CPUExecutionProvider"])
    except Exception as e:
        return False, 0, 0, ("load_error", str(e))

    # Order: train+test first (catches obvious failures fast), then arc-gen
    examples = task["train"] + task["test"]
    if include_arc_gen:
        examples = examples + task["arc-gen"]

    passed = 0
    first_fail = None
    for ex in examples:
        x, y = example_to_io(ex)
        try:
            pred = run_onnx(session, x)
        except Exception as e:
            if first_fail is None:
                first_fail = ("run_error", str(e), ex)
            if early_exit:
                return False, passed, len(examples), first_fail
            continue
        if np.array_equal(pred, y):
            passed += 1
        else:
            if first_fail is None:
                first_fail = ex
            if early_exit:
                return False, passed, len(examples), first_fail
    total = len(examples)
    return passed == total, passed, total, first_fail


def score_model(model: onnx.ModelProto) -> tuple[int, int, int] | None:
    """Return (macs, memory_bytes, params) or None if invalid."""
    tmp = tempfile.NamedTemporaryFile(suffix=".onnx", delete=False)
    tmp_path = tmp.name
    tmp.close()
    try:
        onnx.save(model, tmp_path)
        m = onnx_tool.loadmodel(tmp_path, {"verbose": False})
        g = m.graph
        g.graph_reorder_nodes()
        g.shape_infer(None)
        g.profile()
        if not g.valid_profile:
            return None
        for node in g.nodemap.values():
            if node.op_type.upper() in EXCLUDED_OPS:
                return None
        return int(sum(g.macs)), int(g.memory), int(g.params)
    except Exception:
        return None
    finally:
        try: os.unlink(tmp_path)
        except Exception: pass


def points_for(cost: int) -> float:
    if cost <= 0:
        return 25.0
    return max(1.0, 25.0 - math.log(cost))


def check_file(path: pathlib.Path) -> bool:
    if not path.is_file():
        return False
    size = path.stat().st_size
    return size <= FILESIZE_LIMIT


def make_model(nodes, initializers, name="graph") -> onnx.ModelProto:
    x = onnx.helper.make_tensor_value_info("input", DATA_TYPE, GRID_SHAPE)
    y = onnx.helper.make_tensor_value_info("output", DATA_TYPE, GRID_SHAPE)
    graph = onnx.helper.make_graph(nodes, name, [x], [y], initializers)
    return onnx.helper.make_model(graph, ir_version=IR_VERSION,
                                  opset_imports=OPSET_IMPORTS)
