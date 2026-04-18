# Agent Brief — Solve ARC-AGI Tasks for NeuroGolf 2026

## Your mission

For each task you're assigned, design the **smallest ONNX network** that produces the correct output for EVERY example (train + test + arc-gen). Save passing networks to `C:\Users\sarav\Neuoro\build\onnx\task{NNN}.onnx` where NNN is the zero-padded task number.

## How the competition works (critical)

- **Input tensor**: `[1, 10, 30, 30]` float32, one-hot encoded. For a grid cell of color C at position (r, c), `tensor[0, C, r, c] = 1.0`. Cells outside the grid are **zero-hot** (all 10 channels = 0).
- **Output tensor**: same shape `[1, 10, 30, 30]` float32. The evaluator binarizes: `(output > 0).astype(float)`. For each cell, the channel that is 1 = the output color. All-zero = "beyond grid border".
- **Static shapes only**. Every tensor must have fixed shape.
- **Excluded ONNX ops**: Loop, Scan, NonZero, Unique, Script, Function. Use ONLY other ops.
- **File size**: ≤ 1.44 MB per ONNX file.
- **Scoring**: cost = params + memory_bytes + MACs. Points = max(1, 25 - ln(cost)). Lower cost = more points.

## Tools you have

The helper module `solver.core` at `C:\Users\sarav\Neuoro\solver\core.py` provides:
- `core.load_task(n)` → dict with `train`, `test`, `arc-gen` keys
- `core.to_tensor(grid)` → numpy array [1, 10, 30, 30]
- `core.try_network_on_task(onnx_model, task, include_arc_gen=True, early_exit=True)` → (all_pass, passed, total, first_fail)
- `core.score_model(onnx_model)` → (macs, memory, params) or None
- `core.points_for(cost)` → float

Primitives in `solver.primitives`:
- `primitives.identity()` — pass-through
- `primitives.color_swap(perm)` — Gather-based channel permutation (0 MACs). `perm[i] = j` means "output channel i = input channel j".
- `primitives.single_layer_conv(weight_fn, kernel_size)` — 1-layer Conv with arbitrary weights. weight_fn(out_c, in_c, (dr, dc)) returns float.
- `primitives.transpose_hw()` — swap H and W axes (correct for square grids).
- `primitives.hflip_full30()`, `primitives.vflip_full30()`, `primitives.rot180_full30()` — only correct when grid is full 30x30.
- `primitives.channel_mask(keep_list)` — zero out specific channels via Mul.

## Protocol for each task

1. Load: `task = core.load_task(N)`
2. Inspect a few examples. Look at `task["train"][0]["input"]` and `task["train"][0]["output"]`. Identify the visual rule.
3. Design a minimal ONNX network. Try primitives first. If none fit, hand-craft a `single_layer_conv` with specific weight patterns, or compose multiple ops.
4. Validate: `ok, p, n, ff = core.try_network_on_task(model, task, include_arc_gen=True)`. If `ok` is True and ALL examples pass, save: `onnx.save(model, f"C:/Users/sarav/Neuoro/build/onnx/task{N:03d}.onnx")`.
5. If after 2-3 attempts you can't solve it, **skip to the next task**. Do not waste time.

## Important rules

- **Only save if validation passes 100%** (every example in train+test+arc-gen). Partial correctness = 0 points.
- **If a file already exists** for a task, you can skip OR try to improve it (lower cost). Compare with `core.score_model` on both.
- **Keep cost low** — prefer Identity, Gather, Slice over Conv. Among Convs, prefer smaller kernels and fewer channels.
- **Check excluded ops**. If `core.score_model(model)` returns None, the model is invalid (wrong op or shape issue).

## Example workflow

```python
import onnx
from solver import core, primitives

N = 42
task = core.load_task(N)
# Analyze
print(task["train"][0]["input"][:3])
print(task["train"][0]["output"][:3])

# Try color swap
m = primitives.color_swap([0, 2, 1, 3, 4, 5, 6, 7, 8, 9])  # swap colors 1 and 2
ok, p, n, ff = core.try_network_on_task(m, task)
if ok:
    onnx.save(m, f"C:/Users/sarav/Neuoro/build/onnx/task{N:03d}.onnx")
    print(f"Solved task{N:03d}")
```

## What success looks like

Each saved ONNX file adds ~11-15 points to the total submission. Even solving 5 of your 10 tasks is valuable. Do NOT fabricate files that don't validate.

Work task-by-task. Report which tasks you solved and which you skipped.
