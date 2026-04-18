"""Brute-force primitive search. Try a large library of simple ONNX models against
every task. Keeps the cheapest one that fully passes train+test+arc-gen.
"""
import itertools
import pathlib
import time
import zipfile

import numpy as np
import onnx

from . import core, primitives


BUILD_DIR = pathlib.Path(__file__).resolve().parents[1] / "build"
ONNX_DIR = BUILD_DIR / "onnx"
SUBMISSION_ZIP = BUILD_DIR / "submission.zip"


def all_candidates() -> list[tuple[str, onnx.ModelProto]]:
    """Build a static library of primitive networks to try on every task."""
    cands: list[tuple[str, onnx.ModelProto]] = []

    # Identity
    cands.append(("identity", primitives.identity()))

    # Geometric transforms
    cands.append(("transpose", primitives.transpose_hw()))
    cands.append(("hflip_full30", primitives.hflip_full30()))
    cands.append(("vflip_full30", primitives.vflip_full30()))
    cands.append(("rot180_full30", primitives.rot180_full30()))

    # Drop single color (channel_mask): 10 variants
    for drop in range(core.CHANNELS):
        keep = [c != drop for c in range(core.CHANNELS)]
        cands.append((f"drop_{drop}", primitives.channel_mask(keep)))

    # Pairwise color swaps (45 variants)
    for a, b in itertools.combinations(range(core.CHANNELS), 2):
        perm = list(range(core.CHANNELS))
        perm[a], perm[b] = perm[b], perm[a]
        cands.append((f"swap_{a}_{b}", primitives.color_swap(perm)))

    # Single directed color map X -> Y (replace all X with Y, keep rest)
    # Implemented via Gather: pick input channel Y for output channel Y, and
    # for output channel X, pick input channel 0 (zero if input never uses color 0).
    # Safer: use a 1x1 Conv with weights forcing output channel X = 0 and Y = Y+X.
    for src, dst in itertools.permutations(range(core.CHANNELS), 2):
        # cmap: src -> dst, others identity. Output channel dst = input channels src+dst
        # (sum), output channel src = 0, rest identity.
        cmap = {i: i for i in range(core.CHANNELS) if i != src}
        cmap[src] = dst
        def make_wfn(cmap_snapshot):
            return lambda oc, ic, kc: 1.0 if cmap_snapshot.get(ic) == oc else 0.0
        m = primitives.single_layer_conv(make_wfn(cmap), kernel_size=1)
        cands.append((f"replace_{src}_to_{dst}", m))

    return cands


def solve_task_brute(task: dict, library: list, sessions: dict) -> tuple[onnx.ModelProto, int, str] | None:
    """Try every candidate against the task; return cheapest that passes all examples."""
    exs = task["train"] + task["test"] + task["arc-gen"]
    best = None
    for name, model in library:
        sess = sessions[name]
        all_ok = True
        for ex in exs:
            x = core.to_tensor(ex["input"])
            y = core.to_tensor(ex["output"])
            try:
                out = sess.run(["output"], {"input": x})[0]
            except Exception:
                all_ok = False
                break
            pred = (out > 0.0).astype(np.float32)
            if not np.array_equal(pred, y):
                all_ok = False
                break
        if not all_ok:
            continue
        s = core.score_model(model)
        if s is None:
            continue
        cost = sum(s)
        if best is None or cost < best[1]:
            best = (model, cost, name)
    return best


def main():
    import onnxruntime
    BUILD_DIR.mkdir(exist_ok=True)
    ONNX_DIR.mkdir(exist_ok=True)
    for p in ONNX_DIR.glob("*.onnx"):
        p.unlink()

    start = time.time()
    print("Building candidate library...")
    library = all_candidates()
    print(f"  {len(library)} primitives")
    print("Creating inference sessions...")
    sessions: dict[str, onnxruntime.InferenceSession] = {}
    for name, model in library:
        sessions[name] = onnxruntime.InferenceSession(
            model.SerializeToString(), providers=["CPUExecutionProvider"]
        )

    solved = []
    per_primitive: dict[str, int] = {}
    total_points = 0.0
    for n in range(1, 401):
        task = core.load_task(n)
        result = solve_task_brute(task, library, sessions)
        if result is None:
            continue
        model, cost, name = result
        onnx.save(model, str(ONNX_DIR / f"task{n:03d}.onnx"))
        pts = core.points_for(cost)
        total_points += pts
        solved.append(n)
        per_primitive[name] = per_primitive.get(name, 0) + 1
        elapsed = time.time() - start
        print(f"[{elapsed:6.1f}s] task{n:03d}: {name:<20} cost={cost:<8} pts={pts:.2f}", flush=True)

    SUBMISSION_ZIP.unlink(missing_ok=True)
    with zipfile.ZipFile(SUBMISSION_ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(ONNX_DIR.glob("*.onnx")):
            z.write(f, arcname=f.name)

    print()
    print("=" * 60)
    print(f"Solved: {len(solved)} / 400")
    print(f"Primitive breakdown: {per_primitive}")
    print(f"Predicted total points: {total_points:.2f}")
    print(f"Elapsed: {time.time()-start:.1f}s")
    print(f"Zip: {SUBMISSION_ZIP} ({SUBMISSION_ZIP.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
