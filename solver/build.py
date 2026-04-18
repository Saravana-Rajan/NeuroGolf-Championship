"""Main driver: scan all 400 tasks, fit best primitive, save per-task ONNX, zip submission."""
import json
import pathlib
import sys
import zipfile

import onnx

from . import core, primitives, trainer


BUILD_DIR = pathlib.Path(__file__).resolve().parents[1] / "build"
ONNX_DIR = BUILD_DIR / "onnx"
SUBMISSION_ZIP = BUILD_DIR / "submission.zip"


def fit_cmap(task: dict) -> dict[int, int] | None:
    """Infer cell-wise color map input_color -> output_color across train+test.
    Returns the cmap, or None if shapes mismatch or mapping is inconsistent.
    Unlike fit_color_swap, tolerates many-to-one mappings (they work with Conv, not Gather)."""
    exs = task["train"] + task["test"]
    for ex in exs:
        if len(ex["input"]) != len(ex["output"]):
            return None
        if len(ex["input"][0]) != len(ex["output"][0]):
            return None
    cmap: dict[int, int] = {}
    for ex in exs:
        for r, row in enumerate(ex["input"]):
            for c, ci in enumerate(row):
                co = ex["output"][r][c]
                if ci in cmap:
                    if cmap[ci] != co:
                        return None
                else:
                    cmap[ci] = co
    return cmap


def fit_color_swap(task: dict) -> list[int] | None:
    """Infer cell-wise color map input_color -> output_color across train+test.
    Convert to the inverse Gather index: perm[output_ch] = source input_ch.
    If the cmap is many-to-one (two input colors mapping to same output), we can't
    realize it with a single Gather — return None (a Conv primitive would be needed).
    If a color is unmapped (never seen in train+test), output that channel picks
    from input channel 0 (which, if input doesn't contain that color, equals 0).
    Returns None if shapes differ, cmap is inconsistent, or cmap is many-to-one."""
    exs = task["train"] + task["test"]
    for ex in exs:
        if len(ex["input"]) != len(ex["output"]):
            return None
        if len(ex["input"][0]) != len(ex["output"][0]):
            return None
    cmap: dict[int, int] = {}
    for ex in exs:
        for r, row in enumerate(ex["input"]):
            for c, ci in enumerate(row):
                co = ex["output"][r][c]
                if ci in cmap:
                    if cmap[ci] != co:
                        return None
                else:
                    cmap[ci] = co
    # Build inverse: which input channel fills each output channel?
    inv: dict[int, int] = {}
    for in_c, out_c in cmap.items():
        if out_c in inv and inv[out_c] != in_c:
            return None  # many-to-one collision (not realizable as pure Gather)
        inv[out_c] = in_c
    # For output channels never produced, pick input channel 0 as a safe default
    # (if the input never contains color 0 either, channel 0 is zero, so Gather emits zeros;
    # if it does, our output would falsely mark that channel — but then the cmap above would
    # have included it). Safer: pick the input channel same as output channel if it
    # was unused in input (zero channel).
    seen_in = set(cmap.keys())
    seen_out = set(cmap.values())
    perm = []
    for out_c in range(core.CHANNELS):
        if out_c in inv:
            perm.append(inv[out_c])
        elif out_c not in seen_in:
            # Input channel out_c is zero everywhere → output channel out_c will be zero.
            perm.append(out_c)
        else:
            # Input channel out_c has pixels, but no rule says which to map there.
            # We can't put zero safely — bail.
            return None
    return perm


def best_network_for_task(task: dict) -> tuple[onnx.ModelProto | None, str, int]:
    """Return (best_model_or_None, primitive_name, cost) for a task.
    Validates against ALL examples including arc-gen."""
    candidates = []

    # Primitive 1: identity
    m = primitives.identity()
    ok, _, _, _ = core.try_network_on_task(m, task, include_arc_gen=True)
    if ok:
        s = core.score_model(m)
        if s is not None:
            candidates.append(("identity", m, sum(s)))

    # Primitive 2: constant-zero
    m = primitives.constant_zero()
    ok, _, _, _ = core.try_network_on_task(m, task, include_arc_gen=True)
    if ok:
        s = core.score_model(m)
        if s is not None:
            candidates.append(("constant_zero", m, sum(s)))

    # Primitive 3: color-swap via Gather (only when realizable as pure Gather)
    perm = fit_color_swap(task)
    if perm is not None:
        m = primitives.color_swap(perm)
        ok, _, _, _ = core.try_network_on_task(m, task, include_arc_gen=True)
        if ok:
            s = core.score_model(m)
            if s is not None:
                candidates.append(("color_swap_gather", m, sum(s)))

    # Primitive 3b: color-swap via 1x1 Conv — handles drop-to-zero (color removal)
    cmap = fit_cmap(task)
    if cmap is not None:
        # Build weights: W[out_c, in_c] = 1 iff cmap[in_c] == out_c. Rows with no
        # matching in_c remain zero (so that output channel is always zero).
        perm_list = [0] * core.CHANNELS  # only used for shape
        def _wfn(oc, ic, kc):
            return 1.0 if cmap.get(ic) == oc else 0.0
        m = primitives.single_layer_conv(_wfn, kernel_size=1)
        ok, _, _, _ = core.try_network_on_task(m, task, include_arc_gen=True)
        if ok:
            s = core.score_model(m)
            if s is not None:
                candidates.append(("color_swap_conv", m, sum(s)))

    # Primitive 4a-d: geometric transforms (cheap, always worth trying)
    for name, factory in [
        ("transpose", primitives.transpose_hw),
        ("hflip_full30", primitives.hflip_full30),
        ("vflip_full30", primitives.vflip_full30),
        ("rot180_full30", primitives.rot180_full30),
    ]:
        try:
            m = factory()
        except Exception:
            continue
        ok, _, _, _ = core.try_network_on_task(m, task, include_arc_gen=True)
        if ok:
            s = core.score_model(m)
            if s is not None:
                candidates.append((name, m, sum(s)))

    # Primitive 5: channel mask — try every non-trivial subset up to dropping 2 colors
    # (very cheap because we pre-filter to same-shape tasks via perm existence)
    if perm is not None:
        # Try: identity mask is same as color_swap with perm=[0..9], skip.
        # Try dropping one color at a time.
        for drop in range(core.CHANNELS):
            keep = [c != drop for c in range(core.CHANNELS)]
            m = primitives.channel_mask(keep)
            ok, _, _, _ = core.try_network_on_task(m, task, include_arc_gen=True)
            if ok:
                s = core.score_model(m)
                if s is not None:
                    candidates.append((f"mask_drop_{drop}", m, sum(s)))
                    break  # one is enough

    if not candidates:
        return None, "none", 0
    name, model, cost = min(candidates, key=lambda c: c[2])
    return model, name, cost


def main():
    BUILD_DIR.mkdir(exist_ok=True)
    ONNX_DIR.mkdir(exist_ok=True)

    # Clear previous ONNX files
    for p in ONNX_DIR.glob("*.onnx"):
        p.unlink()

    total_points = 0.0
    solved = []
    skipped = []
    per_primitive: dict[str, int] = {}

    for n in range(1, 401):
        task = core.load_task(n)
        model, name, cost = best_network_for_task(task)
        if model is None:
            skipped.append(n)
            continue
        out_path = ONNX_DIR / f"task{n:03d}.onnx"
        onnx.save(model, str(out_path))
        if not core.check_file(out_path):
            out_path.unlink(missing_ok=True)
            skipped.append(n)
            continue
        pts = core.points_for(cost)
        total_points += pts
        solved.append((n, name, cost, pts))
        per_primitive[name] = per_primitive.get(name, 0) + 1
        print(f"task{n:03d}: {name:<15} cost={cost:<10} pts={pts:.3f}", flush=True)

    # Package submission.zip
    SUBMISSION_ZIP.unlink(missing_ok=True)
    with zipfile.ZipFile(SUBMISSION_ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        for onnx_file in sorted(ONNX_DIR.glob("*.onnx")):
            z.write(onnx_file, arcname=onnx_file.name)

    # Summary
    print()
    print("=" * 60)
    print(f"Solved: {len(solved)} / 400")
    print(f"Skipped: {len(skipped)}")
    print(f"Primitive breakdown: {per_primitive}")
    print(f"Predicted total points (public): {total_points:.2f}")
    print(f"Submission zip: {SUBMISSION_ZIP}")
    print(f"Zip size: {SUBMISSION_ZIP.stat().st_size:,} bytes")

    # Save summary JSON
    summary = {
        "solved_count": len(solved),
        "skipped_count": len(skipped),
        "total_points": total_points,
        "per_primitive": per_primitive,
        "solved": [{"task": n, "primitive": nm, "cost": c, "points": p} for n, nm, c, p in solved],
    }
    (BUILD_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
