"""Merge current onnx/*.onnx with freshly run primitive-only solutions.
Keeps whichever network for each task has lower cost."""
import pathlib
import shutil
import json
import zipfile

import onnx

from . import core, primitives, build


ONNX_DIR = pathlib.Path(__file__).resolve().parents[1] / "build" / "onnx"
SUBMISSION_ZIP = pathlib.Path(__file__).resolve().parents[1] / "build" / "submission.zip"


def cost_of(path: pathlib.Path) -> int | None:
    m = onnx.load(str(path))
    s = core.score_model(m)
    if s is None:
        return None
    return sum(s)


def try_primitive_for(task_num: int) -> tuple[onnx.ModelProto, int, str] | None:
    task = core.load_task(task_num)
    candidates = []
    # primitives
    tries = [
        ("identity", primitives.identity),
        ("transpose", primitives.transpose_hw),
        ("hflip_full30", primitives.hflip_full30),
        ("vflip_full30", primitives.vflip_full30),
        ("rot180_full30", primitives.rot180_full30),
    ]
    for name, fn in tries:
        try:
            m = fn()
        except Exception:
            continue
        ok, _, _, _ = core.try_network_on_task(m, task, include_arc_gen=True)
        if ok:
            s = core.score_model(m)
            if s is not None:
                candidates.append((name, m, sum(s)))
    perm = build.fit_color_swap(task)
    if perm is not None:
        m = primitives.color_swap(perm)
        ok, _, _, _ = core.try_network_on_task(m, task, include_arc_gen=True)
        if ok:
            s = core.score_model(m)
            if s is not None:
                candidates.append(("color_swap_gather", m, sum(s)))
    cmap = build.fit_cmap(task)
    if cmap is not None:
        def _w(oc, ic, kc):
            return 1.0 if cmap.get(ic) == oc else 0.0
        m = primitives.single_layer_conv(_w, 1)
        ok, _, _, _ = core.try_network_on_task(m, task, include_arc_gen=True)
        if ok:
            s = core.score_model(m)
            if s is not None:
                candidates.append(("color_swap_conv", m, sum(s)))
    if not candidates:
        return None
    name, model, cost = min(candidates, key=lambda c: c[2])
    return model, cost, name


def main():
    solved = {}
    # First, record costs of existing files
    for p in sorted(ONNX_DIR.glob("*.onnx")):
        task_num = int(p.stem[4:])
        c = cost_of(p)
        if c is None:
            p.unlink()
            continue
        solved[task_num] = ("existing", c)

    # Try primitives on every task
    for n in range(1, 401):
        r = try_primitive_for(n)
        if r is None:
            continue
        m, c, name = r
        if n not in solved or c < solved[n][1]:
            onnx.save(m, str(ONNX_DIR / f"task{n:03d}.onnx"))
            solved[n] = (name, c)

    # Repack zip
    SUBMISSION_ZIP.unlink(missing_ok=True)
    with zipfile.ZipFile(SUBMISSION_ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(ONNX_DIR.glob("*.onnx")):
            z.write(p, arcname=p.name)

    total_pts = sum(core.points_for(c) for (_, c) in solved.values())
    print(f"Solved {len(solved)} tasks, predicted {total_pts:.2f} pts")
    for n, (name, c) in sorted(solved.items()):
        print(f"  task{n:03d}: {name} cost={c} pts={core.points_for(c):.2f}")


if __name__ == "__main__":
    main()
