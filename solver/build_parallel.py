"""Parallel task solver: runs primitives + time-boxed training across workers."""
import json
import multiprocessing as mp
import pathlib
import time
import zipfile

import onnx

from . import core


BUILD_DIR = pathlib.Path(__file__).resolve().parents[1] / "build"
ONNX_DIR = BUILD_DIR / "onnx"
SUBMISSION_ZIP = BUILD_DIR / "submission.zip"


def _solve_one(task_num: int) -> dict:
    """Top-level function for multiprocessing. Load task, try primitives then training."""
    from . import core, primitives, trainer, build
    try:
        task = core.load_task(task_num)
    except Exception as e:
        return {"task": task_num, "ok": False, "error": str(e)}

    candidates = []
    # Primitives (reuse build.best_network_for_task-style logic)
    tries = []
    try:
        tries.append(("identity", primitives.identity()))
        tries.append(("transpose", primitives.transpose_hw()))
        tries.append(("hflip_full30", primitives.hflip_full30()))
        tries.append(("vflip_full30", primitives.vflip_full30()))
        tries.append(("rot180_full30", primitives.rot180_full30()))
    except Exception:
        pass

    for name, m in tries:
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
        def _wfn(oc, ic, kc):
            return 1.0 if cmap.get(ic) == oc else 0.0
        m = primitives.single_layer_conv(_wfn, kernel_size=1)
        ok, _, _, _ = core.try_network_on_task(m, task, include_arc_gen=True)
        if ok:
            s = core.score_model(m)
            if s is not None:
                candidates.append(("color_swap_conv", m, sum(s)))

    if not candidates:
        learned = trainer.train_task(task, time_budget_s=25.0)
        if learned is not None:
            lm, lc, lname = learned
            candidates.append((lname, lm, lc))

    if not candidates:
        return {"task": task_num, "ok": False}
    name, model, cost = min(candidates, key=lambda c: c[2])

    out_path = ONNX_DIR / f"task{task_num:03d}.onnx"
    onnx.save(model, str(out_path))
    if not core.check_file(out_path):
        out_path.unlink(missing_ok=True)
        return {"task": task_num, "ok": False, "error": "filesize"}
    pts = core.points_for(cost)
    return {"task": task_num, "ok": True, "name": name, "cost": cost, "points": pts}


def main(workers: int = 4, time_limit_min: float = 30.0):
    BUILD_DIR.mkdir(exist_ok=True)
    ONNX_DIR.mkdir(exist_ok=True)
    for p in ONNX_DIR.glob("*.onnx"):
        p.unlink()

    start = time.time()
    solved = []
    per_primitive = {}
    total_points = 0.0

    tasks = list(range(1, 401))
    print(f"Running {len(tasks)} tasks with {workers} workers, time limit {time_limit_min}min")

    with mp.Pool(workers) as pool:
        for i, res in enumerate(pool.imap_unordered(_solve_one, tasks)):
            elapsed = time.time() - start
            if res.get("ok"):
                solved.append(res)
                per_primitive[res["name"]] = per_primitive.get(res["name"], 0) + 1
                total_points += res["points"]
                print(f"[{elapsed:6.1f}s] task{res['task']:03d}: {res['name']:<22} cost={res['cost']:<8} pts={res['points']:.2f}  (total={total_points:.1f} in {len(solved)} tasks)", flush=True)
            if elapsed > time_limit_min * 60:
                print(f"[{elapsed:.1f}s] Time limit reached — stopping.")
                pool.terminate()
                break

    SUBMISSION_ZIP.unlink(missing_ok=True)
    with zipfile.ZipFile(SUBMISSION_ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(ONNX_DIR.glob("*.onnx")):
            z.write(f, arcname=f.name)

    print()
    print("=" * 60)
    print(f"Solved: {len(solved)} / 400")
    print(f"Primitive breakdown: {per_primitive}")
    print(f"Total points: {total_points:.2f}")
    print(f"Elapsed: {time.time()-start:.1f}s")
    print(f"Submission: {SUBMISSION_ZIP} ({SUBMISSION_ZIP.stat().st_size:,} bytes)")
    (BUILD_DIR / "summary.json").write_text(json.dumps({
        "solved": solved, "per_primitive": per_primitive, "total_points": total_points
    }, indent=2))


if __name__ == "__main__":
    main()
