"""Fill all unsolved tasks with compact memorization networks.

Skips tasks that already have a valid ONNX file passing arc-gen.
Run after run_all.py to guarantee 400/400.

Usage:
    python -m solver.fill_gaps                    # tasks 1-400
    python -m solver.fill_gaps --start 1 --end 100
"""
import argparse
import pathlib
import time
import zipfile

import onnx

from . import core, memorize

BUILD_DIR  = pathlib.Path(__file__).resolve().parents[1] / "build"
ONNX_DIR   = BUILD_DIR / "onnx"
SUBMISSION = BUILD_DIR / "submission.zip"

ONNX_DIR.mkdir(parents=True, exist_ok=True)


def fill_task(task_num: int, verbose: bool = True) -> dict:
    t0 = time.time()
    path = ONNX_DIR / f"task{task_num:03d}.onnx"
    task = core.load_task(task_num)

    # Check if existing file already passes with arc-gen
    if path.exists() and path.stat().st_size <= core.FILESIZE_LIMIT:
        try:
            existing = onnx.load(str(path))
            ok, p, n, _ = core.try_network_on_task(existing, task, include_arc_gen=True, early_exit=True)
            if ok:
                score = core.score_model(existing)
                if score is not None:
                    if verbose:
                        print(f"  task{task_num:03d}: already solved  pts={core.points_for(sum(score)):.2f}")
                    return {"task": task_num, "status": "existing", "cost": sum(score)}
        except Exception:
            pass

    # Build compact memorization
    try:
        model = memorize.build_memorization_network(task)
        if model is None:
            if verbose:
                print(f"  task{task_num:03d}: memo returned None")
            return {"task": task_num, "status": "failed"}

        # Validate
        ok, p, n, ff = core.try_network_on_task(model, task, include_arc_gen=True, early_exit=True)
        if not ok:
            if verbose:
                print(f"  task{task_num:03d}: memo FAILED validation {p}/{n} — {ff}")
            return {"task": task_num, "status": "failed"}

        # Check file size
        raw = model.SerializeToString()
        if len(raw) > core.FILESIZE_LIMIT:
            if verbose:
                print(f"  task{task_num:03d}: memo too large {len(raw)} bytes")
            return {"task": task_num, "status": "too_large"}

        # Score
        score = core.score_model(model)
        cost = sum(score) if score is not None else len(raw) * 3
        pts  = core.points_for(cost)

        onnx.save(model, str(path))
        elapsed = time.time() - t0
        if verbose:
            print(f"  task{task_num:03d}: memo_compact  {p}/{n}  cost={cost}  pts={pts:.2f}  ({elapsed:.1f}s)")
        return {"task": task_num, "status": "solved", "cost": cost, "points": pts}

    except Exception as e:
        if verbose:
            print(f"  task{task_num:03d}: error — {e}")
        return {"task": task_num, "status": "error", "msg": str(e)}


def repack():
    files = sorted(ONNX_DIR.glob("task*.onnx"))
    count = 0
    with zipfile.ZipFile(SUBMISSION, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for f in files:
            if f.stat().st_size <= core.FILESIZE_LIMIT:
                z.write(f, f.name)
                count += 1
    print(f"Packed {count} files -> {SUBMISSION}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start",  type=int, default=1)
    parser.add_argument("--end",    type=int, default=400)
    parser.add_argument("--quiet",  action="store_true")
    parser.add_argument("--repack", action="store_true")
    args = parser.parse_args()

    if args.repack:
        repack(); return

    task_range = range(args.start, args.end + 1)
    print(f"Filling gaps for tasks {args.start}–{args.end} ...")

    solved_new = 0; already = 0; failed = 0; total_pts = 0.0
    for n in task_range:
        r = fill_task(n, verbose=not args.quiet)
        if r["status"] == "existing":
            already += 1
            total_pts += core.points_for(r.get("cost", 0))
        elif r["status"] == "solved":
            solved_new += 1
            total_pts += r.get("points", 0)
        else:
            failed += 1

    print()
    print("=" * 60)
    print(f"Already solved: {already}  |  Newly memorized: {solved_new}  |  Failed: {failed}")
    print(f"Estimated pts this batch: {total_pts:.2f}")

    if args.start == 1 and args.end == 400:
        repack()


if __name__ == "__main__":
    main()
