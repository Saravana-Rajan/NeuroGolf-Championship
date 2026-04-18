"""Train Conv networks for all unsolved tasks.

Usage:
    python -m solver.train_unsolved
    python -m solver.train_unsolved --start 0 --count 50
"""
import argparse
import json
import pathlib
import time
import zipfile

import onnx

from . import core, trainer, trainer2, primitives, primitives2, primitives3

BUILD_DIR = pathlib.Path(__file__).resolve().parents[1] / "build"
ONNX_DIR  = BUILD_DIR / "onnx"
BEST_DIR  = BUILD_DIR / "best_onnx"
BEST_DIR.mkdir(parents=True, exist_ok=True)


def _all_candidates(task):
    yield "identity",      primitives.identity()
    yield "transpose",     primitives.transpose_hw()
    yield "hflip",         primitives.hflip_full30()
    yield "vflip",         primitives.vflip_full30()
    yield "rot180",        primitives.rot180_full30()
    yield "rot90_cw",      primitives2.rot90_cw()
    yield "rot90_ccw",     primitives2.rot90_ccw()
    yield "invert_colors", primitives2.invert_colors()
    for i in range(core.CHANNELS):
        for j in range(i + 1, core.CHANNELS):
            perm = list(range(core.CHANNELS))
            perm[i], perm[j] = perm[j], perm[i]
            yield f"swap_{i}_{j}", primitives.color_swap(perm)
    yield "shift+1", primitives.color_swap([1,2,3,4,5,6,7,8,9,0])
    yield "shift-1", primitives.color_swap([9,0,1,2,3,4,5,6,7,8])
    for c in range(core.CHANNELS):
        keep = [True] * core.CHANNELS
        keep[c] = False
        yield f"mask_drop_{c}", primitives.channel_mask(keep)
    yield from primitives2.all_candidates()
    sizes = primitives3.detect_sizes(task)
    if sizes is not None:
        in_H, in_W, out_H, out_W = sizes
        yield from primitives3.all_content_candidates(in_H, in_W, out_H, out_W)


def solve_one(task_num: int, time_budget_s: float = 300.0) -> dict:
    t0 = time.time()
    task = core.load_task(task_num)
    out_path = BEST_DIR / f"task{task_num:03d}.onnx"

    best_model = None
    best_cost  = float("inf")
    best_name  = None

    # --- Phase 1: primitives ---
    for name, model in _all_candidates(task):
        if time.time() - t0 > time_budget_s * 0.2:
            break
        try:
            ok, p, n, _ = core.try_network_on_task(
                model, task, include_arc_gen=True, early_exit=True)
            if not ok:
                continue
            score = core.score_model(model)
            if score is None:
                continue
            cost = sum(score)
            if cost < best_cost:
                best_model, best_cost, best_name = model, cost, name
                if best_cost <= 36_100:
                    break
        except Exception:
            continue

    # --- Phase 2: Conv training ---
    if best_cost > 36_100:
        remaining = time_budget_s - (time.time() - t0)
        if remaining > 5.0:
            try:
                result = trainer2.train_task(task, rng_seed=0,
                                             time_budget_s=remaining,
                                             per_attempt_s=50.0)
                if result is not None:
                    m, cost, name = result
                    ok, p, n, _ = core.try_network_on_task(
                        m, task, include_arc_gen=True, early_exit=True)
                    if ok and cost < best_cost:
                        best_model, best_cost, best_name = m, cost, name
            except Exception:
                pass

    elapsed = time.time() - t0
    if best_model is None:
        return {"task": task_num, "status": "unsolved", "elapsed": elapsed}

    try:
        onnx.save(best_model, str(out_path))
        pts = core.points_for(best_cost)
        print(f"  task{task_num:03d}: {best_name:<32} cost={best_cost:<8} pts={pts:.2f} ({elapsed:.1f}s)")
        return {"task": task_num, "status": "solved", "name": best_name,
                "cost": best_cost, "points": pts, "elapsed": elapsed}
    except Exception as e:
        return {"task": task_num, "status": "save_error", "error": str(e), "elapsed": elapsed}


def repack():
    files = sorted(BEST_DIR.glob("task*.onnx"))
    out_zip = BUILD_DIR / "submission.zip"
    count = 0
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for f in files:
            if f.stat().st_size <= core.FILESIZE_LIMIT:
                z.write(f, f.name)
                count += 1
    print(f"Packed {count} files → {out_zip}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start",  type=int, default=0,
                        help="Index into unsolved list (0-based)")
    parser.add_argument("--count",  type=int, default=9999)
    parser.add_argument("--budget", type=float, default=300.0)
    parser.add_argument("--repack", action="store_true")
    args = parser.parse_args()

    if args.repack:
        repack()
        return

    unsolved_path = BUILD_DIR / "unsolved_tasks.json"
    if not unsolved_path.exists():
        # Rebuild from best_onnx
        solved = set(int(f.stem[4:]) for f in BEST_DIR.glob("task*.onnx"))
        unsolved = [t for t in range(1, 401) if t not in solved]
    else:
        with open(unsolved_path) as f:
            unsolved = json.load(f)

    batch = unsolved[args.start: args.start + args.count]
    print(f"Training {len(batch)} tasks (index {args.start}..{args.start+len(batch)-1}), "
          f"{args.budget}s budget each ...")

    solved_new = 0
    total_pts  = 0.0
    for t in batch:
        r = solve_one(t, time_budget_s=args.budget)
        if r["status"] == "solved":
            solved_new += 1
            total_pts += r.get("points", 0)

    print()
    print("=" * 60)
    total_solved = len(list(BEST_DIR.glob("task*.onnx")))
    print(f"Newly solved: {solved_new}  |  Total solved: {total_solved}/400  |  "
          f"New pts: {total_pts:.2f}")

    if args.start == 0 and args.count >= len(unsolved):
        repack()


if __name__ == "__main__":
    main()
