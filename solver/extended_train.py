"""Extended training: only on tasks not yet solved. Longer time budget, larger nets."""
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


def _solved_tasks() -> set[int]:
    return {int(p.stem[4:]) for p in ONNX_DIR.glob("*.onnx")}


def _solve_one(task_num: int) -> dict:
    from . import core, trainer
    try:
        task = core.load_task(task_num)
    except Exception as e:
        return {"task": task_num, "ok": False, "error": str(e)}
    learned = trainer.train_task(task, time_budget_s=50.0)
    if learned is None:
        return {"task": task_num, "ok": False}
    lm, lc, lname = learned
    onnx.save(lm, str(ONNX_DIR / f"task{task_num:03d}.onnx"))
    if not core.check_file(ONNX_DIR / f"task{task_num:03d}.onnx"):
        return {"task": task_num, "ok": False, "error": "size"}
    return {"task": task_num, "ok": True, "name": lname, "cost": lc,
            "points": core.points_for(lc)}


def main(workers: int = 4, time_limit_min: float = 35.0):
    start = time.time()
    solved_now = _solved_tasks()
    remaining = [n for n in range(1, 401) if n not in solved_now]
    print(f"{len(solved_now)} already solved, {len(remaining)} remaining. Workers={workers}")

    new_solved = []
    with mp.Pool(workers) as pool:
        for res in pool.imap_unordered(_solve_one, remaining):
            elapsed = time.time() - start
            if res.get("ok"):
                new_solved.append(res)
                print(f"[{elapsed:6.1f}s] task{res['task']:03d}: {res['name']:<22} cost={res['cost']:<8} pts={res['points']:.2f} (+1 = {len(new_solved)} new)", flush=True)
            if elapsed > time_limit_min * 60:
                print(f"[{elapsed:.1f}s] Time limit — stopping.")
                pool.terminate()
                break

    # Repack zip
    SUBMISSION_ZIP.unlink(missing_ok=True)
    with zipfile.ZipFile(SUBMISSION_ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(ONNX_DIR.glob("*.onnx")):
            z.write(p, arcname=p.name)

    total = len(_solved_tasks())
    print(f"\nAfter extended training: {total} total tasks")


if __name__ == "__main__":
    main()
