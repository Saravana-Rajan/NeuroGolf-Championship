"""End-to-end verification of the packaged submission.zip.

Re-opens the zip, validates each ONNX file passes its full task (train+test+arc-gen),
re-scores it via onnx_tool, and reports the predicted total points plus any anomalies.
"""
import json
import pathlib
import tempfile
import zipfile

import onnx

from . import core


BUILD_DIR = pathlib.Path(__file__).resolve().parents[1] / "build"
SUBMISSION_ZIP = BUILD_DIR / "submission.zip"


def main():
    assert SUBMISSION_ZIP.exists(), f"Missing {SUBMISSION_ZIP}"
    results = []
    total_points = 0.0
    with zipfile.ZipFile(SUBMISSION_ZIP) as z:
        names = sorted(z.namelist())
        print(f"Zip contains {len(names)} files")
        for name in names:
            assert name.startswith("task") and name.endswith(".onnx"), f"bad name: {name}"
            task_num = int(name[4:7])
            data = z.read(name)
            if len(data) > core.FILESIZE_LIMIT:
                print(f"  {name}: TOO BIG ({len(data)} > {core.FILESIZE_LIMIT})")
                continue
            # Write to temp file for onnx parsing
            tmp = tempfile.NamedTemporaryFile(suffix=".onnx", delete=False)
            tmp.write(data); tmp.close()
            try:
                model = onnx.load(tmp.name)
                task = core.load_task(task_num)
                ok, p, n, ff = core.try_network_on_task(model, task, include_arc_gen=True, early_exit=True)
                score = core.score_model(model)
                if score is None:
                    print(f"  {name}: INVALID SCORE"); continue
                cost = sum(score)
                pts = core.points_for(cost) if ok else 0.0
                total_points += pts
                status = "OK" if ok else f"FAIL at {p}/{n}"
                print(f"  {name}: {status:<12}  cost={cost:<7}  pts={pts:.3f}")
                results.append({"task": task_num, "ok": ok, "cost": cost, "points": pts, "file_bytes": len(data)})
            finally:
                pathlib.Path(tmp.name).unlink(missing_ok=True)

    print()
    print("=" * 60)
    print(f"Verified {len(results)} files")
    print(f"Predicted total public-leaderboard points: {total_points:.2f}")
    (BUILD_DIR / "verification.json").write_text(json.dumps({
        "total_points": total_points,
        "files": results,
    }, indent=2))


if __name__ == "__main__":
    main()
