"""Audit raw simulation logs, export paired results and standalone annotated replays."""
import csv
import hashlib
import json
import math
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from nav.evaluate import report
from nav.replay import write_replay


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(name, rows):
    with (output / name).open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def verify(folder, task, row, mode):
    trace = list(map(json.loads, (folder / "rounds.jsonl").read_text(encoding="utf8").splitlines()))
    assert read(folder / "task.json") == task
    assert len(trace) <= 30 and row["termination"] in ("stop", "step_budget", "call_budget")
    fired = []
    for index, step in enumerate(trace):
        diagnostic = step["strategy_diagnostics"]
        assert diagnostic["mode"] == mode
        assert diagnostic["plan"][0] == step["action"]
        if index:
            assert step["before_pose"] == trace[index-1]["after_pose"]
        for req in step["requests"]:
            assert digest(folder / req["image"]) == digest(folder / step["before_frame"])
        if diagnostic["trigger"]:
            fired.append(index)
    here = trace[-1]["after_pose"]["position"]
    goal = task["target"]["position"]
    dist = math.hypot(here["x"]-goal["x"], here["z"]-goal["z"])
    assert row["success"] == (trace[-1]["action"] == "STOP" and dist <= 1)
    assert row["model_calls"] == sum(len(step["requests"]) for step in trace) <= 30
    if mode.startswith("dense"):
        assert len(trace) == row["model_calls"]
    repeats = sum(any(x["feedback"] == "blocked" for x in trace[i:i+3]) for i in fired)
    return dict(row, triggers=len(fired), repeat3=repeats)


output = Path("independent_results")
output.mkdir(exist_ok=True)
episodes = []
summary = []
cases = {}
with ZipFile(output / "raw.zip", "w", ZIP_DEFLATED) as archive:
    for run in sorted(Path("runs").glob("independent-*")):
        if not (run / "aggregate.json").exists():
            continue
        _, mode, split = run.name.split("-", 2)
        manifest = read(run / "manifest.json")
        assert manifest["strategy_sha256"] == digest(Path("strategies/independent.py"))
        tasks = read(Path(manifest["task_manifest"]))["tasks"]
        assert len(tasks) == (8 if split == "development" else 24)
        assert [t["id"] for t in tasks] == manifest["task_ids"]
        rows = []
        for task, row in zip(tasks, report(run), strict=True):
            folder = run / task["id"]
            data = verify(folder, task, row, mode)
            rows.append(data)
            episodes.append(dict(split=split, mode=mode, **data))
            if mode == "event" and split == "formal-30":
                label = "recovery" if data["success"] else "failed_repair" if data["triggers"] else "no_trigger"
                if label not in cases and (data["triggers"] or not data["success"]):
                    cases[label] = task["id"]
                    write_replay(folder, output / (label+".html"))
        for file in run.rglob("*"):
            if file.suffix in {".csv", ".jsonl", ".json"}:
                archive.write(file, file.relative_to("runs"))
        totals = {key:sum(r[key] for r in rows) for key in (
            "success", "invalid_actions", "blocked_actions", "model_calls", "early_stop", "triggers", "repeat3")}
        summary.append(dict(split=split, mode=mode, tasks=len(rows),
                            mean_path=round(sum(r["path_m"] for r in rows)/len(rows), 3), **totals))
save("episodes.csv", episodes)
save("summary.csv", summary)
print(cases)
