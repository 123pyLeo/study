"""Apply a measured collector width once the active warmup has saved its weights."""
import fcntl
import json
import os
from pathlib import Path
import signal
import time

from switch_handoff_runtime import saved, is_live

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "runs/rotation_exploration"


def read(name):
    return json.loads((OUT / name).read_text())


def write(name, **data):
    path = OUT / name
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    os.replace(tmp, path)


def apply():
    report = read("worker_speed.json")["results"]
    assert set(report) == {"4", "8", "10"}
    assert all(v["per_scene_steps"] == report["4"]["per_scene_steps"] for v in report.values())
    width = int(max(report, key=lambda w: report[w]["steps_per_second"]))
    if width == 4:
        write("worker_change.json", state="kept_four", workers=4)
        return
    launcher = int((OUT / "launcher.pid").read_text())
    old = read("status.json")["pid"]
    stage = read("status.json")
    assert stage["arm"] == "shared_warmup" and os.getpgid(old) == launcher
    cmd = Path(f"/proc/{old}/cmdline").read_bytes().split(b"\0")
    assert b"rotation_exploration.py" in cmd and Path(f"/proc/{old}/cwd").resolve() == ROOT
    target = ((stage["iteration"] + 4) // 5) * 5
    write("worker_settings.json", workers=width)
    write("worker_change.json", state="waiting_for_checkpoint", target=target, old=old, workers=width)
    ck = OUT / "shared_warmup/latest.pt"
    while is_live(old):
        if ck.exists():
            committed = saved(ck)
            metrics = OUT / "shared_warmup/updates" / f"{committed:04}.json"
            if committed >= target and metrics.exists() and json.loads(metrics.read_text())["iteration"] == committed:
                break
        time.sleep(2)
    if is_live(old):
        # The learner checkpoint is already committed. The existing launcher's retry
        # resumes it. Stop its children too so their render contexts are released.
        kids = Path(f"/proc/{old}/task/{old}/children").read_text().split()
        assert all(os.getpgid(int(k)) == launcher for k in kids)
        os.kill(old, signal.SIGTERM)
        for kid in kids:
            try:
                os.kill(int(kid), signal.SIGTERM)
            except ProcessLookupError:
                pass
    for _ in range(180):
        active = OUT / "active_workers.json"
        if active.exists():
            data = read("active_workers.json")
            new = data["pid"]
            stage = read("status.json")
            if (new != old and is_live(new) and data["workers"] == width and stage.get("pid") == new
                    and stage.get("stage") == "training" and stage["iteration"] > target):
                children = Path(f"/proc/{new}/task/{new}/children").read_text().split()
                if len(children) >= width:
                    write("worker_change.json", state="running", workers=width, pid=new,
                          saved_iteration=saved(ck), resumed_iteration=stage["iteration"])
                    return
        time.sleep(2)
    raise RuntimeError("No resumed learner verified")


if __name__ == "__main__":
    with open("/tmp/foresight_rotate_collector_width.lock","w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            apply()
        except BaseException as exc:
            write("worker_change.json", state="failed", detail=repr(exc))
            raise
