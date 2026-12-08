"""Continue the two registered rotation arms concurrently on the local ten-core allocation."""
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

from switch_handoff_runtime import saved

ROOT=Path(__file__).resolve().parent
RUN=ROOT/"runs/rotation_exploration"
ARMS=tuple(a for a in (4,8) if not (RUN/f"one_over_{a}"/"paused.json").exists())


def read(p):
    return json.loads(p.read_text())


def write(path,data):
    tmp=path.with_suffix(".parallel-part")
    tmp.write_text(json.dumps(data,indent=2)+"\n")
    tmp.replace(path)


def folder(arm):
    return RUN/f"one_over_{arm}"


def completed(arm):
    p=folder(arm)/"comparison.json"
    if not p.exists():return None
    doc=read(p)
    assert doc["iterations"]==120 and doc["scenes"]==100
    label=f"one_over_{arm}"
    scores=read(RUN/f"evaluation_{label}.json")["rows"]
    baseline=read(RUN/"evaluation_dp.json")["rows"]
    assert len(scores)==100 and [r["seed"] for r in scores]==[r["seed"] for r in baseline]
    result=dict(success=sum(r["success"] for r in scores),
                rescued=sum(r["success"] and not b["success"] for r,b in zip(scores,baseline)),
                lost=sum(not r["success"] and b["success"] for r,b in zip(scores,baseline)))
    assert doc["arms"][label]==result and saved(folder(arm)/"latest.pt")==120
    return result


def switch(launcher,learner,target):
    ck=folder(4)/"latest.pt"
    assert read(RUN/"selection.json")["selected_divisors"]==list(ARMS)
    assert saved(RUN/"shared_warmup/latest.pt")==10 and (RUN/"evaluation_starts.pt").is_file()
    assert read(RUN/"evaluation_dp.json")["scenes"]==100
    marker=RUN/"parallel_cutover.json"
    while True:
        assert int((RUN/"launcher.pid").read_text())==launcher
        assert os.getpgid(learner)==os.getpgid(launcher)==launcher
        assert b'launch_rotation_exploration.sh' in Path(f'/proc/{launcher}/cmdline').read_bytes()
        assert b'rotation_exploration.py' in Path(f'/proc/{learner}/cmdline').read_bytes().split(b'\0')
        assert Path(f'/proc/{learner}/cwd').resolve()==ROOT
        it=saved(ck)
        metrics=folder(4)/"updates"/f"{it:04}.json"
        if it>=target and metrics.is_file() and read(metrics)["iteration"]==it:break
        time.sleep(3)
    os.killpg(launcher,signal.SIGTERM)
    from switch_handoff_runtime import is_live
    for _ in range(50):
        if not is_live(learner) and not is_live(launcher):break
        time.sleep(.2)
    assert not is_live(learner) and not is_live(launcher)
    write(marker,dict(saved_iteration=it,old_launcher=launcher,old_learner=learner))


def expand(pid,cpus):
    # Pin existing engine/renderer threads, including the learner.
    children=Path(f"/proc/{pid}/task/{pid}/children").read_text().split()
    for p in [str(pid),*children]:
        for t in Path(f"/proc/{p}/task").glob("*"):
            try:os.sched_setaffinity(int(t.name),cpus)
            except ProcessLookupError:pass


def main():
    coordinator=open("/tmp/foresight_parallel_arms_manager.lock","a")
    fcntl.flock(coordinator,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if not (RUN/"parallel_cutover.json").exists():switch(*map(int,sys.argv[1:4]))
    legacy_lock=open("/tmp/foresight_wrench_rotate_exploration.lock","a")
    fcntl.flock(legacy_lock,fcntl.LOCK_EX)
    cpus=sorted(os.sched_getaffinity(0))[:10]
    assert len(cpus)==10
    (RUN/"launcher.pid").write_text(str(os.getpid())+"\n")
    results={}
    running={}
    attempts={arm:0 for arm in ARMS}
    allocated={}
    errors={}
    while True:
        for arm,proc in list(running.items()):
            rc=proc.poll()
            if rc is None:continue
            del running[arm]
            result=completed(arm)
            if result is not None:results[arm]=result
            elif attempts[arm]>=3:errors[arm]=rc
        for arm in ARMS:
            if arm in running or arm in results or arm in errors:continue
            result=completed(arm)
            if result is not None:
                results[arm]=result
                continue
            cores=cpus[:5] if arm==4 else cpus[5:]
            if len(ARMS)==1 or results or errors:cores=cpus
            folder(arm).mkdir(exist_ok=True)
            with (folder(arm)/"parallel.log").open("ab") as log:
                running[arm]=subprocess.Popen(["taskset","-c",",".join(map(str,cores)),sys.executable,
                     "-B","-u","rotation_exploration.py","--arm",str(arm)],cwd=ROOT,
                     stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
            attempts[arm]+=1
            allocated[arm]=cores
        if len(running)==1 and (results or errors):
            arm,proc=next(iter(running.items()))
            if allocated[arm]!=cpus:
                if proc.poll() is None:expand(proc.pid,cpus)
                allocated[arm]=cpus
        write(RUN/"status.json",dict(stage="parallel_training" if running else ("failed" if errors else "complete"),
              pid=os.getpid(),arms={str(a):dict(pid=p.pid,cpus=allocated[a],attempt=attempts[a]) for a,p in running.items()},
              completed=list(results),errors=errors))
        if results:
            write(RUN/"comparison.json",dict(dp=read(RUN/"evaluation_dp.json")["success"],scenes=100,
                       iterations=120,arms={f"one_over_{a}":r for a,r in results.items()}))
        if not running:break
        time.sleep(15)
    if errors:raise RuntimeError(f"Arm exits: {errors}")


if __name__=="__main__":
    try:main()
    except BaseException:
        write(RUN/"parallel_manager_error.json",dict(error=traceback.format_exc()))
        raise
