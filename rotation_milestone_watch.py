"""Archive each ten-round boundary and schedule a single local evaluator."""
import fcntl
import os
import shutil
import subprocess
import sys
import time
import traceback

from parallel_rotation_arms import ROOT, RUN, ARMS, read, write, completed
from switch_handoff_runtime import saved


def archive(arm,it):
    folder=RUN/f"one_over_{arm}"
    path=folder/"milestones"/f"{it:04d}"/"checkpoint.pt"
    if path.exists():return True
    ck=folder/"latest.pt"
    if not ck.exists():return False
    current=saved(ck)
    if current < it:return False
    if current > it:raise RuntimeError(f"Missing checkpoint for {arm=} {it=}, current {current}")
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".copying")
    shutil.copyfile(ck,tmp)
    assert saved(tmp)==it
    tmp.replace(path)
    return True


def shared_reference():
    from foresight.core import load_weights
    ck=load_weights(RUN/"shared_warmup/latest.pt")
    assert ck["iteration"]==10 and ck["divisor"] is None
    for key in ("mean.weight","mean.bias"):
        assert ck["model"][key].count_nonzero().item()==0
    baseline=read(RUN/"evaluation_dp.json")
    bank=load_weights(RUN/"evaluation_starts.pt")
    assert [s for s,_ in bank]==[r["seed"] for r in baseline["rows"]]
    assert len(bank)==100 and baseline["success"]==sum(r["success"] for r in baseline["rows"])
    return dict(iteration=10,source="shared warmup, exactly zero residual; reused evaluation_dp.json",
                scenes=100,dp=baseline["success"],success=baseline["success"],rescued=0,lost=0)


def run():
    lock=open("/tmp/wrench_rotation_milestone_eval.lock","a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    shared=shared_reference()
    report={"shared_10":shared,"arms":{str(arm):{} for arm in ARMS}}
    if (RUN/"milestone_results.json").exists():
        report=read(RUN/"milestone_results.json")
    write(RUN/"milestone_results.json",report)
    proc=None
    active=None
    failures={}
    archived=set()
    while True:
        ready=[]
        for it in range(20,121,10):
            for arm in ARMS:
                key=(arm,it)
                if arm == 4 and it in (50,60) and not (RUN/f"one_over_{arm}"/"milestones"/f"{it:04d}"/"checkpoint.pt").exists() and saved(RUN/f"one_over_{arm}"/"latest.pt") > it:
                    continue
                if key not in archived:
                    if not archive(arm,it):continue
                    archived.add(key)
                if str(it) in report["arms"][str(arm)]:continue
                if it==120:
                    # Each training process already evaluates its final checkpoint.
                    result=completed(arm)
                    if result is None:continue
                    result=dict(**result,dp=shared["dp"],scenes=100)
                else:
                    f=RUN/f"one_over_{arm}/milestones/{it:04d}/result.json"
                    if not f.exists():
                        ready.append(key)
                        continue
                    result=read(f)
                    assert result["inputs"]["arm"]==arm and result["inputs"]["iteration"]==it
                    assert len(result["rows"])==result["scenes"]==100
                report["arms"][str(arm)][str(it)]={k:result[k] for k in ("success","dp","scenes","rescued","lost")}
                write(RUN/"milestone_results.json",report)
        if proc is not None and proc.poll() is not None:
            if proc.returncode!=0:
                failures[active]=failures.get(active,0)+1
                if failures[active]>=3:raise RuntimeError(f"Evaluation {active} failed three times; see eval.log")
            proc=None
            active=None
        if proc is None and ready:
            active=ready[0]
            arm,it=active
            log=RUN/f"one_over_{arm}/milestones/{it:04d}/eval.log"
            with log.open("ab") as stream:
                proc=subprocess.Popen([sys.executable,"-B","-u","rotation_milestone_eval.py",str(arm),str(it)],
                            cwd=ROOT,stdin=subprocess.DEVNULL,stdout=stream,stderr=stream)
        done=all("120" in report["arms"][str(a)] for a in ARMS) and not ready
        write(RUN/"milestone_status.json",dict(stage="complete" if done else "evaluating" if proc else "waiting",
              pid=os.getpid(),active=active,evaluator_pid=proc.pid if proc else None,
              pending=[k for k in ready if k!=active]))
        if done and proc is None:return
        time.sleep(15)


if __name__=="__main__":
    try:run()
    except BaseException:
        write(RUN/"milestone_error.json",dict(error=traceback.format_exc()))
        raise
