"""Move the local ForeSight learner onto the new label mode at a durable checkpoint."""
import datetime
import fcntl
import json
import os
from pathlib import Path
import pickletools
import shutil
import signal
import sys
import time
import zipfile

ROOT=Path(__file__).resolve().parent
RUN=ROOT/"runs/wrench_dp_parallel_launch"
ROT=RUN/"rotate"
CK=ROT/"latest.pt"
PROG=ROT/"progress.json"
STATE=RUN/"handoff_policy_changeover.json"
MODE="downstream_eval_residual_mean_v1"


def status(stage,**fields):
    tmp=STATE.with_suffix(".part")
    tmp.write_text(json.dumps(dict(stage=stage,pid=os.getpid(),label_policy=MODE,
                       time=datetime.datetime.now().isoformat(),**fields),indent=2)+"\n")
    os.replace(tmp,STATE)


def completed():
    return json.loads(PROG.read_text())["iteration"]


def saved(path):
    with zipfile.ZipFile(path) as z:
        name=next(n for n in z.namelist() if n.endswith("/data.pkl"))
        ops=list(pickletools.genops(z.read(name)))
    i=next(i for i,(_,arg,_) in reversed(list(enumerate(ops))) if arg=="iteration")
    return next(arg for op,arg,_ in ops[i+1:i+6] if op.name.startswith("BININT"))


def is_live(pid):
    p=Path(f"/proc/{pid}/stat")
    try:return p.read_text().rpartition(")")[2].split()[0] not in ("Z","X")
    except FileNotFoundError:return False


def correct_process(launcher,learner):
    if not is_live(launcher) or not is_live(learner):return False
    if os.getpgid(learner)!=launcher or os.getpgid(launcher)!=launcher:return False
    if (RUN/"launcher.pid").read_text().strip()!=str(launcher):return False
    cmd=Path(f"/proc/{learner}/cmdline").read_bytes().split(b"\0")
    return {b"run.py",b"train",b"--out",os.fsencode(RUN)}<=set(cmd)


def main():
    launcher,learner=map(int,sys.argv[1:3])
    if not correct_process(launcher,learner):
        raise RuntimeError("Did not find the registered local training process")
    started=saved(CK)
    # If a saved update is already a few minutes old, wait until the next
    # commit instead of discarding an update already collecting rollouts.
    target=started+(5 if time.time()-CK.stat().st_mtime>30 else 0)
    status("waiting_for_next_durable_checkpoint",learner=learner,
           latest_saved_at_request=started,target=target)
    while True:
        if not correct_process(launcher,learner):
            raise RuntimeError("Registered learner exited before changeover")
        try:
            it=saved(CK)
            if it>=target and it==completed():
                os.kill(learner,signal.SIGSTOP)
                if it==saved(CK)==completed():
                    break
                os.kill(learner,signal.SIGCONT)
        except (FileNotFoundError,zipfile.BadZipFile):
            pass
        time.sleep(2)
    stopped=True
    try:
        backup=ROT/"checkpoints"/f"iteration{it:04d}.pt"
        backup.parent.mkdir(exist_ok=True)
        if not backup.exists():
            tmp=backup.with_suffix(".part")
            shutil.copyfile(CK,tmp)
            assert saved(tmp)==it
            os.replace(tmp,backup)
        else:assert saved(backup)==it
        status("checkpoint_preserved",iteration=it,backup=str(backup))
        os.killpg(launcher,signal.SIGTERM)
        try:os.kill(learner,signal.SIGCONT)
        except ProcessLookupError:pass
        stopped=False
    finally:
        if stopped and is_live(learner):os.kill(learner,signal.SIGCONT)
    for _ in range(30):
        if not is_live(learner) and not is_live(launcher):break
        time.sleep(1)
    else:raise RuntimeError("Old learner did not exit")
    old=RUN/"launcher_exit.json"
    if old.exists():
        os.replace(old,RUN/f"launcher_before_label_switch_{it:04d}_exit.json")
    status("launching_updated_pipeline",iteration=it,backup=str(backup))
    log=os.open(RUN/f"launcher_labels_no_noise_{it:04d}.log",os.O_WRONLY|os.O_CREAT|os.O_APPEND,0o644)
    os.dup2(log,1)
    os.dup2(log,2)
    os.close(log)
    os.chdir(ROOT)
    os.execv("/usr/bin/bash",["bash",str(ROOT/"launch_parallel_wrench.sh")])


if __name__=="__main__":
    with open("/tmp/foresight_dp_handoff_runtime_switch.lock","w") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:main()
        except Exception as e:
            status("error",message=str(e))
            raise
