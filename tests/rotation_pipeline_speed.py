"""Matched full-episode benchmark of scheduling changes on the local rotation learner."""
import hashlib
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import rotation_exploration as e

OUT=e.OUT/"pipeline_speed.json"
MODES={"standard":({},False),"overlap":({"overlap":True},False),"refill":({"overlap":True},True)}


def digest(ep):
    h=hashlib.sha256()
    for items in (ep.features,ep.latent):
        h.update(e.torch.stack(items).contiguous().numpy().tobytes())
    for i in (0,1):
        h.update(e.torch.stack([s[i] for s in ep.states]).contiguous().numpy().tobytes())
    h.update(e.np.asarray([ep.logp,ep.values]).tobytes())
    return dict(steps=len(ep.features),success=ep.success,reward=ep.reward,trace=h.hexdigest())


def benchmark(c,enc,agent,starts,warm,mode):
    kw,refill=MODES[mode]
    pid=e.read(e.OUT/"status.json")["pid"]
    assert b"rotation_exploration.py" in Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    watchdog=subprocess.Popen(["bash","-c",'sleep 150; kill -CONT "$1" 2>/dev/null',"_",str(pid)],
                              start_new_session=True)
    specs=[("restore",(snap,s),e.np.random.default_rng(s)) for s,snap in starts]
    try:
        os.kill(pid,signal.SIGSTOP)
        e.torch.cuda.synchronize()
        t=time.monotonic()
        episodes=c.collect(e.PHASE,specs,e.CFG["alpha"],agent=agent,encoder=enc,stochastic=not warm,
                           warmup=warm,collect=True,refill=refill,**kw)
        e.torch.cuda.synchronize()
        elapsed=time.monotonic()-t
    finally:
        os.kill(pid,signal.SIGCONT)
        os.killpg(watchdog.pid, signal.SIGTERM)
        watchdog.wait()
    return dict(seconds=elapsed,steps=sum(len(ep.features) for ep in episodes),
                rows=[digest(ep) for ep in episodes])


def main():
    e.torch.set_num_threads(1)
    pool=e.ActorPool(e.CFG,10)
    try:
        c=e.Collector(pool,e.WrenchDP(e.CFG).to(e.DEVICE),10,10)
        enc=e.vision(e.CFG).to(e.DEVICE).eval().requires_grad_(False)
        agent=e.agent(e.CFG,enc,e.DEVICE).eval()
        ck=e.load_weights(e.ORIGINAL/"rotate/checkpoints/iteration0120.pt")
        agent.load_state_dict(ck["model"])
        del ck
        with e.torch.no_grad(): agent.log_std.fill_(-2-math.log(4))
        raw=e.load_weights(e.ORIGINAL/"start_banks.pt")[str(int(e.PHASE))][:30]
        starts=[(s,e.restored(v)) for s,v in raw]
        ids=list(range(10))
        for size in sorted({snap.size for _,snap in starts}):
            s,snap=next(pair for pair in starts if pair[1].size==size)
            c.cmd("restore",ids,[(snap,s)]*10); obs=c.cmd("observe",ids)
        with e.torch.inference_mode():
            c.base.chunks(e.PHASE,obs,[e.np.random.default_rng(s) for s,_ in starts[:10]])
            _,feat=enc(e.torch.from_numpy(e.np.stack([o.rgb[-1] for o in obs])).to(e.DEVICE))
            agent(feat.float()[:,None])
        report={"seeds":[s for s,_ in starts],"runs":{}}
        # Reverse the standard / overlap timing order between warmup and joint PPO.
        for warm,order in ((False,("standard","overlap","refill")),(True,("refill","overlap","standard"))):
            phase="warmup" if warm else "joint"
            runs=report["runs"][phase]={}
            for mode in order:
                runs[mode]=benchmark(c,enc,agent,starts,warm,mode)
                print(phase,mode,round(runs[mode]["seconds"],2),runs[mode]["steps"],flush=True)
                e.save_json(OUT,report)
        selected={}
        for phase,runs in report["runs"].items():
            base=runs["standard"]
            qualified=[mode for mode,result in runs.items()
                       if result["rows"]==base["rows"] and result["seconds"]<.95*base["seconds"]]
            selected[phase]=min(qualified,key=lambda mode:runs[mode]["seconds"]) if qualified else "standard"
        report["selected"]=selected
        e.save_json(OUT,report)
    finally:pool.close()

if __name__=="__main__":main()
