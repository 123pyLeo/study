"""Test overlapping two full PPU batches, fixed CPU affinity and fixed batch grouping."""
from concurrent.futures import ThreadPoolExecutor
from copy import copy
import os
from pathlib import Path
import sys
import subprocess
import signal
from contextlib import contextmanager
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import rotation_exploration as e
from rotation_pipeline_speed import digest


@contextmanager
def isolated_timing():
    pid=e.read(e.OUT/"status.json")["pid"]
    assert b"rotation_exploration.py" in Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    guard=subprocess.Popen(["bash","-c",'sleep 100; kill -CONT "$1" 2>/dev/null',"_",str(pid)],start_new_session=True)
    try:
        os.kill(pid,signal.SIGSTOP)
        yield
    finally:
        os.kill(pid,signal.SIGCONT)
        os.killpg(guard.pid,signal.SIGTERM)
        guard.wait()


def main():
    # All graphics, model calls and both model threads share the original ten-core budget.
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:10])
    e.torch.set_num_threads(1)
    # Sampling 24-step prefixes makes this a throughput test; only the benchmark
    # changes the horizon. Each individual action/observation is retained for comparison.
    pool=e.ActorPool({**e.CFG,"horizons":[160,200,24]},20)
    try:
        base=e.WrenchDP(e.CFG).to(e.DEVICE)
        enc=e.vision(e.CFG).to(e.DEVICE).eval().requires_grad_(False)
        m=e.agent(e.CFG,enc,e.DEVICE).eval()
        m.load_state_dict(e.load_weights(e.ORIGINAL/"rotate/checkpoints/iteration0120.pt")["model"])
        with e.torch.no_grad():m.log_std.fill_(-2-e.math.log(4))
        groups=[]
        for offset in (0,10):
            view=copy(pool);view.workers=pool.workers[offset:offset+10]
            groups.append(e.Collector(view,base,10,10))
        raw=e.load_weights(e.ORIGINAL/"start_banks.pt")[str(int(e.PHASE))][:40]
        bank=[(s,e.restored(v)) for s,v in raw]
        # Prime precisely the actor/size combinations that will occur in either mode.
        for group in groups:
            for offset in range(0,40,10):
                group.cmd("restore",list(range(10)),[(v,s) for s,v in bank[offset:offset+10]])
                obs=group.cmd("observe",list(range(10)))
            with e.torch.inference_mode():
                base.chunks(e.PHASE,obs,[e.np.random.default_rng(s) for s,_ in bank[:10]])
                _,f=enc(e.torch.from_numpy(e.np.stack([o.rgb[-1] for o in obs])).to(e.DEVICE))
                m(f.float()[:,None])
        def wave(group,offset):
            specs=[("restore",(snap,s),e.np.random.default_rng(s)) for s,snap in bank[offset:offset+10]]
            return group.collect(e.PHASE,specs,e.CFG["alpha"],agent=m,encoder=enc,stochastic=True,collect=True)
        results=[]
        with ThreadPoolExecutor(max_workers=2) as executor:
            for parallel in (False,True,True,False):
                with isolated_timing():
                    e.torch.cuda.synchronize()
                    t=time.monotonic()
                    rows=[]
                    for start in (0,20):
                        if parallel:
                            fut=executor.submit(wave,groups[1],start+10)
                            rows.extend(wave(groups[0],start));rows.extend(fut.result())
                        else:
                            rows.extend(wave(groups[0],start));rows.extend(wave(groups[0],start+10))
                    e.torch.cuda.synchronize()
                    seconds=time.monotonic()-t
                signatures=[digest(ep) for ep in rows]
                results.append(dict(parallel=parallel,seconds=seconds,rows=signatures))
                del rows
                print(parallel,seconds,flush=True)
                e.save_json(e.OUT/"twobatch_speed.json",dict(cpu_cores=10,seeds=[s for s,_ in bank],runs=results))
    finally:pool.close()

if __name__=="__main__":main()
