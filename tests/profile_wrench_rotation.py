"""Component timings, using a real successful DP handoff on a spare CPU core."""
import json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from foresight.backends import WrenchDP,WrenchEnv
from foresight.core import Phase,save_json
from foresight.pipeline import vision,agent
from foresight.ppo import rollout

cfg=json.loads((ROOT/"configs/wrench_dp_parallel.json").read_text())
torch.set_num_threads(1)
base=WrenchDP(cfg).to("cuda:0")
env=WrenchEnv(cfg)
rng=np.random.default_rng(4964200)
try:
    env.reset(4964200)
    for p in (Phase.GRASP,Phase.MOVE_INSERT):
        assert rollout(env,base,p,rng,cfg["alpha"]).success,p
    enc=vision(cfg).to("cuda:0").eval().requires_grad_(False)
    m=agent(cfg,enc,torch.device("cuda:0")).eval()
    metrics={}
    for name,call in [("observe_wrist",env.observe_wrist),("observe_both",env.observe)]:
        call()
        start=time.monotonic()
        for _ in range(15):call()
        metrics[name+"_ms"]=1000*(time.monotonic()-start)/15
    snap=env.snapshot()
    timing={}
    def wrap(obj,name):
        fun=getattr(obj,name)
        def timed(*args,**kwargs):
            if name in ("chunk","forward"):torch.cuda.synchronize()
            t=time.monotonic()
            y=fun(*args,**kwargs)
            if name in ("chunk","forward"):torch.cuda.synchronize()
            x=timing.setdefault((type(obj).__name__,name),[0.,0])
            x[0]+=time.monotonic()-t;x[1]+=1
            return y
        setattr(obj,name,timed)
    for obj,n in [(env,"observe"),(env,"step"),(base,"chunk"),(enc,"forward"),(m,"forward")]:wrap(obj,n)
    env.restore(snap)
    r=rollout(env,base,Phase.ROTATE,rng,cfg["alpha"],m,enc,warmup=True)
    metrics.update(rotation_success=r.success,timings={'.'.join(k):dict(seconds=v[0],calls=v[1]) for k,v in timing.items()})
    save_json(ROOT/"runs/wrench_dp_parallel_launch/component_profile.json",metrics)
    print(json.dumps(metrics,indent=2))
finally:env.close()
