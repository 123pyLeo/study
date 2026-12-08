"""Verify the current physical scene and PPU path before formal training."""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from foresight.backends import WrenchDP
from foresight.core import Phase,save_json
from foresight.parallel import ActorPool,Collector
from foresight.pipeline import vision,agent
from foresight.ppo import fit

p=argparse.ArgumentParser()
p.add_argument("--workers",type=int,default=10)
p.add_argument("--device",default="cuda:0")
p.add_argument("--out",type=Path,required=True)
a=p.parse_args()
cfg=json.loads((ROOT/"configs/paper.json").read_text())
torch.set_num_threads(1)
pool=ActorPool(cfg,a.workers)
try:
    dev=torch.device(a.device)
    base=WrenchDP(cfg).to(dev)
    c=Collector(pool,base,a.workers,a.workers)
    enc=vision(cfg).to(dev).eval().requires_grad_(False)
    m=agent(cfg,enc,dev).eval()
    ids=list(range(a.workers)); seeds=list(range(4964200,4964200+a.workers))
    if dev.type=="cuda":torch.cuda.reset_peak_memory_stats()
    c.cmd("reset",ids,seeds)
    ob=c.cmd("observe",ids)
    t=time.monotonic()
    single=base.chunk(Phase.GRASP,ob[0],np.random.default_rng(72))
    single_s=time.monotonic()-t
    t=time.monotonic()
    out=base.chunks(Phase.GRASP,ob,[np.random.default_rng(72+i) for i in ids])
    batch_s=time.monotonic()-t
    e=float(np.abs(single-out[0]).max())
    assert e < .001,e
    print("DP independent seeds and batched parity passed",e,flush=True)
    starts=time.monotonic()
    live=ids; rot=[]; rotated=[]
    rngs={i:np.random.default_rng(s) for i,s in enumerate(seeds)}
    counts={}
    for phase in Phase:
        if not live:break
        rs=c.wave(phase,live,[rngs[i] for i in live],cfg["alpha"],
                  m if phase is Phase.ROTATE else None,enc,
                  collect=phase is Phase.ROTATE,warmup=phase is Phase.ROTATE)
        print(phase.name,"completed",sum(r.success for r in rs),"/",len(live),flush=True)
        if phase is Phase.ROTATE:rot=rs; rotated=live
        live=[i for i,r in zip(live,rs) if r.success]
        counts[phase.name]=len(live)
    if not rot:raise AssertionError("No real episode reached rotate")
    old=m.critic.weight.detach().clone()
    m.train()
    loss=fit(m,torch.optim.AdamW(m.parameters(),lr=cfg["ppo_lr"]),rot,
             {**cfg,"ppo_epochs":1,"sequence_batch":2},np.random.default_rng(19),warmup=True)
    assert not torch.equal(old,m.critic.weight)
    save_json(a.out,dict(workers=a.workers,device=str(dev),dp_single_s=single_s,dp_batch_s=batch_s,
      max_action_error=e,episodes=len(ids),phase_success=counts,rotate_reached=[seeds[i] for i in rotated],
      full_success_seeds=[seeds[i] for i in live],ppo_loss=loss,wall_s=time.monotonic()-starts,
      peak_gib=torch.cuda.max_memory_reserved()/2**30 if dev.type=="cuda" else None))
finally:
    pool.close()
