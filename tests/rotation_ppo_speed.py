"""Compare updates with/without a device-side trajectory cache on the same rotation data."""
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import time

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import rotation_exploration as e


def fingerprint(model):
    digest=hashlib.sha256()
    for value in model.state_dict().values():
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def main():
    torch.set_num_threads(1)
    workers=4
    pool=e.ActorPool(e.CFG,workers)
    try:
        c=e.Collector(pool,e.WrenchDP(e.CFG).to(e.DEVICE),workers,workers)
        enc=e.vision(e.CFG).to(e.DEVICE).eval().requires_grad_(False)
        torch.manual_seed(e.CFG["seed"])
        model=e.agent(e.CFG,enc,e.DEVICE).eval()
        with torch.no_grad():
            model.log_std.fill_(-2-math.log(4))
        initial={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        starts=e.load_weights(e.ORIGINAL/"start_banks.pt")[str(int(e.PHASE))][:16]
        specs=[("restore",(e.restored(raw),s),np.random.default_rng(s)) for s,raw in starts]
        start=time.monotonic()
        episodes=c.collect(e.PHASE,specs,e.CFG["alpha"],agent=model,encoder=enc,stochastic=True,collect=True)
        collection_s=time.monotonic()-start
    finally:
        pool.close()
    print("collected",len(episodes),sum(len(ep.features) for ep in episodes),flush=True)
    def one(mode, traces, warm=False):
        model.load_state_dict(initial)
        model.train()
        opt=torch.optim.AdamW(model.parameters(),lr=e.CFG["ppo_lr"])
        cfg={**e.CFG,"cache_ppo_sequences":mode}
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t=time.monotonic()
        loss=e.fit(model,opt,traces,cfg,np.random.default_rng(670),warmup=warm)
        torch.cuda.synchronize()
        return dict(cached=mode,seconds=time.monotonic()-t,loss=loss,weights=fingerprint(model),
                    peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30)
    for mode in (False,True):
        one(mode,episodes[:2])
    runs=[]
    for mode in (False,True,True,False):
        runs.append(one(mode,episodes))
        print(runs[-1],flush=True)
    warm=[one(mode,episodes[:4],True) for mode in (False,True)]
    paired=all(r["weights"]==runs[0]["weights"] and r["loss"]==runs[0]["loss"] for r in runs)
    warm_equal=warm[0]["weights"]==warm[1]["weights"] and warm[0]["loss"]==warm[1]["loss"]
    times={k:statistics.median(r["seconds"] for r in runs if r["cached"]==v)
           for k,v in (("original",False),("cache",True))}
    e.save_json(e.OUT/"ppo_cache_speed.json",dict(runs=runs,warmup=warm,median_seconds=times,
        same_joint_update=paired,same_warmup_update=warm_equal,
        use_cache=paired and warm_equal and times["cache"]<times["original"]*.95,
        scenes=len(episodes),steps=sum(len(ep.features) for ep in episodes),collection_seconds=collection_s))
if __name__=="__main__":
    main()
