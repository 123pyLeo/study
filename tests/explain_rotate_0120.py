"""Matched, fixed-start diagnostic for the rotation collapse. No training."""
from collections import Counter
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/"tests"))
import numpy as np
import torch
from evaluate_saved_rotate import restored
from foresight.backends import WrenchDP,ACTION_SCALE
from foresight.core import Phase,save_json,load_weights
from foresight.parallel import ActorPool,Collector
from foresight.pipeline import vision,agent

r=ROOT/"runs/wrench_dp_parallel_launch"
out=r/"rotate/regression_diagnosis_0120.json"
cfg=json.loads((r/"experiment.json").read_text())["config"]
cached=load_weights(r/"rotate/heldout_rotation_bank_100.pt")
reference=json.loads((r/"rotate/heldout_rotation_update_0120.json").read_text())["rows"]
assert [s for s,_ in cached]==[x["seed"] for x in reference]
# Prespecified contiguous batch, with five reproduced baseline-to-residual regressions.
rows=reference[20:30]; bank=[(s,restored(p)) for s,p in cached[20:30]]
torch.set_num_threads(1)
workers=len(bank);ids=list(range(workers))
pool=ActorPool(cfg,workers)
try:
    dev=torch.device("cuda:0")
    c=Collector(pool,WrenchDP(cfg).to(dev),workers,workers)
    enc=vision(cfg).to(dev).eval().requires_grad_(False)
    m=agent(cfg,enc,dev).eval()
    ck=load_weights(r/"rotate/checkpoints/iteration0120.pt")
    assert ck["iteration"]==120;m.load_state_dict(ck["model"]);del ck
    result=dict(update=120,seeds=[s for s,_ in bank],modes={},
                learned_exploration_std=m.log_std.detach().exp().cpu().tolist())
    # Keep the base diffusion RNG stream identical across conditions. Only
    # add/remove the residual or the original per-control-step exploration.
    for mode in ("base","initial_noise_only","residual_120","without_residual_xyz","without_residual_rotation"):
        rngs=[np.random.default_rng(s) for s,_ in bank]
        noise=[np.random.default_rng(s+15_000_000) for s,_ in bank]
        diag={};delta=[]
        def hook(live,a,policy):
            if mode=="initial_noise_only":
                eps=np.stack([noise[i].normal(size=7) for i in live]).astype(np.float32)*np.exp(-2)
                policy=np.clip(a+cfg["alpha"]*np.tanh(eps),-1,1)
            elif mode=="without_residual_xyz":
                policy=policy.copy();policy[:,:3]=a[:,:3]
            elif mode=="without_residual_rotation":
                policy=policy.copy();policy[:,3:6]=a[:,3:6]
            delta.extend((policy-a)*ACTION_SCALE)
            return policy
        c.cmd("restore",ids,[(p,s) for s,p in bank])
        net=m if mode not in ("base","initial_noise_only") else None
        got=c.wave(Phase.ROTATE,ids,rngs,cfg["alpha"],net,enc,action_hook=hook,diagnostic=diag)
        d=np.stack(delta)
        report=dict(success=sum(t.success for t in got),reasons=dict(Counter(i["reason"] for i in diag.values())),
            applied_abs_mean_xyz_mm=(np.abs(d[:,:3]).mean(axis=0)*1000).tolist(),
            applied_abs_mean_rotation_deg=np.degrees(np.abs(d[:,3:6]).mean(axis=0)).tolist(),
            median_ticks=float(np.median([v["ticks"] for v in diag.values()])),
            rows=[dict(seed=s,**diag[i]) for i,(s,_) in enumerate(bank)])
        if mode in ("base","residual_120"):
            key="dp" if mode=="base" else "foresight"
            report["matched_original_outcomes"]=sum(t.success==x[key] for t,x in zip(got,rows))
        result["modes"][mode]=report
        save_json(out,result)
        print(mode,report["success"],report["reasons"],report["median_ticks"],flush=True)
finally:
    pool.close()
