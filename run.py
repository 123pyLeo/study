"""Training, evaluation, and environment probes for the ForeSight reproduction."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from foresight.core import Phase, save_json, load_weights
from foresight.pipeline import train, evaluate, build_backend, vision, agent, signature, validate
from foresight.ppo import rollout

ROOT=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser()
    p.add_argument("command",choices=["train","eval","probe"])
    p.add_argument("--backend",default="toy",help="toy, wrench-dp, wrench-pi0 or module:factory")
    p.add_argument("--config",type=Path,default=ROOT/"configs/smoke.json")
    p.add_argument("--out",type=Path,default=ROOT/"runs/smoke")
    p.add_argument("--device",default="cpu")
    p.add_argument("--baseline",action="store_true",help="eval with only the frozen base policies")
    p.add_argument("--seeds",type=int,nargs="+",default=[4964200,4964201],help="probe scene seeds")
    args=p.parse_args()
    cfg=json.loads(args.config.read_text())
    validate(cfg)
    dest=args.out.resolve()
    if not dest.is_relative_to(Path("/oss/data")):
        p.error("Save checkpoints and results under /oss/data")
    device=torch.device(args.device)
    torch.set_num_threads(int(cfg.get("torch_threads",1)))
    if args.command=="train":
        result=train(cfg,args.backend,dest,device)
    else:
        b=build_backend(args.backend,cfg)
        env=b.env()
        try:
            if args.command=="probe":
                rows=[]
                for seed in args.seeds:
                    env.reset(seed)
                    rng=np.random.default_rng(seed)
                    phases=[]
                    for phase in Phase:
                        # Replay the first action from the saved start to check exact state restore.
                        snap=env.snapshot()
                        before=env.observe()
                        env.restore(snap,rng_seed=seed)
                        after=env.observe()
                        if not np.allclose(before.proprio,after.proprio,atol=1e-6):
                            raise AssertionError("Proprio state changed after restore")
                        tr=rollout(env,b.base,phase,rng,cfg["alpha"])
                        phases.append(dict(phase=phase.name,success=tr.success))
                        if not tr.success:break
                    rows.append(dict(seed=seed,phases=phases))
                result={"backend":args.backend,"rows":rows}
                save_json(dest/"probe.json",result)
            else:
                agents=None;enc=None
                if not args.baseline:
                    registered=json.loads((dest/"experiment.json").read_text())
                    if registered["fingerprint"]!=signature(cfg,args.backend):
                        raise ValueError("Match the eval config and backend to the trained run")
                    enc=vision(cfg).to(device).eval().requires_grad_(False)
                    agents={}
                    for phase in Phase:
                        model=agent(cfg,enc,device)
                        model.load_state_dict(load_weights(dest/phase.name.lower()/"residual.pt")["model"])
                        agents[phase]=model.eval()
                result=evaluate(env,b.base,cfg,agents,enc)
                save_json(dest/("eval_base.json" if args.baseline else "eval_reload.json"),result)
        finally:env.close()
    print(json.dumps(result if args.command=="probe" else {k:v for k,v in result.items() if k!="rows"},indent=2))

if __name__=="__main__":main()
