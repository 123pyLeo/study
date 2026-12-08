"""Reuse the historical matched rotation benchmark for a frozen checkpoint."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from foresight.backends import WrenchDP,WrenchSnapshot
from foresight.core import Phase, load_weights, save_json, save_weights
from foresight.parallel import ActorPool, Collector, parallel_banks
from foresight.pipeline import agent, vision


def serialized(snap):
    return {k:(torch.from_numpy(v) if isinstance(v,np.ndarray) else
               [torch.from_numpy(a) for a in v] if k=="grip_transform" and v is not None else
               int(v) if isinstance(v,Phase) else v) for k,v in asdict(snap).items()}


def restored(d):
    return WrenchSnapshot(**{k:(v.numpy() if isinstance(v,torch.Tensor) else
                    tuple(i.numpy() for i in v) if k=="grip_transform" and v is not None else
                    Phase(v) if k=="phase" and v is not None else v) for k,v in d.items()})


def main():
    a=argparse.ArgumentParser()
    a.add_argument("--run",type=Path,required=True)
    a.add_argument("--checkpoint",type=Path,required=True)
    a.add_argument("--iteration",type=int,required=True)
    a.add_argument("--device",default="cuda:0")
    args=a.parse_args()
    source=args.run/"rotate"/"heldout_rotation_first_joint.json"
    reference=json.loads(source.read_text())
    assert reference["scenes"]==100 and len(reference["rows"])==100 and reference["stage"]=="ROTATE"
    seeds=[r["seed"] for r in reference["rows"]]
    cfg=json.loads((args.run/"experiment.json").read_text())["config"]
    workers=int(cfg["actors"])
    out=args.run/"rotate"/f"heldout_rotation_update_{args.iteration:04d}.json"
    progress=out.with_name(out.stem+"_progress.json")
    stable=args.run/"rotate"/"heldout_rotation_bank_100.pt"
    if out.exists():
        old=json.loads(out.read_text())
        assert old["scenes"]==100 and old["update"]==args.iteration
        print(out)
        return
    torch.set_num_threads(1)
    pool=ActorPool(cfg,workers)
    try:
        t0=time.monotonic()
        device=torch.device(args.device)
        b=WrenchDP(cfg).to(device)
        c=Collector(pool,b,workers,int(cfg["inference_batch"]))
        encoder=vision(cfg).to(device).eval().requires_grad_(False)
        m=agent(cfg,encoder,device).eval()
        payload=load_weights(args.checkpoint)
        assert payload["iteration"]==args.iteration
        m.load_state_dict(payload["model"])
        del payload
        checkpoint_sha=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
        if stable.exists():
            bank=[(s,restored(p)) for s,p in load_weights(stable)]
        else:
            save_json(progress,dict(stage="rebuilding_same_100_start_states",finished=0,total=100,update=args.iteration))
            rng=np.random.default_rng(cfg["seed"]+71)
            bank=parallel_banks(c,cfg,rng,base_seed=int(cfg["eval_seed_start"])+10000,goal=len(seeds))[Phase.ROTATE]
            # Never substitute a nearby start if physical reconstruction changes.
            assert [s for s,_ in bank]==seeds
            save_weights(stable,[(s,serialized(p)) for s,p in bank])
        assert [s for s,_ in bank]==seeds
        rows=[]
        if progress.exists():
            old=json.loads(progress.read_text())
            rows=old.get("rows",[])
            if rows:
                assert old["checkpoint_sha256"]==checkpoint_sha and [r["seed"] for r in rows]==seeds[:len(rows)]
        for j in range(len(rows),len(bank),workers):
            specs=[("restore",(snap,s),np.random.default_rng(s)) for s,snap in bank[j:j+workers]]
            ts=c.collect(Phase.ROTATE,specs,cfg["alpha"],agent=m,encoder=encoder)
            rows.extend(dict(seed=ref["seed"],dp=ref["dp"],foresight_early=ref["foresight"],
                             foresight=t.success) for ref,t in zip(reference["rows"][j:j+workers],ts))
            save_json(progress,dict(stage="scoring_checkpoint",finished=len(rows),total=100,
                      update=args.iteration,checkpoint_sha256=checkpoint_sha,rows=rows))
            print(f"Rotation {args.iteration}: {len(rows)}/100 evaluated",flush=True)
        save_json(out,dict(stage="ROTATE",update=args.iteration,scenes=len(rows),
            dp=sum(r["dp"] for r in rows),dp_foresight=sum(r["foresight"] for r in rows),
            update11_foresight=sum(r["foresight_early"] for r in rows),
            dp_only=sum(r["dp"] and not r["foresight"] for r in rows),
            foresight_only=sum(r["foresight"] and not r["dp"] for r in rows),
            checkpoint_sha256=checkpoint_sha,baseline_reused_from=source.name,
            existing_scene_ids_matched=True,wall_s=time.monotonic()-t0,rows=rows))
        print(out)
    finally:
        pool.close()


if __name__=="__main__":
    main()
