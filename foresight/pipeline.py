"""Backward Foresight induction with offline, count-labelled handoff images."""
from __future__ import annotations
import hashlib
import importlib
import io
import json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader

from .core import Phase, HANDOFF_LABEL_POLICY, save_json, save_weights, load_weights, atomic_bytes
from .models import Foresight, Residual, Vision, binomial_nll
from .ppo import rollout, fit
from . import backends

def build_backend(name, cfg):
    builtins={"toy":backends.toy,"wrench-dp":backends.wrench_dp,"wrench-pi0":backends.wrench_pi0}
    if name in builtins:return builtins[name](cfg)
    mod, entry=name.split(":",1)
    return getattr(importlib.import_module(mod),entry)(cfg)

def validate(cfg):
    if cfg["terminal_mode"] not in ("foresight","binary"):raise ValueError(cfg["terminal_mode"])
    if not 0 < cfg["alpha"] <= 1:raise ValueError("Invalid residual scale")
    for k in ("handoffs","repeats","predictor_epochs","train_episodes_per_update","joint_iterations",
              "ppo_epochs","sequence_batch","bptt","start_bank","eval_episodes"):
        if not isinstance(cfg[k],int) or cfg[k]<1:raise ValueError(k)
    if cfg["handoffs"]<10:raise ValueError("At least 10 handoffs are needed for a train/validation/test split")
    if cfg["critic_warmup"]<0:raise ValueError("Negative warmup")
    # Only Grasp resets generate new scenes; later stages restore training-bank scenes.
    start, bank_cap=cfg["train_seed_start"], cfg["max_start_attempts"]
    grasp_seed=start+400000+bank_cap+1
    episodes=(cfg["critic_warmup"]+cfg["joint_iterations"])*cfg["train_episodes_per_update"]
    training=[(start,start+bank_cap)]
    if cfg["terminal_mode"]=="foresight":
        attempts=cfg["handoffs"]*cfg["attempts_per_handoff"]
        training.extend([(grasp_seed,grasp_seed+attempts),(grasp_seed+150000,grasp_seed+150000+episodes)])
        if attempts>150000:raise ValueError("Grasp label seeds overlap with grasp PPO seeds")
    else:training.append((grasp_seed,grasp_seed+episodes))
    ev=(cfg["eval_seed_start"],cfg["eval_seed_start"]+cfg["eval_episodes"])
    if any(max(a,ev[0])<min(b,ev[1]) for a,b in training):
        raise ValueError("Evaluation seeds overlap with training seeds")

def signature(cfg,backend_name):
    v=json.dumps({"implementation":"foreSight-local-v2","config":cfg,"backend":backend_name},sort_keys=True)
    return hashlib.sha256(v.encode()).hexdigest()

def vision(cfg,lora=0):
    encoder=cfg["encoder"]
    if encoder.startswith("assets/"):
        encoder=str(Path(__file__).resolve().parents[1]/encoder)
    return Vision(encoder,lora_rank=lora,local_only=cfg.get("local_encoder_only",False))

def agent(cfg,enc,device):
    return Residual(enc.channel,enc.grid,hidden=cfg["lstm_hidden"]).to(device)

def random_seed(rng): return int(rng.integers(1,2**31-1))

def start_banks(env,base,cfg,rng):
    """The authors do not specify exact phase-reset distributions. In MuJoCo,
    use successful prefixes from the frozen base; save all controller state."""
    bank={p:[] for p in Phase}
    goal=cfg["start_bank"]
    print(f"Preparing training starts: {goal} each for MOVE_INSERT and ROTATE",flush=True)
    for attempt in range(cfg["max_start_attempts"]):
        seed=cfg["train_seed_start"]+attempt
        env.reset(seed)
        for phase in (Phase.GRASP,Phase.MOVE_INSERT):
            trial=rollout(env,base,phase,rng,cfg["alpha"])
            if not trial.success:break
            nxt=Phase(phase+1)
            if len(bank[nxt])<goal:
                bank[nxt].append((seed,env.snapshot()))
        ready=all(len(bank[k])>=goal for k in (Phase.MOVE_INSERT,Phase.ROTATE))
        if (attempt+1)%16==0 or ready:
            print(f"Training starts after {attempt+1} scenes: "
                  f"MOVE_INSERT {len(bank[Phase.MOVE_INSERT])}/{goal}, "
                  f"ROTATE {len(bank[Phase.ROTATE])}/{goal}",flush=True)
        if ready:break
    if any(len(bank[k])<goal for k in (Phase.MOVE_INSERT,Phase.ROTATE)):
        raise RuntimeError(f"Base produced too few successful prefixes: { {p.name:len(v) for p,v in bank.items()} }")
    return bank

class Resets:
    def __init__(self,cfg,banks,rng):
        self.cfg,self.banks,self.rng=cfg,banks,rng
        stride=cfg["max_start_attempts"]+1
        self.counter=cfg["train_seed_start"]+stride

    def begin(self,env,phase):
        source_seed,op,arg=self.spec(phase)
        if op=="reset":env.reset(arg)
        else:env.restore(*arg)
        return source_seed

    def spec(self,phase):
        if phase==Phase.GRASP:
            # Unique seeds for Grasp boundary collection. Separate from held-out eval.
            source_seed=self.counter
            self.counter+=1
            return source_seed,"reset",source_seed
        else:
            b=self.banks[phase]
            source_seed,state=b[int(self.rng.integers(len(b)))]
            return source_seed,"restore",(state,random_seed(self.rng))

def jpeg(rgb):
    with io.BytesIO() as b:
        Image.fromarray(rgb).save(b,format="JPEG",quality=95)
        return b.getvalue()

class HandoffData(Dataset):
    def __init__(self, root, rows):
        self.root,self.rows=root,rows

    def __len__(self):return len(self.rows)

    def __getitem__(self,i):
        r=self.rows[i]
        ims=[]
        for view in ("fixed","wrist"):
            with Image.open(io.BytesIO((self.root/f"{r['id']:06d}_{view}.jpg").read_bytes())) as im:
                ims.append(np.asarray(im.convert("RGB")).copy())
        return torch.from_numpy(np.stack(ims)),float(r["successes"]),float(r["trials"])

def boundary_data(env,base,phase,next_agent,enc,resets,cfg,rng,dest):
    """Algorithm 2: frozen upstream BASE terminals, downstream BASE+RES labels."""
    record=dest/"manifest.json"
    if record.is_file():
        cached=json.loads(record.read_text())
        if cached.get("label_policy")!=HANDOFF_LABEL_POLICY:
            raise ValueError(f"Label policy changed; preserve old data and use a fresh handoff output: {record}")
        rows=cached["rows"]
        if len(rows)!=cfg["handoffs"]:raise ValueError(f"Unexpected sample count in {record}")
        if any(r["id"]!=i or r["trials"]!=cfg["repeats"] or len(r["outcomes"])!=r["trials"]
               or any(v not in (0,1) for v in r["outcomes"])
               or sum(r["outcomes"])!=r["successes"] for i,r in enumerate(rows)):
            raise ValueError("Invalid handoff labels in persisted manifest")
        return rows
    temp=dest/"labels_progress.json"
    rows=[]; start=0
    if temp.exists():
        partial=json.loads(temp.read_text())
        if partial.get("label_policy")!=HANDOFF_LABEL_POLICY:
            raise ValueError(f"Label policy changed; preserve old data and use a fresh handoff output: {temp}")
        rows=partial["rows"];start=partial["attempts"]
        rng.bit_generator.state=partial["rng"]
        resets.counter=partial["reset_counter"]
    next_phase=Phase(phase+1)
    cap=cfg["handoffs"]*cfg["attempts_per_handoff"]
    for attempt in range(start,cap):
        if len(rows)==cfg["handoffs"]:break
        source_seed=resets.begin(env,phase)
        r=rollout(env,base,phase,rng,cfg["alpha"])
        if not r.success:continue
        snap=env.snapshot()
        obs=env.observe()
        before=obs.rgb.copy()
        labels=[]
        for _ in range(cfg["repeats"]):
            seed=random_seed(rng)
            rng0=np.random.default_rng(seed)
            env.restore(snap,rng_seed=seed)
            # Match deployed residual inference. DP still samples per seed.
            z=rollout(env,base,next_phase,rng0,cfg["alpha"],next_agent,enc,stochastic=False)
            labels.append(int(z.success))
        idx=len(rows)
        for j,view in enumerate(("fixed","wrist")):
            atomic_bytes(dest/f"{idx:06d}_{view}.jpg",jpeg(before[j]))
        rows.append(dict(id=idx,successes=sum(labels),trials=len(labels),outcomes=labels,
                        source_seed=source_seed))
        save_json(temp,dict(rows=rows,attempts=attempt+1,rng=rng.bit_generator.state,reset_counter=resets.counter,
                            label_policy=HANDOFF_LABEL_POLICY))
        if len(rows)%32==0:print(phase.name,"collected",len(rows),flush=True)
        if len(rows)==cfg["handoffs"]:break
    if len(rows)!=cfg["handoffs"]:
        raise RuntimeError(f"{phase.name}: found {len(rows)} valid base terminals; required {cfg['handoffs']}")
    save_json(record,dict(phase=phase.name,label=f"{next_phase.name} success",rows=rows,
                          label_policy=HANDOFF_LABEL_POLICY))
    return rows

def split_rows(rows, rng):
    buckets={}
    for r in rows:buckets.setdefault(r["source_seed"],[]).append(r)
    keys=list(buckets)
    if len(keys)<3:raise ValueError("Need three distinct handoff seeds for evaluation split")
    keys=[keys[i] for i in rng.permutation(len(keys))]
    nv=max(1,round(.1*len(keys)));nt=max(1,round(.1*len(keys)))
    return tuple([r for key in kk for r in buckets[key]] for kk in (keys[nv+nt:],keys[:nv],keys[nv:nv+nt]))

@torch.inference_mode()
def score_predictor(model, loader, device):
    total=0.
    pred=[];label=[]
    for views,k,n in loader:
        k,n=k.to(device),n.to(device)
        logits=model(views.to(device))
        total+=binomial_nll(logits,k,n).item()*len(k)
        pred.append(logits.sigmoid().cpu());label.append((k/n).cpu())
    a,b=torch.cat(pred),torch.cat(label)
    return dict(samples=len(a),nll=total/len(a),brier=float(((a-b)**2).mean()),mean_prediction=float(a.mean()),
                observed_success=float(b.mean()))

def train_predictor(dest,rows,cfg,rng,device):
    p=dest/"predictor.pt"
    model=Foresight(vision(cfg,cfg["predictor_lora_rank"])).to(device)
    if p.exists():
        model.load_state_dict(load_weights(p)["model"])
        return model.eval()
    split=split_rows(rows,rng)
    save_json(dest/"split.json",dict(zip(("train","validation","test"),[[r["id"] for r in s] for s in split])))
    d=[HandoffData(dest,a) for a in split]
    gen=torch.Generator().manual_seed(random_seed(rng))
    batch=int(cfg["predictor_batch"])
    loaders=[DataLoader(x,batch_size=batch,shuffle=(j==0),generator=gen if j==0 else None)
             for j,x in enumerate(d)]
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=cfg["predictor_lr"])
    best=float("inf");keep=None;history=[]
    for epoch in range(cfg["predictor_epochs"]):
        model.train()
        for rgb,k,n in loaders[0]:
            loss=binomial_nll(model(rgb.to(device)),k.to(device),n.to(device))
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        model.eval()
        m=score_predictor(model,loaders[1],device)
        history.append(dict(epoch=epoch+1,**m))
        if m["nll"]<best:
            best=m["nll"]
            keep={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(keep)
    save_weights(p,dict(model=keep))
    save_json(dest/"predictor_metrics.json",dict(validation=history,test=score_predictor(model,loaders[2],device)))
    return model.eval()

def train_phase(env,base,phase,model,enc,predictor,resets,rng,cfg,dest,collector=None):
    dest.mkdir(parents=True,exist_ok=True)
    opt=torch.optim.AdamW(model.parameters(),lr=cfg["ppo_lr"])
    num=cfg["critic_warmup"]+cfg["joint_iterations"]
    mid=dest/"latest.pt"
    start=0
    if mid.exists():
        old=load_weights(mid)
        model.load_state_dict(old["model"]);opt.load_state_dict(old["optimizer"])
        start=old["iteration"]
        # The optimizer and rollout seed stream are both resumed.
        rng.bit_generator.state=old["rng"]
        resets.counter=old["reset_counter"]
    if collector is not None and phase==Phase.ROTATE and start>=cfg["critic_warmup"]+1:
        rotation_milestone(collector,model,enc,cfg,dest,start)
    for i in range(start,num):
        import time
        t0=time.monotonic()
        warm=i<cfg["critic_warmup"]
        trajectories=[]
        model.eval()
        if collector is None:
            for _ in range(cfg["train_episodes_per_update"]):
                resets.begin(env,phase)
                tr=rollout(env,base,phase,np.random.default_rng(random_seed(rng)),cfg["alpha"],model,enc,
                           stochastic=not warm,warmup=warm,collect=True,predictor=predictor)
                trajectories.append(tr)
        else:
            n=cfg["train_episodes_per_update"]
            for off in range(0,n,collector.workers):
                specs=[]
                for _ in range(min(n-off,collector.workers)):
                    _,op,arg=resets.spec(phase)
                    specs.append((op,arg,np.random.default_rng(random_seed(rng))))
                trajectories.extend(collector.collect(phase,specs,cfg["alpha"],agent=model,encoder=enc,
                           stochastic=not warm,warmup=warm,collect=True,predictor=predictor))
                print(f"{phase.name} update {i+1}/{num}: {len(trajectories)}/{n} episodes",flush=True)
        model.train()
        loss=fit(model,opt,trajectories,cfg,rng,warmup=warm)
        metrics=dict(phase=phase.name,iteration=i+1,warmup=warm,
            success=sum(t.success for t in trajectories),episodes=len(trajectories),
            mean_reward=float(np.mean([t.reward for t in trajectories])),
            transitions=sum(len(t.features) for t in trajectories),loss=loss,
            wall_s=time.monotonic()-t0)
        save_json(dest/"updates"/f"{i+1:04d}.json",metrics)
        save_json(dest/"progress.json",metrics)
        print(metrics,flush=True)
        if (i+1)%cfg["checkpoint_every"]==0 or i+1 in (1,cfg["critic_warmup"]+1,num):
            save_weights(mid,dict(model=model.state_dict(),optimizer=opt.state_dict(),iteration=i+1,
                                  rng=rng.bit_generator.state,reset_counter=resets.counter))
        if cfg.get("archive_every") and (i+1)%cfg["archive_every"]==0:
            save_weights(dest/"checkpoints"/f"{i+1:04d}.pt",dict(model=model.state_dict(),iteration=i+1))
        if collector is not None and phase==Phase.ROTATE and i+1==cfg["critic_warmup"]+1:
            rotation_milestone(collector,model,enc,cfg,dest,i+1)
    save_weights(dest/"residual.pt",dict(model=model.state_dict(),iteration=num))
    return model.eval()

def rotation_milestone(c,model,enc,cfg,dest,iteration):
    """A matched early readout, separate from final end-to-end evaluation."""
    from .parallel import parallel_banks
    n=int(cfg.get("early_rotation_episodes",20))
    plan=dest.parent/"evaluation_plan.json"
    if plan.exists():
        n=int(json.loads(plan.read_text())["rotation_scenes"])
    if not 1<=n<=cfg["max_start_attempts"]:
        raise ValueError("Invalid heldout rotation scene count")
    out=dest/"heldout_rotation_first_joint.json"
    if out.exists():
        old=json.loads(out.read_text())
        if old["scenes"]==n:return
        out=dest/f"heldout_rotation_first_joint_{n}.json"
        if out.exists():return
    rng=np.random.default_rng(cfg["seed"]+71)
    start=int(cfg["eval_seed_start"])+10000
    b=parallel_banks(c,cfg,rng,base_seed=start,goal=n)[Phase.ROTATE]
    seeds=[s for s,_ in b]
    def run(residual):
        specs=[("restore",(x,seed),np.random.default_rng(seed)) for seed,(_,x) in zip(seeds,b)]
        return [t.success for t in c.collect(Phase.ROTATE,specs,cfg["alpha"],agent=residual,encoder=enc)]
    control=run(None)
    residual=run(model.eval())
    save_json(out,dict(stage="ROTATE",update=iteration,scenes=n,dp=sum(control),
                       dp_foresight=sum(residual),rows=[dict(seed=s,dp=a,foresight=b) for s,a,b in zip(seeds,control,residual)]))
    print("Heldout rotation",sum(control),sum(residual),n,flush=True)

def train(cfg,backend_name,out,device):
    from .parallel import ActorPool,Collector,parallel_banks,parallel_labels,parallel_eval
    validate(cfg)
    ident=signature(cfg,backend_name)
    out.mkdir(parents=True,exist_ok=True)
    spec=out/"experiment.json"
    registered=dict(fingerprint=ident,backend=backend_name,config=cfg)
    if spec.is_file():
        if json.loads(spec.read_text())!=registered:raise ValueError("Use a new output directory for configuration changes")
    else:save_json(spec,registered)
    torch.manual_seed(cfg["seed"])
    rng=np.random.default_rng(cfg["seed"])
    bank_rng=np.random.default_rng(cfg["seed"]+31)
    workers=int(cfg.get("actors",0))
    if workers and backend_name!="wrench-dp":
        raise ValueError("Parallel mode here is for the Wrench DP backend")
    import os
    save_json(out/"pipeline_runtime.json",dict(pid=os.getpid(),backend=backend_name,
              device=str(device),actors=workers,handoff_label_policy=HANDOFF_LABEL_POLICY))
    print("Loading runtime",dict(backend=backend_name,device=str(device),actors=workers,
                                handoff_label_policy=HANDOFF_LABEL_POLICY),flush=True)
    pool=ActorPool(cfg,workers) if workers else None
    env=None
    try:
        backend=build_backend(backend_name,cfg)
        collector=None
        if pool:
            backend.base.to(device)
            collector=Collector(pool,backend.base,workers,int(cfg.get("inference_batch",workers)))
        else:env=backend.env()
        enc=vision(cfg).to(device).eval().requires_grad_(False)
        agents={}
        unfinished=any(not (out/p.name.lower()/"residual.pt").is_file() for p in Phase)
        banks=None
        if unfinished:
            cache=out/"start_banks.pt"
            if collector and cache.exists():
                from .backends import WrenchSnapshot
                data=load_weights(cache)
                banks={Phase(int(k)):[(s,WrenchSnapshot(**{n:(tuple(x.numpy() for x in v) if n=="grip_transform" and v is not None else
                          v.numpy() if isinstance(v,torch.Tensor) else Phase(v) if n=="phase" and v is not None else v)
                          for n,v in raw.items()})) for s,raw in rows] for k,rows in data.items()}
                print("Restored registered training starts",flush=True)
            elif collector:
                banks=parallel_banks(collector,cfg,bank_rng)
                from dataclasses import asdict
                def serial(s):
                    return {n:(torch.from_numpy(v) if isinstance(v,np.ndarray) else [torch.from_numpy(x) for x in v]
                          if n=="grip_transform" and v is not None else int(v) if isinstance(v,Phase) else v)
                          for n,v in asdict(s).items()}
                save_weights(cache,{str(int(k)):[(s,serial(x)) for s,x in rows] for k,rows in banks.items()})
            else:banks=start_banks(env,backend.base,cfg,bank_rng)
        for phase in reversed(list(Phase)):
            if cfg.get("stop_after_phase")== "MOVE_INSERT" and phase==Phase.GRASP:
                result=dict(completed_phase="MOVE_INSERT", residual=str(out/"move_insert/residual.pt"))
                save_json(out/"insert_complete.json",result)
                return result
            dest=out/phase.name.lower()
            model=agent(cfg,enc,device)
            ck=dest/"residual.pt"
            if ck.is_file():
                model.load_state_dict(load_weights(ck)["model"])
                agents[phase]=model.eval()
                continue
            print(f"Preparing {phase.name} residual training",flush=True)
            # Separate seed stream for each upstream stage, regardless of which checkpoints were re-used.
            local=np.random.default_rng(cfg["seed"]+1000*(int(phase)+1))
            phase_cfg={**cfg,"train_seed_start":cfg["train_seed_start"]+400000*(int(phase)+1)}
            resets=Resets(phase_cfg,banks,local)
            predictor=None
            if phase!=Phase.ROTATE and cfg["terminal_mode"]=="foresight":
                label_dir=dest/"handoffs"
                rows=(parallel_labels(collector,phase,agents[Phase(phase+1)],enc,resets,cfg,local,label_dir)
                      if collector else boundary_data(env,backend.base,phase,agents[Phase(phase+1)],enc,resets,cfg,local,label_dir))
                predictor=train_predictor(label_dir,rows,cfg,np.random.default_rng(cfg["seed"]+7000+int(phase)),device)
                # Keep rollout resets disjoint from data collection, including on resume.
                local=np.random.default_rng(cfg["seed"]+9000+int(phase))
                resets=Resets({**phase_cfg,"train_seed_start":phase_cfg["train_seed_start"]+150000},banks,local)
            agents[phase]=train_phase(env,backend.base,phase,model,enc,predictor,resets,local,cfg,dest,collector)
        save_json(out/"train_complete.json",dict(phases=[p.name for p in Phase]))
        evalfile=out/"eval.json"
        if collector and evalfile.exists():
            results=json.loads(evalfile.read_text())
        else:
            results=parallel_eval(collector,cfg,agents,enc) if collector else evaluate(env,backend.base,cfg,agents,enc)
            save_json(evalfile,results)
        if collector:
            control=out/"eval_base.json"
            if not control.exists():save_json(control,parallel_eval(collector,cfg))
            baseline=json.loads(control.read_text())
            assert [r["seed"] for r in baseline["rows"]]==[r["seed"] for r in results["rows"]]
            save_json(out/"paired_result.json",dict(scenes=results["episodes"],
                     base=baseline["successes"],foresight=results["successes"],
                     base_stages=baseline["stage_success"],foresight_stages=results["stage_success"]))
        return results
    finally:
        if env is not None:env.close()
        if pool is not None:pool.close()

def evaluate(env,base,cfg,agents=None,enc=None):
    agents=agents or {}
    rows=[]
    for j in range(cfg["eval_episodes"]):
        seed=cfg["eval_seed_start"]+j
        rng=np.random.default_rng(seed)
        env.reset(seed)
        done=[]
        for p in Phase:
            # No foresight predictor is loaded or called on the evaluation path.
            r=rollout(env,base,p,rng,cfg["alpha"],agents.get(p),enc)
            if not r.success:break
            done.append(p.name)
        rows.append(dict(seed=seed,stages=done,success=len(done)==len(Phase)))
    return dict(episodes=len(rows),stage_success={p.name:sum(p.name in r["stages"] for r in rows) for p in Phase},
                successes=sum(r["success"] for r in rows),rows=rows)
