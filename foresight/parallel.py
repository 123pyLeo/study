"""CPU MuJoCo actors and a single batched policy/learner on the accelerator."""
from collections import deque
from dataclasses import dataclass
import multiprocessing as mp
import os
import traceback

import numpy as np
import torch
from .core import Phase, Status, HANDOFF_LABEL_POLICY
from .ppo import Trajectory


def actor(pipe, cfg):
    # Create render contexts only inside workers. The parent owns all model weights.
    os.environ["CUDA_VISIBLE_DEVICES"]=""
    torch.set_num_threads(1)
    from .backends import WrenchEnv, ToyEnv
    env=None
    try:
        env=ToyEnv() if cfg.get("_toy_actors") else WrenchEnv(cfg)
        pipe.send((True,None))
        while True:
            op,arg=pipe.recv()
            if op=="close":break
            if op=="reset":
                env.reset(arg); result=env.phase
            elif op=="restore":
                env.restore(*arg); result=env.phase
            elif op=="observe":
                result=env.observe_wrist() if arg and hasattr(env,"observe_wrist") else env.observe()
            elif op=="step":
                result=env.step(arg)
            elif op=="step_observe":
                action,wrist_only=arg
                step=env.step(action)
                obs=None
                if step.status is Status.RUNNING:
                    obs=env.observe_wrist() if wrist_only and hasattr(env,"observe_wrist") else env.observe()
                result=(step,obs)
            elif op=="step_chunk":
                for action in arg:
                    result=env.step(action)
                    if result.status is not Status.RUNNING:break
            elif op=="snapshot":
                result=env.snapshot()
            else:raise ValueError(op)
            pipe.send((True,result))
    except EOFError:
        pass
    except BaseException:
        pipe.send((False,traceback.format_exc()))
    finally:
        if env is not None:
            try:env.close()
            except Exception:pass
        pipe.close()


class ActorPool:
    def __init__(self,cfg,workers):
        ctx=mp.get_context("fork")
        self.workers=[]
        try:
            for _ in range(workers):
                a,b=ctx.Pipe()
                p=ctx.Process(target=actor,args=(b,cfg),daemon=True)
                p.start()
                b.close()
                self.workers.append((p,a))
            for i in range(workers):self._get(i)
        except BaseException:
            self.close()
            raise

    def _get(self,i):
        p,c=self.workers[i]
        if not c.poll(180):raise RuntimeError(f"MuJoCo worker {i}, pid {p.pid}: no response to RPC")
        ok,v=c.recv()
        if not ok:raise RuntimeError(f"MuJoCo worker {i}: {v}")
        return v

    def rpc(self,op,items):
        items=list(items)
        for i,x in items:self.workers[i][1].send((op,x))
        return [self._get(i) for i,_ in items]

    def close(self):
        for p,c in self.workers:
            if p.is_alive():
                try:c.send(("close",None))
                except (BrokenPipeError,OSError):pass
        for p,c in self.workers:
            c.close()
            p.join(2)
            if p.is_alive():
                p.terminate()
                p.join(2)


@dataclass
class Episode:
    rng: np.random.Generator
    queue: deque
    tr: Trajectory
    hidden: tuple|None=None


class Collector:
    def __init__(self,pool,base,workers,max_batch):
        self.pool,self.base,self.workers,self.max_batch=pool,base,workers,max_batch
        self.encoder_graph_sizes = frozenset()
        self.encoder_graphs = {}

    def wrist_features(self, encoder, wrist):
        def encode(pixels):
            return encoder(pixels)[1].half()
        if len(wrist) not in self.encoder_graph_sizes or wrist.device.type != "cuda":
            return encode(wrist)
        key = (encoder,len(wrist))
        if key not in self.encoder_graphs:
            from .inference_graph import InferenceGraph
            graph = InferenceGraph(encode,(wrist,))
            self.encoder_graphs[key] = graph if torch.equal(graph(wrist),encode(wrist)) else None
        graph = self.encoder_graphs[key]
        return graph(wrist) if graph is not None else encode(wrist)

    def cmd(self,op,ids,args=None):
        if args is None:args=[None]*len(ids)
        return self.pool.rpc(op,zip(ids,args))

    @torch.inference_mode()
    def wave(self,phase,ids,rngs,scale,agent=None,encoder=None,*,stochastic=False,warmup=False,collect=False,predictor=None,
             action_hook=None,diagnostic=None,overlap=False,pending=None,progress=None):
        dev=next(agent.parameters()).device if agent is not None else None
        def fresh(rng):
            hidden=tuple(torch.zeros(2,1,agent.hidden,device=dev) for _ in range(2)) if agent is not None else None
            return Episode(rng,deque(),Trajectory([],[],[],[],[],0.,False),hidden)
        states={i:fresh(rng) for i,rng in zip(ids,rngs)}
        if overlap and (agent is None or action_hook is not None):
            raise ValueError("Observation pipelining requires a residual policy and direct policy actions")
        if pending is not None and (diagnostic is not None or action_hook is not None):
            raise ValueError("Per-worker diagnostics require fixed episodes")
        # Each physical slot has at most one outstanding action/observation.
        cached_obs={}
        ordered=[states[i].tr for i in ids]
        live=list(ids)
        ticks={i:0 for i in ids}
        while live:
            need=[i for i in live if not states[i].queue]
            read=live if agent is not None else need
            needed=set(need)
            missing=[i for i in read if i not in cached_obs]
            obs=cached_obs
            if missing:
                obs.update(zip(missing,self.cmd("observe",missing,[i not in needed for i in missing])))
            cached_obs={}
            for j in range(0,len(need),self.max_batch):
                group=need[j:j+self.max_batch]
                if hasattr(self.base,"chunks"):
                    chunks=self.base.chunks(phase,[obs[i] for i in group],[states[i].rng for i in group])
                else:chunks=[self.base.chunk(phase,obs[i],states[i].rng) for i in group]
                for i,c in zip(group,chunks):
                    if not len(c) or c.shape[-1]!=7 or not np.isfinite(c).all():raise ValueError("Bad DP chunk")
                    states[i].queue.extend(c)
            chunked=agent is None and action_hook is None and diagnostic is None
            if chunked:
                # Between DP replans there is no new observation. Keep the
                # exact actions and early terminal condition inside the worker.
                chunks=[np.stack(states[i].queue) for i in live]
                for i in live:states[i].queue.clear()
                steps=self.cmd("step_chunk",live,chunks)
            else:
                a=np.stack([states[i].queue.popleft() for i in live])
                if action_hook is not None:original=a.copy()
            if overlap and warmup:
                # The actor is frozen and its residual is identically zero.
                for i,act in zip(live,a):
                    self.pool.workers[i][1].send(("step_observe",(np.clip(act,-1,1),bool(states[i].queue))))
            if agent is not None:
                for j in range(0,len(live),self.max_batch):
                    group=live[j:j+self.max_batch]
                    wrist=torch.from_numpy(np.stack([obs[i].rgb[-1] for i in group])).to(dev)
                    hf=self.wrist_features(encoder,wrist)
                    hs=tuple(torch.cat([states[i].hidden[k] for i in group],dim=1) for k in range(2))
                    mean,value,nxt=agent(hf.float()[:,None],hs)
                    dist=agent.distribution(mean[:,0])
                    z=mean[:,0]
                    if warmup:z=torch.zeros_like(z)
                    elif stochastic:
                        eps=np.stack([states[i].rng.normal(size=7) for i in group])
                        z=z+dist.scale*torch.as_tensor(eps,device=dev,dtype=z.dtype)
                    a[j:j+len(group)]=np.clip(a[j:j+len(group)]+scale*z.tanh().cpu().numpy(),-1,1)
                    if overlap and not warmup:
                        for i,act in zip(group,a[j:j+len(group)]):
                            self.pool.workers[i][1].send(("step_observe",(act,bool(states[i].queue))))
                    if collect:
                        hf=hf.cpu()
                        zc=z.cpu()
                        logp=dist.log_prob(z).sum(-1).cpu().tolist()
                        vals=value[:,0].cpu().tolist()
                        old=tuple(h.cpu() for h in hs)
                    for k,i in enumerate(group):
                        s=states[i]
                        s.hidden=tuple(h[:,k:k+1].contiguous() for h in nxt)
                        if collect:
                            s.tr.features.append(hf[k].clone())
                            s.tr.states.append(tuple(h[:,k:k+1].clone() for h in old))
                            s.tr.latent.append(zc[k].clone())
                            s.tr.logp.append(logp[k])
                            s.tr.values.append(vals[k])
            if overlap:
                steps=[]
                for i in live:
                    result,image=self.pool._get(i)
                    steps.append(result)
                    if image is not None:
                        cached_obs[i]=image
            elif not chunked:
                if action_hook is not None:a=action_hook(live,original,a)
                steps=self.cmd("step",live,list(a))
            successes=[]
            keep=[]
            for i,result in zip(live,steps):
                ticks[i]+=1
                if diagnostic is not None and result.status is not Status.RUNNING:
                    diagnostic[i]=dict(ticks=ticks[i],status=result.status.value,reason=result.reason)
                if result.status is Status.RUNNING:keep.append(i)
                elif result.status is Status.SUCCESS:
                    states[i].tr.success=True
                    states[i].tr.reward=1.
                    successes.append(i)
            if predictor is not None and successes:
                pred=[]
                observations=self.cmd("observe",successes)
                for j in range(0,len(observations),self.max_batch):
                    rgb=torch.from_numpy(np.stack([o.rgb for o in observations[j:j+self.max_batch]])).to(dev)
                    pred.extend(predictor(rgb).sigmoid().cpu().tolist())
                for i,r in zip(successes,pred):states[i].tr.reward=r
            if pending is not None:
                freed=[i for i,step in zip(live,steps) if step.status is not Status.RUNNING]
                for i in freed:
                    if not pending:break
                    op,arg,rng=pending.popleft()
                    if self.cmd(op,[i],[arg])!=[phase]:raise ValueError("Unexpected refill phase")
                    states[i]=fresh(rng)
                    ordered.append(states[i].tr)
                    ticks[i]=0
                    keep.append(i)
                if progress and freed:progress(len(ordered)-len(keep))
            live=keep
        return ordered

    def collect(self,phase,specs,scale,*,refill=False,progress=None,**kw):
        """Each spec carries a unique rollout RNG and a reset/restore input."""
        out=[]
        for offset in range(0,len(specs),self.workers):
            part=specs[offset:offset+self.workers]
            ids=list(range(len(part)))
            op=part[0][0]
            if any(s[0]!=op for s in part):raise ValueError("Mixed resets")
            got=self.cmd(op,ids,[s[1] for s in part])
            if any(p!=phase for p in got):raise ValueError((phase,got))
            if refill:
                return self.wave(phase,ids,[s[2] for s in part],scale,
                                 pending=deque(specs[len(part):]),progress=progress,**kw)
            out.extend(self.wave(phase,ids,[s[2] for s in part],scale,**kw))
            if progress:progress(len(out))
        return out


def parallel_banks(c,cfg,rng,*,base_seed=None,goal=None):
    from .pipeline import random_seed
    goal=cfg["start_bank"] if goal is None else goal
    base_seed=cfg["train_seed_start"] if base_seed is None else base_seed
    bank={p:[] for p in Phase}
    print(f"Training starts: target {goal} scenes per downstream stage",flush=True)
    for off in range(0,cfg["max_start_attempts"],c.workers):
        seeds=list(range(base_seed+off,base_seed+min(off+c.workers,cfg["max_start_attempts"])))
        ids=list(range(len(seeds)))
        c.cmd("reset",ids,seeds)
        rr={i:np.random.default_rng(random_seed(rng)) for i in ids}
        for phase in (Phase.GRASP,Phase.MOVE_INSERT):
            if not ids:break
            t=c.wave(phase,ids,[rr[i] for i in ids],cfg["alpha"])
            ids=[i for i,r in zip(ids,t) if r.success]
            nxt=Phase(phase+1)
            take=ids[:goal-len(bank[nxt])]
            bank[nxt].extend(zip([seeds[i] for i in take],c.cmd("snapshot",take)))
        print(f"Prefixes {off+len(seeds)}: insert {len(bank[Phase.MOVE_INSERT])}/{goal}, "
              f"rotate {len(bank[Phase.ROTATE])}/{goal}",flush=True)
        if all(len(bank[k])>=goal for k in (Phase.MOVE_INSERT,Phase.ROTATE)):return bank
    raise RuntimeError("The frozen DP did not generate enough training start scenes")


def parallel_labels(c,phase,next_agent,enc,resets,cfg,rng,dest):
    from .pipeline import random_seed,jpeg
    from .core import save_json,atomic_bytes
    import json
    manifest=dest/"manifest.json"
    if manifest.exists():
        cached=json.loads(manifest.read_text())
        if cached.get("label_policy")!=HANDOFF_LABEL_POLICY:
            raise ValueError(f"Label policy changed; preserve old data and use a fresh handoff output: {manifest}")
        rows=cached["rows"]
        if len(rows)!=cfg["handoffs"] or any(r["trials"]!=cfg["repeats"] for r in rows):
            raise ValueError(f"Wrong cached handoffs in {manifest}")
        return rows
    part=dest/"labels_progress.json"
    rows=[];start=0
    if part.exists():
        old=json.loads(part.read_text())
        if old.get("label_policy")!=HANDOFF_LABEL_POLICY:
            raise ValueError(f"Label policy changed; preserve old data and use a fresh handoff output: {part}")
        rows=old["rows"];start=old["attempts"]
        rng.bit_generator.state=old["rng"];resets.counter=old["reset_counter"]
    cap=cfg["handoffs"]*cfg["attempts_per_handoff"]
    nxt=Phase(phase+1)
    while len(rows)<cfg["handoffs"] and start<cap:
        n=min(c.workers,cap-start)
        ids=list(range(n))
        src=[resets.spec(phase) for _ in ids]
        c.cmd(src[0][1],ids,[x[2] for x in src])
        outcomes=c.wave(phase,ids,[np.random.default_rng(random_seed(rng)) for _ in ids],cfg["alpha"])
        good=[i for i,r in zip(ids,outcomes) if r.success][:cfg["handoffs"]-len(rows)]
        obs=c.cmd("observe",good);snap=c.cmd("snapshot",good)
        specs=[("restore",(h,s),np.random.default_rng(s)) for h in snap
               for s in (random_seed(rng) for _ in range(cfg["repeats"]))]
        # Only DP's sampling varies across the five rollouts. The learned
        # downstream residual follows the same mean action as evaluation.
        labels=c.collect(nxt,specs,cfg["alpha"],agent=next_agent,encoder=enc,stochastic=False)
        for k,i in enumerate(good):
            idx=len(rows)
            l=[int(r.success) for r in labels[k*cfg["repeats"]:(k+1)*cfg["repeats"]]]
            for j,view in enumerate(("fixed","wrist")):
                atomic_bytes(dest/f"{idx:06d}_{view}.jpg",jpeg(obs[k].rgb[j]))
            rows.append(dict(id=idx,successes=sum(l),trials=len(l),outcomes=l,source_seed=src[i][0]))
        start+=n
        save_json(part,dict(rows=rows,attempts=start,rng=rng.bit_generator.state,reset_counter=resets.counter,
                            label_policy=HANDOFF_LABEL_POLICY))
        if good:print(f"{phase.name} handoffs: {len(rows)}/{cfg['handoffs']}",flush=True)
    if len(rows)!=cfg["handoffs"]:raise RuntimeError(f"{phase.name}: too few successful handoff states")
    save_json(manifest,dict(phase=phase.name,label=f"{nxt.name} success",rows=rows,
                            label_policy=HANDOFF_LABEL_POLICY))
    return rows


def parallel_eval(c,cfg,agents=None,enc=None):
    rows=[]
    for off in range(0,cfg["eval_episodes"],c.workers):
        seeds=list(range(cfg["eval_seed_start"]+off,cfg["eval_seed_start"]+min(off+c.workers,cfg["eval_episodes"])))
        ids=list(range(len(seeds)))
        c.cmd("reset",ids,seeds)
        rr={i:np.random.default_rng(s) for i,s in enumerate(seeds)}
        done=[[] for _ in ids]
        for phase in Phase:
            if not ids:break
            ts=c.wave(phase,ids,[rr[i] for i in ids],cfg["alpha"],(agents or {}).get(phase),enc)
            ids=[i for i,t in zip(ids,ts) if t.success]
            for i in ids:done[i].append(phase.name)
        rows.extend(dict(seed=s,stages=ds,success=len(ds)==len(Phase)) for s,ds in zip(seeds,done))
        print("Evaluation",len(rows),"/",cfg["eval_episodes"],flush=True)
    return dict(episodes=len(rows),stage_success={p.name:sum(p.name in r["stages"] for r in rows) for p in Phase},
                successes=sum(r["success"] for r in rows),rows=rows)
