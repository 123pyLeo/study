"""Recurrent PPO over residual actions, with sparse per-phase terminal returns."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import torch
from torch.nn import functional as F

from .core import Chunker, Status, combine
from .models import Residual

@dataclass
class Trajectory:
    features: list[torch.Tensor]
    states: list[tuple[torch.Tensor, torch.Tensor]]
    latent: list[torch.Tensor]
    logp: list[float]
    values: list[float]
    reward: float
    success: bool

def init_state(agent: Residual, device: torch.device):
    return tuple(torch.zeros(2,1,agent.hidden,device=device) for _ in range(2))

@torch.inference_mode()
def rollout(env, base, phase, rng, scale, agent=None, vision=None, *, stochastic=False,
            warmup=False, collect=False, predictor=None):
    queue = Chunker(base, phase, rng)
    device = next(agent.parameters()).device if agent is not None else torch.device("cpu")
    hidden = init_state(agent, device) if agent is not None else None
    tr = Trajectory([], [], [], [], [], 0., False)
    if env.phase != phase:
        raise ValueError(f"Expected start for {phase.name}; got {env.phase}")
    while True:
        obs = env.observe() if agent is not None or not queue.queue else None
        action = queue.action(env, obs)
        if agent is not None:
            wrist = torch.from_numpy(np.array(obs.rgb[1], copy=True))[None].to(device)
            _,feat = vision(wrist)
            before = hidden
            # Use the same feature precision in collection, evaluation and PPO replay.
            saved_feat = feat.half()
            mean,value,hidden = agent(saved_feat.float()[:,None],hidden)
            dist = agent.distribution(mean[0,0])
            if warmup:
                z = torch.zeros_like(mean[0,0])
            elif stochastic:
                z = mean[0,0] + dist.scale * torch.as_tensor(rng.normal(size=7), device=device, dtype=mean.dtype)
            else:
                z = mean[0,0]
            action = combine(action,z.tanh().cpu().numpy(),scale)
            if collect:
                # fit() copies this compact trace into ordinary float32 tensors.
                tr.features.append(saved_feat[0].cpu())
                tr.states.append(tuple(s.detach().cpu().clone() for s in before))
                tr.latent.append(z.detach().cpu().clone())
                tr.logp.append(float(dist.log_prob(z).sum().item()))
                tr.values.append(float(value[0,0].item()))
        step = env.step(action)
        if step.status is Status.RUNNING:
            continue
        tr.success = step.status is Status.SUCCESS
        tr.reward = (1. if predictor is None else predictor.value(env.observe().rgb)) if tr.success else 0.
        return tr

def returns(values: list[float], terminal_reward: float, gamma: float, lam: float):
    adv=np.zeros(len(values),dtype=np.float32)
    gae=0.
    for t in range(len(values)-1,-1,-1):
        r=terminal_reward if t==len(values)-1 else 0.
        nxt=values[t+1] if t+1<len(values) else 0.
        gae=r+gamma*nxt-values[t]+gamma*lam*gae
        adv[t]=gae
    return adv,adv+np.asarray(values,dtype=np.float32)

def _prepare_batch(batch, length, device, mu, sigma):
    shape=batch[0][0].features[0].shape
    x=torch.zeros((len(batch),length,*shape),device=device)
    z=torch.zeros((len(batch),length,7),device=device)
    old,aa,rr=torch.zeros((3,len(batch),length),device=device)
    mask=torch.zeros((len(batch),length),dtype=torch.bool,device=device)
    hh=[]
    for i,(ep,lo,hi,a,v) in enumerate(batch):
        n=hi-lo
        x[i,:n]=torch.stack(ep.features[lo:hi]).to(device)
        z[i,:n]=torch.stack(ep.latent[lo:hi]).to(device)
        old[i,:n]=torch.as_tensor(ep.logp[lo:hi],device=device)
        aa[i,:n]=torch.as_tensor((a-mu)/sigma,device=device)
        rr[i,:n]=torch.as_tensor(v,device=device)
        mask[i,:n]=True
        hh.append(ep.states[lo])
    h=tuple(torch.cat([s[k] for s in hh],dim=1).to(device) for k in range(2))
    return x,z,old,aa,rr,mask,h

class _SequenceCache:
    """Pack PPO windows once, then reuse them through all optimization epochs."""
    def __init__(self, examples, length, device, mu, sigma):
        feature = examples[0][0].features[0]
        count = len(examples)
        self.device = device
        self.x = torch.zeros((count,length,*feature.shape), dtype=feature.dtype, device=device)
        z = torch.zeros((count,length,7))
        targets = torch.zeros((3,count,length))
        mask = torch.zeros((count,length),dtype=torch.bool)
        hidden = []
        for i,(ep,lo,hi,a,v) in enumerate(examples):
            n = hi-lo
            self.x[i,:n].copy_(torch.stack(ep.features[lo:hi]))
            z[i,:n] = torch.stack(ep.latent[lo:hi])
            targets[0,i,:n] = torch.as_tensor(ep.logp[lo:hi])
            targets[1,i,:n] = torch.as_tensor((a-mu)/sigma)
            targets[2,i,:n] = torch.as_tensor(v)
            mask[i,:n] = True
            hidden.append(ep.states[lo])
        self.z = z.to(device)
        self.targets = targets.to(device)
        self.mask = mask.to(device)
        self.h = tuple(torch.cat([s[k] for s in hidden],dim=1).to(device) for k in range(2))

    def batch(self, indices, length):
        ids = torch.as_tensor(indices,device=self.device)
        x = self.x.index_select(0,ids)[:,:length].contiguous().float()
        z = self.z.index_select(0,ids)[:,:length]
        old,aa,rr = self.targets.index_select(1,ids)[:,:,:length]
        mask = self.mask.index_select(0,ids)[:,:length]
        h = tuple(state.index_select(1,ids) for state in self.h)
        return x,z,old,aa,rr,mask,h

def fit(agent, optimizer, trajectories, cfg, rng, *, warmup=False):
    seq_len=int(cfg["bptt"])
    examples=[]
    for ep in trajectories:
        a,v=returns(ep.values,ep.reward,cfg["gamma"],cfg["gae_lambda"])
        for lo in range(0,len(a),seq_len):
            hi=min(lo+seq_len,len(a))
            examples.append((ep,lo,hi,a[lo:hi],v[lo:hi]))
    if not examples:
        raise ValueError("No PPO transitions")
    adv=np.concatenate([x[3] for x in examples])
    mu,sigma=float(adv.mean()),max(float(adv.std()),1e-6)
    device=next(agent.parameters()).device
    cache = _SequenceCache(examples,seq_len,device,mu,sigma) if cfg.get("cache_ppo_sequences") else None
    losses=[]
    for _ in range(cfg["ppo_epochs"]):
        order=rng.permutation(len(examples))
        for j in range(0,len(order),cfg["sequence_batch"]):
            indices=order[j:j+cfg["sequence_batch"]]
            batch=[examples[i] for i in indices]
            length=max(hi-lo for _,lo,hi,_,_ in batch)
            if cache is None:
                x,z,old,aa,rr,mask,h=_prepare_batch(batch,length,device,mu,sigma)
            else:
                x,z,old,aa,rr,mask,h=cache.batch(indices,length)
            mean,value,_=agent(x,h)
            val=F.mse_loss(value[mask],rr[mask])
            if warmup:
                loss=cfg["value_coef"]*val
            else:
                dist=agent.distribution(mean[mask])
                ratio=(dist.log_prob(z[mask]).sum(-1)-old[mask]).exp()
                a=aa[mask]
                pg=-torch.minimum(ratio*a,ratio.clamp(1-cfg["clip"],1+cfg["clip"])*a).mean()
                loss=pg+cfg["value_coef"]*val-cfg["entropy_coef"]*dist.entropy().sum(-1).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(agent.parameters(),cfg["max_grad_norm"])
            optimizer.step()
            losses.append(float(loss.detach().item()))
    return float(np.mean(losses))
