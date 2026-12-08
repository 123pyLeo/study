"""A real MuJoCo/DINO check of one PPO update; not a performance experiment."""
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from foresight.backends import wrench_dp
from foresight.core import Phase,save_json
from foresight.pipeline import vision,agent
from foresight.ppo import fit,rollout

def fingerprint(models):
    h=hashlib.sha256()
    for m in models:
        for key,t in m.state_dict().items():
            h.update(key.encode());h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def main():
    torch.set_num_threads(2)
    torch.manual_seed(72)
    cfg=json.loads((ROOT/"configs/paper.json").read_text())
    cfg.update(ppo_epochs=1,sequence_batch=6)
    device=torch.device("cpu")
    base=wrench_dp(cfg)
    env=base.env()
    try:
        before=fingerprint(base.base.models)
        rng=np.random.default_rng(4964200)
        env.reset(4964200)
        assert rollout(env,base.base,Phase.GRASP,rng,cfg["alpha"]).success
        assert rollout(env,base.base,Phase.MOVE_INSERT,rng,cfg["alpha"]).success
        enc=vision(cfg).eval().requires_grad_(False)
        m=agent(cfg,enc,device)
        actor=m.mean.weight.detach().clone()
        critic=m.critic.weight.detach().clone()
        r=rollout(env,base.base,Phase.ROTATE,np.random.default_rng(612),cfg["alpha"],m,enc,stochastic=True,collect=True)
        assert len(r.states)>0 and (r.reward in (0.,1.))
        # Recompute old log probabilities from saved inputs, latent actions and state,
        # before any optimizer update, including hidden-state carry.
        with torch.no_grad():
            f=torch.stack(r.features).float()[None]
            mean,_,_=m(f,r.states[0])
            recomputed=m.distribution(mean[0]).log_prob(torch.stack(r.latent)).sum(-1)
            error=float((recomputed-torch.tensor(r.logp)).abs().max().item())
            assert error<1e-5,error
        o=torch.optim.AdamW(m.parameters(),lr=cfg["ppo_lr"])
        loss=fit(m,o,[r],cfg,np.random.default_rng(171))
        assert not torch.equal(m.mean.weight,actor)
        assert not torch.equal(m.critic.weight,critic)
        assert not any(p.grad is not None for p in enc.parameters())
        assert fingerprint(base.base.models)==before
        assert not any(p.requires_grad or p.grad is not None for k in base.base.models for p in k.parameters())
        report=dict(backend="Panda MuJoCo, three frozen DP bases",phase="ROTATE",training_updates=1,
            real_transitions=len(r.states),terminal_reward=r.reward,rotation_success=r.success,
            old_logp_max_error=error,loss=loss,base_weights_unchanged=True,vision_frozen=True,
            residual_actor_updated=True,residual_critic_updated=True)
        save_json(ROOT/"runs/code_audit/real_ppo_check.json",report)
        print(json.dumps(report,indent=2))
    finally:env.close()

if __name__=="__main__":main()
