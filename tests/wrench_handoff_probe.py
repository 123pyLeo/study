"""Exercise five real MuJoCo restores starting at one frozen-DP handoff."""
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from foresight.backends import wrench_dp
from foresight.core import Phase,save_json
from foresight.ppo import rollout

def main():
    torch.set_num_threads(1)
    spec = {"alpha": .1}
    backend=wrench_dp(spec)
    env=backend.env()
    seed=4964200
    try:
        env.reset(seed)
        rg=np.random.default_rng(seed)
        assert rollout(env,backend.base,Phase.GRASP,rg,.1).success
        assert rollout(env,backend.base,Phase.MOVE_INSERT,rg,.1).success
        snap=env.snapshot()
        original=env.observe()
        labels=[]
        for s in range(64001,64006):
            env.restore(snap,rng_seed=s)
            recovered=env.observe()
            assert np.allclose(recovered.proprio,original.proprio,atol=1e-6)
            assert np.array_equal(env.snapshot().state,snap.state)
            probe=rollout(env,backend.base,Phase.ROTATE,np.random.default_rng(s),.1)
            labels.append(int(probe.success))
        value=dict(seed=seed,phase="MOVE_INSERT_TO_ROTATE",frozen_base="DP epoch50 per stage",
                   state_restored_per_trial=True,outcomes=labels,successes=sum(labels),trials=len(labels))
        d=Path(__file__).resolve().parents[1]/"runs/wrench_probe"
        save_json(d/"handoff_probe.json",value)
        print(json.dumps(value,indent=2))
    finally:env.close()
if __name__=="__main__":main()
