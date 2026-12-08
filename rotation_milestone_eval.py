"""Evaluate immutable rotation checkpoints on the registered 100 held-out starts."""
import argparse
import hashlib
from pathlib import Path

import rotation_exploration as e


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(arm, iteration):
    name=f"one_over_{arm}"
    out=e.OUT/name/"milestones"/f"{iteration:04d}"
    bank_file=e.OUT/"evaluation_starts.pt"
    base_file=e.OUT/"evaluation_dp.json"
    ck=out/"checkpoint.pt"
    payload=e.load_weights(ck)
    if payload["iteration"]!=iteration or payload["divisor"]!=arm:
        raise ValueError("Wrong checkpoint")
    baseline=e.read(base_file)["rows"]
    bank=[(s,e.restored(raw)) for s,raw in e.load_weights(bank_file)]
    seeds=[s for s,_ in bank]
    assert len(set(seeds))==len(bank)==100 and seeds==[r["seed"] for r in baseline]
    manifest=dict(arm=arm,iteration=iteration,checkpoint=digest(ck),bank=digest(bank_file),
                  baseline=digest(base_file),scenes=100,stochastic=False,policy_batch=10)
    inputs=out/"inputs.json"
    if inputs.exists():
        if e.read(inputs)!=manifest:raise ValueError("Evaluation inputs changed")
    else:e.save_json(inputs,manifest)
    output=out/"result.json"
    if output.exists():
        assert e.read(output)["inputs"]==manifest
        return
    # evaluate() resumes after its last complete batch, preserving per-seed results.
    label=f"{name}_milestone_{iteration:04d}"
    e.torch.set_num_threads(1)
    pool=e.ActorPool(e.CFG,10)
    c=None
    try:
        c=e.RotationBatches(pool,e.WrenchDP(e.CFG).to(e.DEVICE),10,1)
        enc=e.vision(e.CFG).to(e.DEVICE).eval().requires_grad_(False)
        m=e.agent(e.CFG,enc,e.DEVICE)
        m.load_state_dict(payload["model"]);del payload
        local=e.read(e.OUT/"local_final_speed.json")
        c.prime(bank,enc,local["dp_sizes"],local["encoder_sizes"])
        rows=e.evaluate(c,bank,label,m.eval(),enc)
        assert [r["seed"] for r in rows]==seeds
        e.save_json(output,dict(inputs=manifest,success=sum(r["success"] for r in rows),
                   dp=sum(r["success"] for r in baseline),scenes=100,
                   rescued=sum(r["success"] and not b["success"] for r,b in zip(rows,baseline)),
                   lost=sum(not r["success"] and b["success"] for r,b in zip(rows,baseline)),
                   rows=rows))
    finally:
        if c is not None:c.close()
        pool.close()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("arm",type=int,choices=(4,8))
    p.add_argument("iteration",type=int,choices=range(20,120,10))
    args=p.parse_args()
    import fcntl
    with open(f"/tmp/wrench_rotation_eval_{args.arm}_{args.iteration}.lock","a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        main(args.arm,args.iteration)
