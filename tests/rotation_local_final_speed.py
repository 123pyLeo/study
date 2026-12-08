"""End-to-end validation of local collection and PPO on full, paired rotation trials."""
import os
from pathlib import Path
import statistics
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import rotation_exploration as e
from foresight.rotation_batches import RotationBatches
from rotation_pipeline_speed import digest
from rotation_twobatch_speed import isolated_timing


def verified_sizes(name):
    doc=e.read(e.OUT/name)["results"]
    return [int(k) for k,v in doc.items()
            if v.get("exact",v.get("max_error")==0) and v["seconds"]["graph"]<v["seconds"]["standard"]*.95]


def main():
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:10])
    e.torch.set_num_threads(1)
    dp_sizes=verified_sizes("graph_speed.json")
    enc_file=e.OUT/"encoder_graph_speed.json"
    enc_sizes=verified_sizes(enc_file.name) if enc_file.exists() else []
    modes=e.read(e.OUT/"pipeline_speed.json")["selected"]
    assert "refill" not in modes.values()
    report=dict(dp_sizes=dp_sizes,encoder_sizes=enc_sizes,runs={},modes=modes,cpu_cores=10)
    pool=e.ActorPool(e.CFG,20)
    base=e.WrenchDP(e.CFG).to(e.DEVICE)
    c=RotationBatches(pool,base,10,2)
    reference=e.Collector(c.pool,e.WrenchDP(e.CFG).to(e.DEVICE),10,10)
    try:
        enc=e.vision(e.CFG).to(e.DEVICE).eval().requires_grad_(False)
        initial=e.load_weights(e.ORIGINAL/"rotate/checkpoints/iteration0120.pt")["model"]
        raw=e.load_weights(e.ORIGINAL/"start_banks.pt")[str(int(e.PHASE))][:20]
        starts=[(s,e.restored(v)) for s,v in raw]
        report["seeds"]=[s for s,_ in starts]
        # Both measured paths have their real camera handles created before the timer.
        for lane in (c,c.second):
            for off in (0,10):
                lane.cmd("restore",list(range(10)),[(snap,s) for s,snap in starts[off:off+10]])
                lane.cmd("observe",list(range(10)))
        c.prime(starts,enc,dp_sizes,enc_sizes)
        e.torch.cuda.synchronize()
        for warm,order in ((False,("reference","one_lane","two_lanes")),(True,("two_lanes","one_lane","reference"))):
            phase="warmup" if warm else "joint"
            rows=report["runs"][phase]={}
            for label in order:
                m=e.agent(e.CFG,enc,e.DEVICE).eval()
                m.load_state_dict(initial)
                with e.torch.no_grad():m.log_std.fill_(-2-e.math.log(4))
                opt=e.torch.optim.AdamW(m.parameters(),lr=e.CFG["ppo_lr"])
                collector=reference if label=="reference" else c
                c.active_lanes=2 if label=="two_lanes" else 1
                specs=[("restore",(snap,s),e.np.random.default_rng(s)) for s,snap in starts]
                with isolated_timing():
                    e.torch.cuda.synchronize()
                    t=time.monotonic()
                    episodes=collector.collect(e.PHASE,specs,e.CFG["alpha"],agent=m,encoder=enc,
                              warmup=warm,stochastic=not warm,collect=True,
                              overlap=(label!="reference" and modes[phase]=="overlap"))
                    e.torch.cuda.synchronize()
                    collect=time.monotonic()-t
                    m.train()
                    loss=e.fit(m,opt,episodes,{**e.CFG,"cache_ppo_sequences":True},e.np.random.default_rng(670),warmup=warm)
                    e.torch.cuda.synchronize()
                    total=time.monotonic()-t
                from rotation_ppo_speed import fingerprint
                rows[label]=dict(collect=collect,total=total,loss=loss,weights=fingerprint(m),rows=[digest(ep) for ep in episodes])
                del episodes,opt,m
                print(phase,label,round(collect,2),round(total,2),flush=True)
                e.save_json(e.OUT/"local_final_speed.json",report)
        selected={}
        for phase,runs in report["runs"].items():
            ref=runs["reference"]
            valid=[k for k,v in runs.items() if v["rows"]==ref["rows"] and v["weights"]==ref["weights"]
                   and v["loss"]==ref["loss"] and v["total"]<.95*ref["total"]]
            selected[phase]=min(valid,key=lambda k:runs[k]["total"]) if valid else "reference"
        report["selected"]=selected
        e.save_json(e.OUT/"local_final_speed.json",report)
    finally:
        c.close()
        pool.close()
if __name__=="__main__":main()
