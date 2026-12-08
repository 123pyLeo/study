"""Time bit-identical graph replay of the frozen wrist encoder at each production width."""
from pathlib import Path
import statistics
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import rotation_exploration as e
from foresight.backends import WrenchEnv
from foresight.inference_graph import InferenceGraph

@e.torch.inference_mode()
def main():
    t=e.torch
    t.set_num_threads(1)
    enc=e.vision(e.CFG).to(e.DEVICE).eval().requires_grad_(False)
    def f(x):return enc(x)[1].half()
    env=WrenchEnv(e.CFG)
    images=[]
    try:
        for s,raw in e.load_weights(e.ORIGINAL/"start_banks.pt")[str(int(e.PHASE))][:10]:
            env.restore(e.restored(raw),s);images.append(env.observe_wrist().rgb[0])
    finally:env.close()
    pixels=t.from_numpy(e.np.stack(images)).to(e.DEVICE)
    results={}
    for size in range(1,11):
        graph=InferenceGraph(f,(pixels[:size],))
        times={"standard":[],"graph":[]}
        exact=True
        for repeat in range(10):
            x=pixels.roll(repeat,0)[:size]
            outputs={}
            for key in (("standard","graph") if repeat%2==0 else ("graph","standard")):
                t.cuda.synchronize();begin=time.monotonic()
                output=graph(x) if key=="graph" else f(x)
                t.cuda.synchronize();times[key].append(time.monotonic()-begin)
                outputs[key]=output
            exact=exact and t.equal(outputs["standard"],outputs["graph"])
        results[size]=dict(exact=exact,seconds={k:statistics.median(v) for k,v in times.items()})
        del graph
    e.save_json(e.OUT/"encoder_graph_speed.json",dict(results=results))
if __name__=="__main__":main()
