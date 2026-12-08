"""Check static-device-graph inference on actual observations, independently of PPO."""
from pathlib import Path
import statistics
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import rotation_exploration as e
from foresight.backends import WrenchEnv

@e.torch.inference_mode()
def run():
    t=e.torch
    t.set_num_threads(1)
    model=e.WrenchDP(e.CFG).to(e.DEVICE)
    env=WrenchEnv(e.CFG)
    obs=[]
    try:
        for s,raw in e.load_weights(e.ORIGINAL/"start_banks.pt")[str(int(e.PHASE))][:10]:
            env.restore(e.restored(raw),s)
            obs.append(env.observe())
    finally:env.close()
    im=e.np.stack([[e.np.asarray(model.Image.fromarray(v).resize((128,128),model.Image.Resampling.BILINEAR))
                   for v in o.rgb[[1,0]]] for o in obs])
    rgb=t.from_numpy(im).to(e.DEVICE)
    state=t.from_numpy(e.np.stack([o.proprio for o in obs])).to(e.DEVICE)
    noise=t.randn((10,8,7),generator=t.Generator().manual_seed(838)).to(e.DEVICE)
    path=e.OUT/"graph_speed.json"
    results=e.read(path)["results"] if path.exists() else {}
    for size in range(1,11):
        if str(size) in results:continue
        inputs=tuple(x[:size].clone() for x in (rgb,state,noise))
        for _ in range(3):model.device_actions(e.PHASE,*inputs)
        stream=t.cuda.Stream()
        stream.wait_stream(t.cuda.current_stream())
        with t.cuda.stream(stream):
            for _ in range(3):model.device_actions(e.PHASE,*inputs)
        t.cuda.current_stream().wait_stream(stream)
        g=t.cuda.CUDAGraph()
        try:
            with t.cuda.graph(g,stream=stream):
                out=model.device_actions(e.PHASE,*inputs)
        except Exception as error:
            e.save_json(e.OUT/"graph_speed.json",dict(supported=False,reason=str(error),results=results))
            print(str(error),flush=True)
            return
        worst=0.
        times={"standard":[],"graph":[]}
        for repeat in range(8):
            rgb1=rgb.roll(repeat,0)[:size].contiguous()
            state1=state.roll(repeat,0)[:size].contiguous()
            noise1=t.randn((size,8,7),generator=t.Generator().manual_seed(616+repeat)).to(e.DEVICE)
            outputs={}
            for mode in (("standard","graph") if repeat%2==0 else ("graph","standard")):
                t.cuda.synchronize();begin=time.monotonic()
                if mode=="standard":
                    result=model.device_actions(e.PHASE,rgb1,state1,noise1)
                else:
                    for static,current in zip(inputs,(rgb1,state1,noise1)):static.copy_(current)
                    g.replay();result=out
                outputs[mode]=result.cpu()
                times[mode].append(time.monotonic()-begin)
            worst=max(worst,float((outputs["standard"]-outputs["graph"]).abs().max()))
        results[size]=dict(max_error=worst,seconds={k:statistics.median(v) for k,v in times.items()})
        print(size,results[size],flush=True)
        e.save_json(e.OUT/"graph_speed.json",dict(supported=True,results=results))
if __name__=="__main__":run()
