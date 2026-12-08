"""Compare native and viewport-sized MuJoCo RGB framebuffers without changing optics."""
from pathlib import Path
import hashlib
import sys
import time
import statistics

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import rotation_exploration as e
from foresight.backends import WrenchEnv

e.torch.set_num_threads(1)
env=WrenchEnv(e.CFG)
try:
    by_size={}
    for seed,raw in e.load_weights(e.ORIGINAL/"start_banks.pt")[str(int(e.PHASE))]:
        snap=e.restored(raw)
        by_size.setdefault(snap.size,(seed,snap))
    results=[]
    for seed,snap in by_size.values():
        env.restore(snap,seed)
        renderer=env.camera.context
        renderer._gl_context.make_current()
        ctx=renderer._mjr_context
        original=(ctx.offWidth,ctx.offHeight)
        target=(renderer.width,renderer.height)
        if original==target:break
        record={"seed":seed,"size":snap.size,"original":original,"target":target}
        times={"original":[],"target":[]}
        hashes=[]
        for mode in ["original","target","target","original"]:
            renderer._gl_context.make_current()
            env.mj.mjr_resizeOffscreen(*(original if mode=="original" else target),ctx)
            env.mj.mjr_setBuffer(env.mj.mjtFramebuffer.mjFB_OFFSCREEN,ctx)
            rgb=env.observe().rgb
            hashes.append(hashlib.sha256(rgb.tobytes()).hexdigest())
            t=time.monotonic()
            for _ in range(8):
                env.observe_wrist()
            times[mode].append((time.monotonic()-t)/8)
        results.append(dict(**record,pixel_exact=len(set(hashes))==1,times=times))
    out=dict(original=original,viewport=target,results=results)
    if results:
        out["median_wrist_seconds"]={key:statistics.median(t for r in results for t in r["times"][key])
                                     for key in ("original","target")}
    e.save_json(e.OUT/"framebuffer_speed.json",out)
    print(out.get("median_wrist_seconds"),original,target,flush=True)
finally:env.close()
