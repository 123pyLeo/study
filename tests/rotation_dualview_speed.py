"""Compare one side-by-side stereo draw with two standard camera draws on exact saved states."""
from pathlib import Path
import statistics
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import rotation_exploration as e
from foresight.backends import WrenchEnv

e.torch.set_num_threads(1)
env=WrenchEnv(e.CFG)
try:
    rows=[]
    selected={}
    for s,raw in e.load_weights(e.ORIGINAL/"start_banks.pt")[str(int(e.PHASE))]:
        snap=e.restored(raw)
        if len(selected.setdefault(snap.size,[]))<2:selected[snap.size].append((s,snap))
    for pairs in selected.values():
        for s,snap in pairs:
            env.restore(snap,s)
            mj=env.mj
            r=env.camera.context
            rgb=env.observe().rgb
            sc=r.scene
            size=r.width
            rect=mj.MjrRect(0,0,size*2,size)
            framebuffer=e.np.empty((size,2*size,3),e.np.uint8)
            assert r._mjr_context.offWidth>=2*size
            def combined():
                sc.stereo=mj.mjtStereo.mjSTEREO_SIDEBYSIDE
                for i,key in enumerate(("fixed","wrist")):
                    cam=sc.camera[i]
                    pos,forward,up,tan=env.camera_pose(env.task.data,env.C[key],i==1)
                    cam.pos[:]=pos;cam.forward[:]=forward;cam.up[:]=up
                    cam.frustum_center=0.
                    cam.frustum_top=cam.frustum_near*tan
                    cam.frustum_bottom=-cam.frustum_top
                mj.mjr_render(rect,sc,r._mjr_context)
                mj.mjr_readPixels(framebuffer,None,rect,r._mjr_context)
                return e.np.stack((framebuffer[::-1,:size],framebuffer[::-1,size:]))
            stereo=r.scene.stereo
            pair=combined()
            sc.stereo=stereo
            original_time=[];combined_time=[]
            for _ in range(4):
                t=time.monotonic();env.observe();original_time.append(time.monotonic()-t)
                t=time.monotonic();combined();combined_time.append(time.monotonic()-t)
                sc.stereo=stereo
            error=e.np.abs(rgb.astype(int)-pair.astype(int))
            rows.append(dict(seed=s,exact=not error.any(),max_diff=int(error.max()),mae=float(error.mean()),
                        original=statistics.median(original_time),combined=statistics.median(combined_time)))
    e.save_json(e.OUT/"dualview_speed.json",dict(rows=rows))
    print(sum(r["exact"] for r in rows),len(rows),statistics.median(r["original"] for r in rows),
          statistics.median(r["combined"] for r in rows),flush=True)
finally:env.close()
