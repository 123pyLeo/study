"""Check software rasterizer options against real unchanged wrench camera images."""
from pathlib import Path
import hashlib,json,os,sys,time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from foresight.backends import WrenchEnv
from foresight.core import save_json

cfg=json.loads((ROOT/"configs/wrench_dp_parallel.json").read_text())
torch.set_num_threads(1)
env=WrenchEnv(cfg)
run=ROOT/"runs/wrench_dp_parallel_launch"/"render_tuning"
setting=sys.argv[1]
a=os.environ["LP_NUM_THREADS"]
try:
    imgs=[]
    times=[]
    for seed in [4964200,4964204]:
        env.reset(seed)
        d=env.task.data
        for q in range(3):
            # Moving the robot/nut changes shadows while testing both exact cameras.
            d.qpos[env.robot.qids[0]]+=.025
            env.mj.mj_forward(env.task.model,d)
            rgb=env.observe().rgb
            imgs.append(hashlib.sha256(rgb.tobytes()).hexdigest())
            for call in (env.observe_wrist,env.observe):
                t=time.monotonic()
                for _ in range(3):call()
                times.append((time.monotonic()-t)/3)
    save_json(run/(setting+".json"),dict(setting=setting,threads=int(a),hashes=imgs,
        wrist_s=float(np.median(times[::2])),both_s=float(np.median(times[1::2]))))
    print(setting,"wrist/both",np.median(times[::2]),np.median(times[1::2]),flush=True)
finally:env.close()
