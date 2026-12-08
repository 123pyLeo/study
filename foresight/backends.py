"""A fast fixtures backend and an adapter for the existing Panda wrench scene."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import io
import json
import os
import sys
import numpy as np
import torch
from .core import Backend, Observation, Phase, Status, Step

@dataclass(frozen=True)
class ToySnapshot:
    phase: Phase | None
    quality: float
    time: int
    seed: int
    rng: dict

class ToyEnv:
    """Deterministic resets, stochastic contact, and phase coupling for integration tests."""
    def reset(self, seed):
        self.rng=np.random.default_rng(seed)
        self.phase = Phase.GRASP
        self.q = float(self.rng.uniform(-.35,.35))
        self.t = 0
        self.seed=seed

    def observe(self):
        x=np.zeros((2,32,32,3),np.uint8)
        x[:,:,:,0]=int(np.clip((self.q+1)*100,0,255))
        x[:,5:27,5:27,1]=int(self.phase or 0)*70+30
        x[:,14:18,:,2]=96+self.t*18
        s=np.zeros(8,np.float32);s[:3]=[self.q,self.t,float(self.phase or 0)]
        return Observation(x,s)

    def step(self,action):
        if self.phase is None:raise RuntimeError("Episode is finished")
        self.t+=1
        self.q=float(np.clip(.78*self.q+.38*action[0]+self.rng.normal(0,.1),-1,1))
        if self.t < 4:return Step(Status.RUNNING)
        prob=np.clip(.64+.6*self.q-.10*int(self.phase),.10,.98)
        ok=bool(self.rng.random()<prob)
        if ok:
            self.phase=Phase(self.phase+1) if self.phase!=Phase.ROTATE else None
            self.t=0
        else:self.phase=None
        return Step(Status.SUCCESS if ok else Status.FAILURE)

    def snapshot(self):return ToySnapshot(self.phase,self.q,self.t,self.seed,self.rng.bit_generator.state)

    def restore(self,snap,rng_seed=None):
        self.phase,self.q,self.t,self.seed=snap.phase,snap.quality,snap.time,snap.seed
        self.rng=np.random.default_rng(rng_seed)
        if rng_seed is None:self.rng.bit_generator.state=snap.rng

    def close(self):pass

class ToyBase:
    def chunk(self,phase,obs,rng):
        x=np.zeros((2,7),np.float32);x[:,0]=.45 if phase==Phase.GRASP else .28
        return x

def toy(cfg):return Backend(ToyEnv,ToyBase())

ACTION_SCALE=np.asarray([.06]*3+[.65]*3+[.15],np.float32)
ACTION_CENTER=np.asarray([0.]*6+[.5],np.float32)

def paths(cfg):
    root=Path(cfg.get("workspace","/oss/data"))
    panda=root/"va/turbovla_wrench/rit_mujoco_insert_panda_fig2"
    for p in (panda,panda/"leap_dp_night",root/"wrench_rit_observation/foundationpose",root/"va/dp_wrench_pilot"):
        if not p.is_dir():raise FileNotFoundError(p)
        if str(p) not in sys.path:sys.path.insert(0,str(p))
    return root

@dataclass
class WrenchSnapshot:
    seed: int
    size: int
    phase: Phase | None
    ticks: int
    hold: int
    rotation: float | None
    near: bool
    state: np.ndarray
    gains: np.ndarray
    biases: np.ndarray
    grip_transform: tuple | None
    hold_q: np.ndarray | None
    fixed_nut: np.ndarray
    tool_in_hand: np.ndarray | None

class WrenchEnv:
    """MuJoCo/Panda local adaptation. It uses the evaluated two-snapshot handoff."""
    def __init__(self,cfg):
        paths(cfg)
        import mujoco as mj
        from panda_standard_env import RITPandaStandard,shared
        from visual_input.policy_cameras import Cameras,pose as camera_pose
        from ceiling_dp_lighting import lit_rgb
        from prep import C,state
        from capture import Sensor
        from pose_from_snapshots import fit_nut,fit_wrench,visible_nut,visible_wrench
        from fixed_bolt_axis import fixture_gap
        self.mj,self.shared,self.C,self.state,self.Cameras,self.lit_rgb=mj,shared,C,state,Cameras,lit_rgb
        self.camera_pose=camera_pose
        self.share_render_scene=os.environ.get("FORESIGHT_SHARE_RENDER_SCENE")=="1"
        proof=os.environ.get("FORESIGHT_RENDER_ACCELERATION_PROOF")
        self.render_proof=Path(proof) if proof else None
        self.Sensor=Sensor
        self.fit_nut,self.fit_tool,self.visible_nut,self.visible_tool=fit_nut,fit_wrench,visible_nut,visible_wrench
        self.gap=fixture_gap
        self.task=RITPandaStandard(1).task
        self.rgb_size=cfg.get("camera_pixels",256)
        self.cams={}
        self.horizons=tuple(cfg.get("horizons",(160,200,200)))
        self.phase=None
        self.sensor=None

    def _prepare(self,seed,size):
        if not self.share_render_scene and self.render_proof and self.render_proof.is_file():
            proof=json.loads(self.render_proof.read_text())
            self.share_render_scene=bool(proof["pixel_exact"] and proof["speedup"]>1.02)
        self.seed,self.size=seed,size
        robot=self.task.get_robot(size-1)
        robot.setup_position_control()
        self.task.reset(seed,size-1)
        self.robot=robot
        if size not in self.cams:
            robot.model.vis.quality.shadowsize=2048
            self.cams[size]=(self.Cameras(robot.model,self.rgb_size),self.Sensor(robot.model))
        self.camera,self.sensor=self.cams[size]

    @staticmethod
    def _pose(data):
        s=data.site("tcp")
        x=np.eye(4);x[:3,:3]=s.xmat.reshape(3,3);x[:3,3]=s.xpos
        return x

    def _rgbd(self):
        rgb,depth,_=self.sensor.render(self.task.data,False)
        E=np.eye(4)
        E[:3,:3]=self.sensor.w2c.T;E[:3,3]=self.sensor.pos
        return rgb,depth,self.sensor.K,E

    def reset(self,seed):
        self._prepare(seed,seed%5+1)
        self.phase=Phase.GRASP
        self.ticks=self.hold=0
        self.near=False
        self.rotation=None
        self.tool_in_hand=None
        rgb,depth,K,E=self._rgbd()
        self.fixed_nut,_=self.fit_nut(self.visible_nut(rgb,depth,K,E),self.size)

    def observe(self):
        d=self.task.data
        fixed=self.lit_rgb(self.camera,d,"fixed")
        if not self.share_render_scene:
            return Observation(np.stack([fixed,self.lit_rgb(self.camera,d,"wrist")]),
                               self.state(d,self.task.model,self.C))
        # Both observations share the same world state/materials/ceiling lights.
        # Only the view changes; keep the exact projection and render path.
        pos,forward,up,tan=self.camera_pose(d,self.C["wrist"],True)
        for camera in self.camera.context.scene.camera:
            camera.pos[:]=pos
            camera.forward[:]=forward
            camera.up[:]=up
            camera.frustum_center=0.
            camera.frustum_top=camera.frustum_near*tan
            camera.frustum_bottom=-camera.frustum_top
        wrist=self.camera.context.render()
        rgb=np.stack([fixed,wrist])
        return Observation(rgb,self.state(d,self.task.model,self.C))

    def observe_wrist(self):
        d=self.task.data
        return Observation(self.lit_rgb(self.camera,d,"wrist")[None],np.empty(0,np.float32))

    def _capture_grip(self):
        tcp=self._pose(self.task.data)
        rgb,depth,K,E=self._rgbd()
        wrench,_=self.fit_tool(self.visible_tool(rgb,depth,K,E,tcp[:3,3]),tcp,self.size)
        self.tool_in_hand=np.linalg.solve(tcp,wrench)

    def _switch(self):
        r=self.robot
        tcp=self._pose(self.task.data)
        if self.tool_in_hand is None or self.near:return
        local,gap=self.gap(tcp@self.tool_in_hand,self.fixed_nut,r.jaw_vertices,
                           r.config.nut_halfheight,np.asarray([0.,0.,1.]))
        if np.linalg.norm(local[:2])<.025 and gap<=.015:
            inv=np.linalg.inv(self.tool_in_hand)
            r.model.actuator_gainprm[:7]=0
            r.model.actuator_biasprm[:7]=0
            r.grasp_transform=(inv[:3,3].copy(),inv[:3,:3].copy())
            r.hold_q=r.data.qpos[r.qids].copy()
            self.near=True

    def step(self,action):
        if self.phase is None:raise RuntimeError("Episode is finished")
        if self.phase==Phase.MOVE_INSERT and self.tool_in_hand is None:
            # A pose readout failure is a downstream failure, not a failed physical grasp.
            self.phase=None
            return Step(Status.FAILURE,"wrench_pose_unavailable")
        a=ACTION_CENTER+ACTION_SCALE*np.clip(action,-1,1)
        d,r=self.task.data,self.robot
        tcp=self._pose(d)
        p=tcp[:3,3]+a[:3]
        R=self.shared.exp_rotation(a[3:6])@tcp[:3,:3]
        if self.phase!=Phase.GRASP:self._switch()
        if self.near:
            offset,rel=r.grasp_transform
            tool_rot=R@rel.T
            r.impedance(p-tool_rot@offset,tool_rot)
            err=0.
        else:
            err=r.move(p,R,float(a[6]),.05)
        f=self.task.predicates()
        self.ticks+=1
        if not np.isfinite(d.qpos).all() or f["head"][2]<.035 or err>.08:
            self.phase=None
            return Step(Status.FAILURE,"unsafe_or_dropped")
        if self.phase==Phase.ROTATE:
            if not f["insert"]:
                self.phase=None
                return Step(Status.FAILURE,"lost_insertion")
            if np.degrees(f["nut_angle"]-self.rotation)>=60.:
                self.phase=None
                return Step(Status.SUCCESS,"rotated")
        else:
            key="grasp" if self.phase==Phase.GRASP else "insert"
            self.hold=self.hold+1 if f[key] else 0
            if self.hold>=3:
                if self.phase==Phase.GRASP:
                    try:self._capture_grip()
                    except (AssertionError,ValueError):
                        self.tool_in_hand=None
                else:self.rotation=f["nut_angle"]
                self.phase=Phase(self.phase+1)
                self.ticks=self.hold=0
                return Step(Status.SUCCESS,key)
        if self.ticks>=self.horizons[int(self.phase)]:
            self.phase=None
            return Step(Status.FAILURE,"timeout")
        return Step(Status.RUNNING)

    def snapshot(self):
        r=self.robot
        code=self.mj.mjtState.mjSTATE_INTEGRATION
        state=np.empty(self.mj.mj_stateSize(r.model,code),dtype=np.float64)
        self.mj.mj_getState(r.model,r.data,state,code)
        return WrenchSnapshot(self.seed,self.size,self.phase,self.ticks,self.hold,self.rotation,self.near,state,
            r.model.actuator_gainprm[:7].copy(),r.model.actuator_biasprm[:7].copy(),
            None if r.grasp_transform is None else tuple(x.copy() for x in r.grasp_transform),
            r.hold_q.copy() if self.near else None,self.fixed_nut.copy(),
            None if self.tool_in_hand is None else self.tool_in_hand.copy())

    def restore(self,snap,rng_seed=None):
        # Dynamics are deterministic here; independent downstream randomness is supplied
        # by each trial's base/residual RNG, never by changing a saved handoff pose.
        self._prepare(snap.seed,snap.size)
        r=self.robot
        r.model.actuator_gainprm[:7]=snap.gains
        r.model.actuator_biasprm[:7]=snap.biases
        r.grasp_transform=None if snap.grip_transform is None else tuple(x.copy() for x in snap.grip_transform)
        if snap.hold_q is not None:r.hold_q=snap.hold_q.copy()
        code=self.mj.mjtState.mjSTATE_INTEGRATION
        self.mj.mj_setState(r.model,r.data,snap.state,code)
        self.mj.mj_forward(r.model,r.data)
        self.phase,self.ticks,self.hold,self.rotation,self.near=snap.phase,snap.ticks,snap.hold,snap.rotation,snap.near
        self.fixed_nut=snap.fixed_nut.copy()
        self.tool_in_hand=None if snap.tool_in_hand is None else snap.tool_in_hand.copy()

    def close(self):
        for a,b in self.cams.values():
            a.close();b.context.close()
        self.cams.clear()

class WrenchDP:
    def __init__(self,cfg):
        from PIL import Image
        self.Image=Image
        root=paths(cfg)
        import train_pair as dp
        self.models=[]
        for stage in ("grasp","move_insert","rotate"):
            path=root/"wrench_rit_observation/dp"/stage/"epoch0050.pt"
            ck=torch.load(io.BytesIO(path.read_bytes()),map_location="cpu",weights_only=True)
            if (ck["policy_stage"],ck["epoch"],ck["method"])!=(stage,50,"dp"):
                raise ValueError(path)
            model=dp.DP()
            model.load_state_dict(ck["ema"]);del ck
            self.models.append(model.eval().requires_grad_(False))
        self.device=torch.device("cpu")
        self.scheduler=dp.schedulers()[1]
        self.scheduler.set_timesteps(16,device=self.device)
        self.chunk_steps=int(cfg.get("dp_execute",6))
        self.graph_sizes = frozenset(cfg.get("rotation_graph_sizes", []))
        self.action_graphs = {}

    def to(self,device):
        self.device=torch.device(device)
        for model in self.models:model.to(self.device)
        # Keep the scheduler's small scalar timestep array on CPU and feed a
        # device batch to the denoiser. This avoids device scalar reads per step.
        return self

    @torch.inference_mode()
    def chunk(self,phase,obs,rng):
        return self.chunks(phase,[obs],[rng])[0]

    @torch.inference_mode()
    def chunks(self,phase,observations,rngs):
        imgs=np.stack([[np.asarray(self.Image.fromarray(v).resize((128,128),self.Image.Resampling.BILINEAR))
                        for v in obs.rgb[[1,0]]] for obs in observations])
        rgb=torch.from_numpy(imgs).to(self.device)
        state=torch.from_numpy(np.stack([obs.proprio for obs in observations])).to(self.device)
        generators=[torch.Generator(device="cpu").manual_seed(int(rng.integers(0,2**63-1))) for rng in rngs]
        z=torch.cat([torch.randn(1,8,7,generator=g) for g in generators]).to(self.device)
        if phase == Phase.ROTATE and len(z) in self.graph_sizes and self.device.type == "cuda":
            from .inference_graph import InferenceGraph
            if len(z) not in self.action_graphs:
                def predict(image, proprio, noise):
                    return self.device_actions(phase,image,proprio,noise)
                graph = InferenceGraph(predict,(rgb,state,z))
                reference = predict(rgb,state,z)
                self.action_graphs[len(z)] = graph if torch.equal(graph(rgb,state,z),reference) else None
            graph = self.action_graphs[len(z)]
        else:
            graph = None
        output = graph(rgb,state,z) if graph is not None else self.device_actions(phase,rgb,state,z)
        physical=output.cpu().numpy()
        return np.clip((physical-ACTION_CENTER)/ACTION_SCALE,-1,1)

    def device_actions(self,phase,rgb,state,z):
        m=self.models[int(phase)]
        c=m.condition(rgb,state)
        for k in self.scheduler.timesteps:
            ks=torch.full((len(z),),int(k),device=self.device,dtype=torch.long)
            z=self.scheduler.step(m.denoiser(z,ks,global_cond=c),k,z,eta=0.).prev_sample
        return m.denorm(z)[:,:self.chunk_steps]

def wrench_dp(cfg):
    model=WrenchDP(cfg)
    return Backend(lambda:WrenchEnv(cfg),model)

class WrenchPi0:
    """Optional bridge for three compatible, locally fine-tuned OpenPI checkpoints."""
    def __init__(self,cfg):
        root=paths(cfg)
        paths0=cfg.get("pi0_checkpoints",[])
        norms=cfg.get("pi0_norms",[])
        if len(paths0)!=3 or len(norms)!=3:
            raise ValueError("Supply three compatible pi0_checkpoints and pi0_norms in phase order")
        encoding=cfg.get("pi0_action_encoding")
        if encoding not in {"normalized","physical_delta"}:
            raise ValueError("Set pi0_action_encoding explicitly")
        self.encoding=encoding
        for dependency in (root/"va/pi0_wrench",root/"va/openpi/src",
                           root/"va/openpi/packages/openpi-client/src",root/"va/pi0_wrench/deps"):
            if str(dependency) not in sys.path:sys.path.insert(0,str(dependency))
        import pi0_wrench as p
        self.adapter=p
        self.norms=[]
        self.models=[]
        for raw_path, raw_norm in zip(paths0,norms):
            path=Path(raw_path);norm=Path(raw_norm)
            values=json.loads(norm.read_text())
            self.norms.append(values.get("stats",values))
            self.models.append(p.create_model(path,base=False,action_horizon=20).eval().requires_grad_(False))
        self.prompts=("Pick up the wrench.","Move the wrench onto the hex nut and insert it.",
                      "Turn the hex nut 60 degrees counterclockwise with the wrench.")

    @torch.inference_mode()
    def chunk(self,phase,obs,rng):
        p=self.adapter
        j=int(phase);stats=self.norms[j]
        # The existing adapter expects external RGB followed by wrist RGB.
        o=p.obs(obs.rgb,obs.proprio,self.prompts[j],stats)
        devices=[p.DEVICE.index or 0] if p.DEVICE.type=="cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(int(rng.integers(0,2**63-1)))
            z=self.models[j].sample_actions(p.DEVICE,o,num_steps=10)[0,:20,:7].float().cpu().numpy()
        a=z*np.asarray(stats["action_std"])+np.asarray(stats["action_mean"])
        if self.encoding=="physical_delta":a=(a-ACTION_CENTER)/ACTION_SCALE
        return np.clip(a,-1,1).astype(np.float32)

def wrench_pi0(cfg):
    model=WrenchPi0(cfg)
    return Backend(lambda:WrenchEnv(cfg),model)
