from pathlib import Path
import json
import unittest
import numpy as np
import torch

from foresight.backends import ToyEnv,ToyBase,WrenchEnv
from foresight.core import Chunker,Phase,Status,combine
from foresight.models import Vision,Residual,binomial_nll
from foresight.ppo import rollout,returns
from foresight.pipeline import split_rows,validate

class MethodTests(unittest.TestCase):
    def test_action_combination(self):
        self.assertTrue(np.allclose(combine(np.ones(7)*.95,np.ones(7),.1),1.))
        self.assertTrue(np.allclose(combine(np.zeros(7),np.ones(7),.1),.1))

    def test_binomial(self):
        x=torch.tensor([0.,0.],requires_grad=True)
        k=torch.tensor([5.,1.]);n=torch.tensor([5.,5.])
        v=binomial_nll(x,k,n)
        self.assertAlmostEqual(v.item(),5*np.log(2),places=6)
        v.backward()
        self.assertLess(x.grad[0],0.)
        self.assertGreater(x.grad[1],0.)

    def test_recurrent_zero_init(self):
        vision=Vision("tiny-smoke").eval()
        pix=torch.zeros(2,32,32,3,dtype=torch.uint8)
        _,maps=vision(pix)
        m=Residual(32,4,hidden=16)
        mu,v,state=m(maps[:,None])
        self.assertEqual(tuple(mu.shape),(2,1,7))
        self.assertFalse(mu.abs().any())
        self.assertEqual(tuple(state[0].shape),(2,2,16))

    def test_split_groups(self):
        rows=[{"source_seed":i,"id":2*i+j} for i in range(20) for j in range(2)]
        groups=split_rows(rows,np.random.default_rng(3))
        a,b,c=[{r["source_seed"] for r in rs} for rs in groups]
        self.assertFalse(a&b or a&c or b&c)
        self.assertEqual(sum(len(x) for x in groups),len(rows))

    def test_reward_only_terminal(self):
        a,v=returns([0,0,0],.4,.5,1.)
        self.assertTrue(np.allclose(a,[.1,.2,.4]))
        self.assertTrue(np.allclose(a,v))

    def test_held_out_eval_seeds_must_be_disjoint(self):
        cfg=json.loads((Path(__file__).resolve().parents[1]/"configs/smoke.json").read_text())
        validate(cfg)
        cfg["eval_seed_start"]=cfg["train_seed_start"]
        with self.assertRaisesRegex(ValueError,"Evaluation seeds overlap"):
            validate(cfg)

    def test_success_reward_is_terminal_and_failure_is_zero(self):
        from foresight.core import Step
        class Stub(ToyEnv):
            def __init__(self, success):
                self.wanted=success
                self.reset(11)
            def step(self, action):
                self.t+=1
                if self.t<2:return Step(Status.RUNNING)
                self.phase=Phase.MOVE_INSERT if self.wanted else None
                return Step(Status.SUCCESS if self.wanted else Status.FAILURE)
        class Counting:
            calls=0
            def value(self, rgb):
                self.calls+=1
                self.assert_rgb=rgb.shape
                return .63
        predictor=Counting()
        one=rollout(Stub(True),ToyBase(),Phase.GRASP,np.random.default_rng(1),.1,predictor=predictor)
        zero=rollout(Stub(False),ToyBase(),Phase.GRASP,np.random.default_rng(1),.1,predictor=predictor)
        self.assertEqual(predictor.calls,1)
        self.assertEqual(one.reward,.63)
        self.assertEqual(zero.reward,0.)

    def test_grasp_success_is_not_erased_by_pose_readout_failure(self):
        from types import SimpleNamespace
        env=WrenchEnv.__new__(WrenchEnv)
        env.phase=Phase.GRASP
        env.ticks=8
        env.hold=2
        env.near=False
        env.tool_in_hand=None
        env.task=SimpleNamespace(data=SimpleNamespace(qpos=np.zeros(1)),
                                 predicates=lambda:{"head":np.array([0.,0.,.25]),"grasp":True})
        env.robot=SimpleNamespace(move=lambda *a:0.)
        env.shared=SimpleNamespace(exp_rotation=lambda a:np.eye(3))
        env._pose=lambda d:np.eye(4)
        def readout_failed():
            raise ValueError("wrench region near held tool too small")
        env._capture_grip=readout_failed
        got=env.step(np.zeros(7))
        self.assertEqual(got.status,Status.SUCCESS)
        self.assertEqual(env.phase,Phase.MOVE_INSERT)
        got=env.step(np.zeros(7))
        self.assertEqual(got.status,Status.FAILURE)
        self.assertEqual(got.reason,"wrench_pose_unavailable")

    def test_handoff_snapshot_and_next_stage(self):
        env=ToyEnv();env.reset(7)
        base=ToyBase()
        r=rollout(env,base,Phase.GRASP,np.random.default_rng(7),.1)
        self.assertTrue(r.success)
        state=env.snapshot()
        self.assertIs(state.phase,Phase.MOVE_INSERT)
        self.assertEqual(state.time,0)
        env.step(np.zeros(7))
        env.restore(state,rng_seed=432)
        self.assertEqual(env.phase,Phase.MOVE_INSERT)
        self.assertEqual(env.t,0)
        self.assertTrue(np.allclose(env.observe().proprio[0],state.quality))

if __name__=="__main__":unittest.main()
