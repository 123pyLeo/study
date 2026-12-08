import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from foresight.core import HANDOFF_LABEL_POLICY, Phase
from foresight.pipeline import boundary_data
from foresight.parallel import parallel_labels


class LabelTests(unittest.TestCase):
    def setUp(self):
        self.cfg={"handoffs":1,"repeats":5,"attempts_per_handoff":3,"alpha":.1}
        self.start=object()
        self.obs=SimpleNamespace(rgb=np.zeros((2,8,8,3),np.uint8))
        self.agent=object()
        self.encoder=object()
        self.r=SimpleNamespace(reset_counter=0,counter=0,begin=lambda *args:7,
                               spec=lambda p:(7,"reset",7))

    def verify(self,path,outcomes):
        report=json.loads((path/"manifest.json").read_text())
        self.assertEqual(report["label_policy"],HANDOFF_LABEL_POLICY)
        self.assertEqual(report["rows"][0]["outcomes"],outcomes)
        self.assertEqual(report["rows"][0]["trials"],5)
        self.assertEqual(report["rows"][0]["successes"],sum(outcomes))

    def test_serial_reuses_exact_state_and_turns_off_residual_noise(self):
        states=[];calls=[]
        env=SimpleNamespace(snapshot=lambda:self.start,observe=lambda:self.obs,
            restore=lambda snap,rng_seed:states.append((snap,rng_seed)))
        def fake(env,base,phase,rng,alpha,*args,**kwargs):
            if phase==Phase.MOVE_INSERT:return SimpleNamespace(success=True)
            calls.append(kwargs["stochastic"])
            self.assertIs(args[0],self.agent)
            return SimpleNamespace(success=len(calls)%2==1)
        with tempfile.TemporaryDirectory() as d,patch("foresight.pipeline.rollout",fake):
            path=Path(d)
            boundary_data(env,None,Phase.MOVE_INSERT,self.agent,self.encoder,self.rng_reset(),self.cfg,
                          np.random.default_rng(3),path)
            self.verify(path,[1,0,1,0,1])
        self.assertEqual(calls,[False]*5)
        self.assertTrue(all(s is self.start for s,_ in states))
        self.assertEqual(len({z for _,z in states}),5)

    def rng_reset(self):
        return self.r

    def test_parallel_uses_the_deployed_policy_and_five_distinct_seeds(self):
        def cmd(op,*args):
            return {"reset":[Phase.MOVE_INSERT],"snapshot":[self.start],"observe":[self.obs]}[op]
        def collect(phase,specs,scale,**kwargs):
            self.assertEqual(phase,Phase.ROTATE)
            self.assertFalse(kwargs["stochastic"])
            self.assertIs(kwargs["agent"],self.agent)
            self.assertEqual(len(specs),5)
            self.assertEqual(len({spec[1][1] for spec in specs}),5)
            self.assertTrue(all(spec[0]=="restore" and spec[1][0] is self.start for spec in specs))
            return [SimpleNamespace(success=x) for x in [1,0,1,0,1]]
        c=SimpleNamespace(workers=1,cmd=cmd,collect=collect,
                          wave=lambda *args:[SimpleNamespace(success=True)])
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)
            parallel_labels(c,Phase.MOVE_INSERT,self.agent,self.encoder,self.r,self.cfg,
                            np.random.default_rng(3),path)
            self.verify(path,[1,0,1,0,1])
            (path/"manifest.json").write_text('{"rows":[]}')
            with self.assertRaisesRegex(ValueError,"Label policy changed"):
                parallel_labels(c,Phase.MOVE_INSERT,self.agent,self.encoder,self.r,self.cfg,
                                np.random.default_rng(3),path)


if __name__=="__main__":
    unittest.main()
