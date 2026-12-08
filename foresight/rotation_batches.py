"""Interleave two ordered simulation batches while keeping the policy batch size fixed."""
from concurrent.futures import ThreadPoolExecutor
from copy import copy

import numpy as np
import torch

from .core import Phase
from .parallel import Collector


class RotationBatches(Collector):
    def __init__(self, pool, base, width, lanes):
        def lane_pool(offset):
            view = copy(pool)
            view.workers = pool.workers[offset:offset+width]
            return view
        super().__init__(lane_pool(0), base, width, width)
        self.second = None
        self.executor = None
        if lanes == 2:
            second_base = copy(base)
            second_base.action_graphs = {}
            self.second = Collector(lane_pool(width), second_base, width, width)
            self.executor = ThreadPoolExecutor(max_workers=1)
        self.active_lanes = lanes

    @torch.inference_mode()
    def prime(self, starts, encoder, dp_sizes, encoder_sizes):
        # Graph captures are done before concurrent rollouts. Each lane owns
        # its own static input/output storage and both use the same frozen weights.
        ids = list(range(self.workers))
        self.cmd("restore",ids,[(snap,seed) for seed,snap in starts[:self.workers]])
        obs = self.cmd("observe",ids)
        wrist = torch.from_numpy(np.stack([o.rgb[-1] for o in obs])).to(self.base.device)
        for lane in [self] + ([self.second] if self.second is not None else []):
            lane.base.graph_sizes = frozenset(dp_sizes)
            lane.encoder_graph_sizes = frozenset(encoder_sizes)
            for size in sorted(dp_sizes):
                lane.base.chunks(Phase.ROTATE,obs[:size],[np.random.default_rng(i) for i in ids[:size]])
            for size in sorted(encoder_sizes):
                lane.wrist_features(encoder,wrist[:size])
        torch.cuda.synchronize()

    def collect(self, phase, specs, scale, *, progress=None, **kw):
        if self.active_lanes == 1 or self.second is None or len(specs) <= self.workers:
            return super().collect(phase,specs,scale,progress=progress,**kw)
        if kw.get("refill"):
            raise ValueError("Two-lane collection requires fixed episode groups")
        results = []
        for offset in range(0,len(specs),2*self.workers):
            first = specs[offset:offset+self.workers]
            second = specs[offset+self.workers:offset+2*self.workers]
            future = self.executor.submit(self.second.collect,phase,second,scale,**kw) if second else None
            results.extend(super().collect(phase,first,scale,**kw))
            if future is not None:
                results.extend(future.result())
            if progress:progress(len(results))
        return results

    def close(self):
        if self.executor is not None:self.executor.shutdown(wait=True)
