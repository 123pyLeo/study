"""Simulator and policy contracts shared by collection, PPO, and evaluation."""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass
from enum import Enum, IntEnum
from pathlib import Path
from typing import Any, Protocol
import io
import json

import numpy as np
import torch

class Phase(IntEnum):
    GRASP = 0
    MOVE_INSERT = 1
    ROTATE = 2

class Status(str, Enum):
    RUNNING = "running"
    SUCCESS = "success"
    FAILURE = "failure"

@dataclass(frozen=True)
class Observation:
    rgb: np.ndarray  # [fixed RGB, wrist RGB], uint8
    proprio: np.ndarray

@dataclass(frozen=True)
class Step:
    status: Status
    reason: str = ""

class Env(Protocol):
    phase: Phase | None
    def reset(self, seed: int) -> None: ...
    def observe(self) -> Observation: ...
    def step(self, action: np.ndarray) -> Step: ...
    def snapshot(self) -> Any: ...
    def restore(self, snap: Any, rng_seed: int | None = None) -> None: ...
    def close(self) -> None: ...

class Base(Protocol):
    def chunk(self, phase: Phase, obs: Observation, rng: np.random.Generator) -> np.ndarray: ...

@dataclass(frozen=True)
class Backend:
    env: Any
    base: Base

ACTION_DIM = 7
HANDOFF_LABEL_POLICY = "downstream_eval_residual_mean_v1"

class Chunker:
    """A fresh buffer is used for every phase, including after snapshot restore."""
    def __init__(self, base: Base, phase: Phase, rng: np.random.Generator):
        self.base, self.phase, self.rng = base, phase, rng
        self.queue: deque[np.ndarray] = deque()

    def action(self, env: Env, obs: Observation | None = None) -> np.ndarray:
        if not self.queue:
            arr = np.asarray(self.base.chunk(self.phase, env.observe() if obs is None else obs, self.rng), dtype=np.float32)
            if arr.ndim != 2 or arr.shape[1] != ACTION_DIM or not len(arr) or not np.isfinite(arr).all():
                raise ValueError(f"Invalid base action chunk {arr.shape}")
            self.queue.extend(arr)
        return self.queue.popleft()

def combine(base: np.ndarray, residual: np.ndarray, scale: float) -> np.ndarray:
    return np.clip(base + scale * residual, -1., 1.).astype(np.float32)

def atomic_bytes(path: Path, data: bytes | memoryview) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_bytes(data)
    tmp.replace(path)

def save_json(path: Path, value: Any) -> None:
    atomic_bytes(path, (json.dumps(value, indent=2, allow_nan=False) + "\n").encode())

def save_weights(path: Path, obj: Any) -> None:
    # OSS mounts may not support the random-access writes made by zip writers.
    with io.BytesIO() as buffer:
        torch.save(obj, buffer)
        atomic_bytes(path, buffer.getbuffer())

def load_weights(path: Path) -> Any:
    return torch.load(io.BytesIO(path.read_bytes()), weights_only=True, map_location="cpu")
