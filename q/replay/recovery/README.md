# Q 失败回放：原机多点轨迹快照

这不是之前的单点 Q 扫描包。它包含原机正式回放选中的 **18 条失败轨迹**，抓取、插入、旋转各 6 条。每条失败轨迹保存了**所有有记录的动作块决策点**，可以沿轨迹向前回退，也可以回到上一阶段。快照在出动作块之前，动作队列为空。它们不是每个物理子步的快照。

- [下载全部快照](trajectories.zip)。解压后先看 `index.json`。
- `failed/<stage>/<seed>/` 里有所有已保存的决策点、原动作块和绝对 TCP 目标。另有失败锚点、正式选择的回退点及对应的 **paired_rollout_seeds**。
- `reference/<seed>/` 是原机正式回放对照**实际使用过**的正常参考快照。具体参考历史、决策步和种子由失败轨迹的 `paired_points[].matched_reference` 指向。没有装入其他未用的正常轨迹。
- 没有打包相机帧、训练数据、模型权重或新的评测结果。环境和权重仍用 [顶灯版 DP Release](https://github.com/123pyLeo/study/releases/tag/dp-v1)。

## 取一个决策点

每个目录的 `states.json` 记录 `decisions[]` 及其数组下标。`snapshots.npz` 的**第一维与下标一致**。用 NumPy 读取，不需要 pickle：

```python
import json
from pathlib import Path
import numpy as np

p = Path("failed/grasp/73152165")
meta = json.loads((p / "states.json").read_text())
row = next(r for r in meta["decisions"] if r["tick"] == 72)
i = row["array_index"]
with np.load(p / "snapshots.npz", allow_pickle=False) as a:
    snap = dict(
        ctx=row["context"], physics=a["physics"][i], rng=a["torch_rng"][i],
        gain=a["actuator_gain"][i], bias=a["actuator_bias"][i],
        grip=(a["grip_offset"][i], a["grip_rotation"][i]) if row["has_grip_transform"] else None,
        hold_q=a["hold_q"][i] if row["has_hold_q"] else None,
    )
    first = a["original_chunk"][i]
    n = row["executed_source_targets"]
    targets = list(zip(a["tcp_target_xyz"][i, :n], a["tcp_target_R"][i, :n]))
pair = (meta["scene_seed"], meta["size"])
```

- `origin_steps_planned`、`paired_points` 和快照下标以**全局控制 tick** 为准，不是角度。快照 `tick=N` 的第一条分支指令执行在 `N+1`。
- 正式的两种回放分别是固定原第一块和重采第一块。每个配对种子 `u` 都将同一快照重置一遍，分别传 `first=first` 和 `first=None` 给 `engine.rollout(pair, snap=snap, branch_seed=u, ...)`。普通失败回放不加动作偏移。
- 包内 `paired_rollout_seeds` 是原机给 `branch_seed` 的值，不是场景 reset seed。续接随机性沿用 `seed_at(u, stage, draws[stage], 712)`。未实际跑到的计划回退点不伪装成已测点。
- `native/CPU` 与 `CUDA/EGL` 的结果分开保存。跑对照与改动时，两组使用同一后端。
