# 单状态配对回放

这个目录只含源服务器上 **一个真实保存的旋转状态**，不是整套实验数据。

- 场景：`seed=73152152`、螺母尺寸编号 `3`、动作决策点 `tick=229`。快照位于刚进入旋转阶段、动作队列为空的位置。
- [一次下载](replay.zip)：压缩包内有这个说明、`snapshot.npz` 和 `replay.json`。
- `snapshot.npz`：MuJoCo 完整积分状态、PyTorch RNG 状态、接触控制器字段、原始 6×7 动作块，以及 6 步未经修改的绝对 TCP 目标。全是数值数组，使用 `numpy.load(..., allow_pickle=False)`。
- `replay.json`：阶段和决策计数、场景参数、**按原顺序保存的 20 个配对后续种子**，以及两组指令和源 CPU 的逐种子结果。还保存了模型来源校验值和包内快照 SHA-256。

## 怎么用

两组各使用同一个快照和同一份、同一顺序的 `paired_rollout_seeds`。A 组用原动作块，B 组仅在首块的绝对 TCP 目标旋转上左乘世界 Z 轴旋转 `Rz(0.013198351804847753)`，约 **+0.76°**。位置目标和夹爪控制不改，偏移不是每一步累加。块结束后，两组都回到同一个冻结 DP。CPU 参考是 A **0/20**、B **20/20**，不是 GPU 的对照组或复现承诺。

用同仓库 `q/engine.py` 的结构还原（按该文件的运行时文档配置环境）：

```python
import json
from pathlib import Path
import numpy as np

p = Path("replay")
m = json.loads((p / "replay.json").read_text())
with np.load(p / "snapshot.npz", allow_pickle=False) as f:
    snap = dict(ctx=m["context"], physics=f["physics"], rng=f["torch_rng"],
                gain=f["actuator_gain"], bias=f["actuator_bias"],
                grip=(f["grip_offset"], f["grip_rotation"]), hold_q=f["hold_q"])
    first = f["original_chunk"]
    targets = list(zip(f["tcp_target_xyz"], f["tcp_target_R"]))

pair = (m["source"]["scene_seed"], m["source"]["size"])
# e.init() 一次。e 是 q/engine.py；在另一后端上请接入对应的环境和推理适配。
# 对每个 u in m["paired_rollout_seeds"] 分别执行：
# e.rollout(pair, snap=snap, branch_seed=u, first=first)
# e.rollout(pair, snap=snap, branch_seed=u, first=first,
#           offset=tuple(m["arms"][1]["offset"]), targets=targets)
```

配对种子是传给 `branch_seed` 的原始种子。续接时沿用 `seed_at(u, stage, draws[stage], 712)`，不要把它们当成 20 个新场景的 reset seed。同一套 EGL/CUDA 环境下跑 A、B 两组，结果另存。
