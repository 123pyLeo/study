# ForeSight Residual RL 复现

按 Liu 等人的 ForeSight Residual RL（IROS 2026）独立实现。训练入口是 `run.py`。已有的 MuJoCo 环境和 DP 权重保持原样。代码、日志、模型和数据都保存在本目录。

[论文，算法 1–2 及实验部分](https://arxiv.org/html/2607.16506v1)　[作者项目仓库](https://github.com/JaySparrow/foresight-residual-rl)

## 训练顺序

1. **旋转。** 冻结基础策略，训练一个只看腕部图像的 PPO 残差策略。执行动作是「基础动作 + 0.1 × 残差」，旋转成功给 1 分。
2. **插入。** 用冻结的插入基础策略收集成功终点。每个终点保存双视角图像和可恢复的仿真状态，再用「基础旋转策略 + 已训练的旋转残差」从同一个状态独立跑 5 次。保留 $k/5$ 的原始计数，用二项负对数似然训练视觉打分模型。插入 PPO 只在成功时收到这张终点图的打分。
3. **抓取。** 用同样的办法，用已训练的插入残差给抓取终点打分，再训练抓取残差。这里预测的是**下一段插入**能否成功，符合论文的一阶近似。
4. **评测。** 从抓取到旋转依次执行三个「基础策略 + 残差」。换阶段时清空基础动作队列并重置残差 LSTM。评测不使用打分模型，也不读取训练打分标签。

论文配置使用 DINOv2-S/14。残差用腕部视角的 16×16 patch 特征，CNN 降到 12 通道，再接两层 LSTM。打分模型用两路 CLS 特征和自注意力，DINOv2 的注意力投影用 rank-8 LoRA。每个交接面保存 2,560 个成功终点，每个终点试跑 5 次。PPO 前 10 轮只训练 critic，随后联合训练 300 轮。

## 从哪里看代码

| 文件 | 实现 |
|---|---|
| `foresight/pipeline.py` | 按旋转、插入、抓取倒序训练。采集终点、重复下游试跑、划分训练和验证、执行独立评测 |
| `foresight/models.py` | DINOv2、LoRA、双视角打分网络、二项损失、循环残差网络 |
| `foresight/ppo.py` | 逐步加残差、稀疏奖励、GAE、循环 PPO 和 critic 预热 |
| `foresight/backends.py` | 测试环境、现有 MuJoCo/DP 适配、可选的三个 π₀ 权重入口 |
| `configs/paper.json` | 正式配置、论文参数与本地训练默认值 |
| `configs/smoke.json` | 缩小版，只用于检查完整代码链路 |

## 运行

先跑小样本检查。不需要 GPU 或下载 DINOv2。

```bash
python -B -m unittest discover -s tests -v
python -B run.py train --backend toy --config configs/smoke.json --out runs/toy_smoke
python -B run.py eval --backend toy --config configs/smoke.json --out runs/toy_smoke
```

检查现有 MuJoCo 场景、交接状态保存和三份冻结 DP 权重。

```bash
./run_wrench.sh probe --backend wrench-dp --config configs/smoke.json --out runs/wrench_probe
```

本机的 MuJoCo 运行环境需要与 DINOv2 兼容的依赖。首次解压后可把这几项装到本项目，原有环境保持不变。

```bash
python -m pip install --no-deps --target .deps numpy==1.26.4 huggingface-hub==0.34.4 diffusers==0.35.1 peft==0.17.1
./prepare_encoder.sh
./run_wrench.sh audit
```

`audit` 在真实 MuJoCo 上执行一次旋转段 PPO 更新。它逐项检查回放的旧策略对数概率、残差网络是否真的更新，以及三个冻结 DP 权重在更新前后的 SHA-256 是否相同。策略不读取仿真物体坐标。仿真物体状态用于复位、恢复交接和任务判定。插入的控制器切换用现有 RGB-D 几何估计，不调用仿真真值来对准。

正式训练先备好 DINOv2 权重。使用当前环境的三份 DP 权重时，结果属于 **MuJoCo/Panda + DP 的 ForeSight 方法复现**。

```bash
./prepare_encoder.sh
./run_wrench.sh train --backend wrench-dp --config configs/paper.json --device cuda:0 --out runs/wrench_dp_paper
```

要换成论文的三份 π₀ 基础策略，按 `configs/pi0_checkpoint_fields.json` 补齐各阶段微调权重、训练归一化统计和动作表示，再选择 `wrench-pi0`。这里的入口加载现成权重，不会把零样本权重冒充已经微调的权重。要接回 Isaac Gym，可以实现 `foresight/core.py` 的环境接口，使用 `--backend 模块:工厂`。

本地实现复用现有的 MuJoCo 场景。控制器用 RGB-D、相机标定和已知工件规格估计间隙，进入接触区域后改用阻抗控制并保持夹爪闭合。PPO 学剩余动作修正。论文没有列出的 PPO 优化参数单独写在配置里。Isaac Gym 的 128 并行环境在当前适配里按每次更新 128 条轨迹串行采样，训练吞吐不同。论文的 85.6% 是原实验结果。

每个交接面会有 `handoffs/manifest.json` 和双视角图像，对应 5 次原始标签。每阶段写入 `progress.json` 和 `residual.pt`，最终生成 `eval.json`。同一配置可以接着跑已有输出，不覆盖其他配置的结果。
