# T-STAR 扳手交接对照

这里保存 Insert → Rotate 的 T-STAR 对照代码差异、历史执行入口、配置和结果。它是基于 [作者公开实现](https://github.com/clvrai/skill-chaining/tree/172f1334cacdc81e2483125a87d9283cd64bcb70) 的 MuJoCo 扳手任务适配。训练沿用官方 Policy Sequencing trainer 与 GAIL/PPO。本包不包含原论文 IKEA 基准的数值复现。

## 官方代码与我们的改动

- 官方实现只在子技能成功时发 TSR 奖励，并且用动作后的观测 `ob_next` 填终态缓冲，但发奖励时给动作前的观测 `ob` 打分。
- 扳手版评分改用 `ob_next`，即实际交给 Rotate 的 post-transition 状态，对应[论文 Eq. (3)](https://proceedings.mlr.press/v164/lee22a/lee22a.pdf#page=5)。奖励发放条件、判别器训练目标和官方 AMP 奖励变换保持不变。
- [补丁](tsr_post_transition.patch)由官方源码和历史 `paper_rollout.py` 直接比较生成。两处改动分别对应训练和评测 rollout 的奖励计算。评测并不靠这个分数挑动作。若要按官方代码原样对比，留用基线仓库的 `policy_sequencing_rollout.py`。

## 已有证据

| 记录 | 用途 | 结果 |
| --- | --- | --- |
| [11 月 18 日自然交接](evidence/natural_handoff/morning_report.txt) | 原 Agent，无 D 暖启动、历史缓冲预填或采样重加权。3 个种子，每个种子 200 个自然交接状态，每状态试跑 30 次 Rotate | 2 对 D 排序与实际成功率相反的案例，经留出的重复执行复核和多重比较校正 |
| [Q3 整链对比](evidence/q3/results_3seed.json) | 共同初始化、残差接口、训练预算和历史样本。Q3 T-STAR 的 D 使用暖启动 | 平均成功率：普通 Policy Sequencing 36.53%，T-STAR 28.57%，当时的成功率奖励原型 10.77% |

两组实验的初始化条件不同。自然交接实验用于检查判别器排序，Q3 才是整链结果对照。Q3 没有比较 `ob` 和 `ob_next`，不要把成功率差异归因于这项补丁。

## 核验与复跑范围

在仓库根目录执行 `python -B tstar/verify.py`，可核验补丁内容、训练配置和归档的自然交接结果。不需要网络、MuJoCo 或模型权重。若本机另有官方源码，可加 `--upstream /path/to/skill-chaining`，核验原文件 SHA-256 和补丁生成的 runner 是否与历史适配文件逐字节一致。

[historical/](historical/) 保存当时的实验入口供追溯，仍引用旧环境路径。完整复跑需要原扳手环境、示范、初始化权重及运行依赖，保留在 OSS 归档 `/oss/data/tstar_cpfs/`，未上传到 Git。本文件夹是可独立核验的归档，不是开箱即跑的训练容器。
