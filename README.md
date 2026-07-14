# PPO CartPole 强化学习基线

这是一个面向强化学习初学者的最小完整项目：使用 Gymnasium 提供的 `CartPole-v1` 环境和 Stable-Baselines3 的 PPO 算法训练策略，保存模型，记录真实训练数据，绘制 reward 曲线，并在独立环境中评估模型。项目目标是“能运行、可复现、能解释”，不是研究创新。

## 1. 项目目标

- 跑通从 observation、action、reward 到策略更新的完整强化学习流程。
- 使用固定随机种子和明确版本记录，使实验尽可能可复现。
- 严格从 Gymnasium 和 Monitor 真实日志生成结果，不修改或伪造 reward。
- 用适合本科生展示的代码和中文笔记解释 PPO 基线。

## 2. CartPole 任务

小车可以向左或向右施力，目标是让竖直杆尽可能久地保持平衡。每一步 observation 含小车位置、小车速度、杆角度和杆角速度；action 为向左或向右；每存活一步得到 reward 1。杆倾角或小车位置越界会 `terminated`，达到 500 步时间上限会 `truncated`，因此单回合最高 reward 为 500。

## 3. 项目结构

```text
rl-baseline-study/
├── README.md                      # 项目入口、运行方式和真实结果
├── PROJECT_REPORT.md              # 逐文件、逐函数、参数和答辩问答
├── train_ppo_cartpole.py          # 创建环境、训练 PPO、保存模型与数据
├── plot_rewards.py                # 读取 Monitor 日志、导出 CSV、绘图
├── evaluate.py                    # 独立确定性评估并生成实验日志
├── requirements.txt               # 已验证的直接依赖
├── models/
│   └── ppo_cartpole.zip           # 训练后的 PPO 模型
├── logs/
│   └── monitor.csv                # Monitor 写入的原始真实训练日志
├── notes/
│   ├── rl_basic_concepts.md       # 强化学习基本概念
│   └── dqn_ppo_notes.md           # DQN、Policy Gradient 与 PPO
└── results/
    ├── training_rewards.csv       # 逐回合 reward、length 与滑动平均
    ├── training_summary.json      # 配置、版本和训练摘要
    ├── reward_curve.png           # 真实 reward 曲线
    ├── evaluation_results.json    # 20 回合独立评估明细
    └── experiment_log.md          # 自动生成的实验记录
```

## 4. 环境信息与安装

本次已验证环境为 Windows、Python 3.13.7，主要版本为 Gymnasium 1.3.0、Stable-Baselines3 2.9.0、PyTorch 2.13.0+cpu、NumPy 2.5.1、Matplotlib 3.11.0 和 pygame-ce 2.5.7。

项目已有 `.venv` 时无需重建。在项目根目录运行：

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

如果从零开始，可先用相同 Python 创建虚拟环境再安装依赖；复现实验时应尽量保持 Python、依赖、代码、参数和 seed 一致。

## 5. 训练、绘图与评估

训练 50,000 个请求步数（PPO 会收完最后一个 1,024 步 rollout，因此实际为 50,176 步）：

```powershell
.venv\Scripts\python.exe train_ppo_cartpole.py --total-timesteps 50000 --seed 42
```

训练脚本结束时已经自动导出 CSV 并绘图。也可以完全从原始 Monitor 日志重绘：

```powershell
.venv\Scripts\python.exe plot_rewards.py --window 20
```

在新建的环境中执行 20 回合确定性评估：

```powershell
.venv\Scripts\python.exe evaluate.py --episodes 20 --seed 42
```

默认不打开动画窗口。手工演示时可添加 `--render`；自动运行时不要添加，以免窗口阻塞。

## 6. 实验配置

| 项目 | 最终值 | 直观作用 |
|---|---:|---|
| 环境 | CartPole-v1 | 离散二动作平衡任务 |
| 算法 / 策略 | PPO / MlpPolicy | Actor-Critic 神经网络策略 |
| seed | 42 | 固定主要随机过程 |
| requested / actual timesteps | 50,000 / 50,176 | 请求步数 / 完整 rollout 后实际步数 |
| learning_rate | 0.0003 | 梯度更新步长 |
| n_steps | 1,024 | 每次更新前收集的环境步数 |
| batch_size / n_epochs | 64 / 10 | 小批量大小 / rollout 重用轮数 |
| gamma / gae_lambda | 0.99 / 0.95 | 回报折扣 / Advantage 平滑 |
| clip_range | 0.2 | 限制单次策略变化 |
| ent_coef | 0.0 | 不额外加入熵奖励 |

## 7. 真实实验结果

本结果于 2026-07-14 使用项目现有 `.venv` 实际运行得到：

- 训练 episode 数：275。
- 训练最后 20 个 episode 平均 reward：500.00。
- 训练最佳单回合 reward：500.00。
- 独立评估：20 个 episode，使用 `deterministic=True`。
- 评估 mean / std / min / max reward：500.00 / 0.00 / 500.00 / 500.00。
- 模型：`models/ppo_cartpole.zip`。
- 原始日志：`logs/monitor.csv`。

评估中 20 个回合都达到 500 步上限，说明该策略在这 20 个初始状态上稳定完成了任务。它不能证明 PPO 对所有随机种子、所有环境或所有强化学习问题都稳定有效。

## 8. Reward 曲线

![Reward Curve](results/reward_curve.png)

浅蓝线是每个 episode 的原始 reward，能看到训练本身的随机波动；红线是窗口 20 的尾部滑动平均，用于观察总体趋势。曲线数据直接来自 `logs/monitor.csv`，`plot_rewards.py` 将其转换为 `results/training_rewards.csv` 后绘制。早期回报较低，随后总体上升，最后达到 500 的任务上限。

## 9. 核心数据流

1. 环境返回 4 维 observation。
2. PPO Actor 根据 observation 给出左右动作的概率分布并采样 action。
3. CartPole 执行 action，返回新 observation、reward、`terminated`、`truncated`。
4. Monitor 在每个 episode 结束时把累计 reward、length、时间写入 `logs/monitor.csv`。
5. PPO 收集 1,024 步 rollout；Critic 估计 Value，再计算 Return 和 Advantage。
6. PPO 用 clipping 目标分小批次更新 Actor 和 Critic，随后继续采样。
7. 训练后保存模型；绘图脚本读取真实日志；评估脚本在独立环境中加载模型。

## 10. PPO 原理简述

PPO 属于 Policy Gradient 与 Actor-Critic 方法。Actor 学习“在当前 observation 下应选择哪个 action”，Critic 估计“当前状态未来大约能获得多少回报”。Advantage 比较实际结果和 Critic 的预期，告诉 Actor 某次动作是否比预期更好。PPO clipping 把新旧策略概率比限制在合理范围附近，避免一次更新把已有策略改得过猛，从而提高训练稳定性；它是稳定技巧，不保证每次训练都成功。

## 11. 局限与下一步

当前实验只使用单个训练 seed 和一个简单环境；评估只有 20 回合；没有基线算法对照、超参数消融或置信区间；训练与评估 seed 相同，虽然每回合初始状态不同，但仍不足以覆盖全部情形。

下一步可使用 5～10 个训练 seed 报告均值和标准差；加入随机策略、DQN 作为对照；比较 `n_steps`、`learning_rate`、`clip_range`；记录 TensorBoard 指标；再尝试 Acrobot 或 LunarLander。扩展时仍应先明确问题、指标和可复现实验协议。

## 12. 向导师介绍时的项目总结

本项目不是算法创新，而是一个经过真实运行验证的 PPO CartPole 基线。我完成了环境创建、策略训练、Monitor 日志记录、模型保存、独立评估和曲线生成，能够从 observation、action、reward 一直解释到 rollout、Advantage 和 clipping 更新。结果表明该配置在本次实验中完成了 CartPole-v1，但结论受单 seed 和简单任务限制。详细函数、参数和答辩问答见 `PROJECT_REPORT.md`。
