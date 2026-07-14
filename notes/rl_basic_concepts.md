# 强化学习基础概念：用 CartPole 理解

强化学习不是直接给模型“正确动作标签”，而是让它与环境反复交互，通过奖励逐渐学会行为。CartPole 是一个很适合观察这一闭环的最小例子。

## Agent 与 Environment

**Agent（智能体）**是做决定的一方。本项目中，PPO 的策略网络就是 Agent 的核心：它看到小车和杆的情况后选择向左或向右。

**Environment（环境）**是 Agent 之外、会响应动作的系统。这里是 `gymnasium.make("CartPole-v1")` 创建的物理模拟。环境根据动作更新小车位置和杆角度，并返回下一次信息。

## State 与 Observation

**State（状态）**理论上是足以描述环境当前情况的完整信息。**Observation（观测）**是环境实际交给 Agent 的信息；在部分可观测问题中它可能不是完整状态。

CartPole 返回 4 个连续数值：小车位置、小车速度、杆角度、杆角速度。在这个简单任务里可以把 observation 近似看作 state。策略网络并不“看见”动画画面，它只接收这 4 个数。

## Action 与 Reward

**Action（动作）**是 Agent 对环境的操作。CartPole 的动作空间是离散的：`0` 表示向左施力，`1` 表示向右施力。

**Reward（奖励）**是环境对刚才一步行为给出的即时标量反馈。CartPole 每保持一步就给 1 分。因此，episode reward 100 表示杆维持了约 100 步，500 表示达到环境的时间上限。Reward 是环境产生的，不是训练脚本手工填写的。

## Episode

**Episode（回合）**是从 `env.reset()` 开始，到 `terminated` 或 `truncated` 结束的一段完整交互。杆倒下或小车越界属于任务终止（`terminated=True`）；达到 500 步上限属于时间截断（`truncated=True`）。训练会经历很多 episode。

## Policy

**Policy（策略）**描述在给定 observation 时如何选择 action。PPO 的 Actor 输出左右动作的概率分布。例如它可能在某个 observation 下给出左 0.2、右 0.8。训练时从这个分布采样，有助于探索；评估中 `deterministic=True` 会选择最可能的动作。

## Return 与 Discount Factor

**Return（回报）**是从当前时刻起未来 reward 的累计，而不仅是眼前一步。若不折扣，未来每一步的 1 分都同样计入；实际算法常使用折扣。

**Discount factor（折扣因子，gamma）**控制未来 reward 的重要程度。本项目 `gamma=0.99`，表示下一步 reward 的权重乘 0.99，更远的 reward 继续衰减。gamma 太小会让 Agent 过于短视；接近 1 更重视长期平衡，但估计方差和学习难度也可能增大。

## Value Function 与 Q-value

**Value Function，V(s)** 估计“处在状态 s，之后按当前策略行动，预期还能获得多少回报”。在 PPO 中 Critic 根据 4 维 observation 输出一个 Value，用来形成学习信号。

**Q-value，Q(s,a)** 估计“在状态 s 先执行动作 a，之后继续行动，预期能获得多少回报”。在 CartPole 中，可分别想象当前向左和向右的长期效果。DQN 直接学习各离散动作的 Q-value；本项目的 PPO 则直接学习策略并使用 V(s) Critic。

## MDP

**Markov Decision Process（马尔可夫决策过程，MDP）**常用状态、动作、转移、奖励和折扣因子描述强化学习问题。“马尔可夫”表示给定当前状态后，下一状态的分布不需要再知道完整历史。CartPole 的位置、速度、角度、角速度基本包含预测下一步所需的信息，因此可建模为 MDP。

## Exploration 与 Exploitation

**Exploration（探索）**是尝试尚不确定的动作，可能发现更好的控制方式；**Exploitation（利用）**是使用当前认为最好的动作获得高回报。训练时 PPO 的随机策略同时包含两者：高概率动作体现利用，仍可能采样其他动作体现探索。评估使用确定性动作，重点测量学到的策略而不是继续探索。

只探索会一直随机，难以稳定得分；只利用则可能过早固定在不够好的策略。二者需要平衡。

## Reward Curve

**Reward curve（奖励曲线）**把 episode 放在横轴、该回合累计 reward 放在纵轴。原始曲线反映每回合真实性能和随机波动，滑动平均反映局部趋势。本项目的红线是最近最多 20 个回合的平均值；开头不足 20 回合时，使用已有回合计算，因此不会报错。

曲线上升通常说明策略在当前任务上改善，但不能单独证明算法“普遍学会了”：还应看独立评估、多随机种子、基线对照和统计误差。训练 reward 也可能受采样随机性影响，因此本项目另建环境进行 20 回合评估。

## 一次完整交互

可把 CartPole 的一个时间步记成：

```text
4 维 observation → PPO 选择左/右 action → 环境推进一步
→ 返回新 observation + reward 1 + 结束标志 → PPO 记录数据
```

这个循环构成 episode；许多 episode 的数据组成 rollout；PPO 使用 rollout 更新网络，再回到环境收集新数据。
