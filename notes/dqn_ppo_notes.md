# 从 Q-learning、DQN 到 PPO

## Q-learning 的基本思想

Q-learning 学习 `Q(s,a)`：在状态 s 选择动作 a 后，长期能得到多少回报。每次交互后，它用“即时 reward + 下一状态最好动作的估计”修正当前 Q-value。如果状态和动作很少，可以用表格保存所有 Q-value；但 CartPole observation 是连续的，几乎不可能枚举所有状态。

## DQN：用神经网络近似 Q-value

DQN（Deep Q-Network）把 observation 输入神经网络，同时输出每个离散动作的 Q-value。CartPole 有两个动作，所以网络可输出 `Q(s,左)` 与 `Q(s,右)`，再选择数值较大的动作。神经网络让相近 observation 共享经验，不再需要无限大的 Q 表。

DQN 常依赖三个关键机制：

- **Replay buffer（经验回放池）**保存过去的 `(s, a, r, s', done)`，训练时随机抽样，降低连续样本的相关性并重复利用数据。
- **Target network（目标网络）**是参数更新较慢的网络，用来计算学习目标。若预测值和目标值都由同一网络快速变化，训练容易“追逐自己”；目标网络提供相对稳定的参照。
- **Epsilon-greedy**以 `1-epsilon` 概率选当前 Q-value 最大动作，以 `epsilon` 概率随机动作。训练初期 epsilon 大以加强探索，之后逐渐减小以加强利用。

DQN 很适合离散动作，但要维护 buffer、目标网络和 epsilon 调度。它通常是 off-policy：可使用旧策略收集的历史经验训练当前 Q 网络。

## Policy Gradient

Policy Gradient 不先寻找每个动作的 Q-value 再取最大值，而是直接优化带参数的策略。若一次动作带来的结果比预期好，就提高策略以后在类似 observation 下选择该动作的概率；若比预期差，就降低概率。它可自然处理随机策略和连续动作，但直接用完整回报更新时方差较大。

## Actor-Critic

Actor-Critic 用两个角色合作：

- **Actor**输出动作分布，负责“怎么做”。本项目 Actor 根据 4 维 observation 输出向左、向右的概率。
- **Critic**估计 Value，负责“当前局面大约有多好”，为 Actor 提供较低方差的学习参照。

二者通常共享或各自使用神经网络。Actor 改进动作选择，Critic 改进对未来回报的预测。

## Advantage 的直观含义

Advantage 可以理解为“这次动作的结果比当前状态下通常预期的好多少”。若 Return 为 120，而 Critic 原先估计 Value 为 100，Advantage 大致为正，说明动作序列比预期好；若实际只有 70，Advantage 为负。Actor 会提高正 Advantage 动作的概率、降低负 Advantage 动作的概率。

本项目使用 GAE（`gae_lambda=0.95`）估计 Advantage，在只看短期误差的低方差与使用更长回报的低偏差之间折中。

## PPO 的核心思想

PPO（Proximal Policy Optimization）是 on-policy Actor-Critic：先用当前策略收集一批 rollout，再用这些新数据更新策略。它希望改进策略，同时避免一次更新跨得太远。

更新时会比较新策略与收集数据时旧策略对同一动作给出的概率，形成概率比。若 Advantage 为正，算法希望提高该动作概率；若为负，希望降低。但变化过大可能让策略突然崩坏。

## PPO clipping 为什么限制更新过猛

本项目 `clip_range=0.2`。直观上，当新旧策略概率比离 1 太远时，clipping 会把用于目标的收益限制在约 `[0.8, 1.2]` 范围对应的边界，使继续把概率推得更远不再带来同样的目标收益。这样减少单批数据把策略剧烈改写的诱因。

Clipping 是稳定手段，不是绝对安全保证。学习率过大、数据太少或超参数不合适时，训练仍可能失败。

## DQN 与 PPO 的主要区别

| 方面 | DQN | PPO |
|---|---|---|
| 学习对象 | 每个离散动作的 Q-value | 策略 Actor + Value Critic |
| 动作空间 | 主要适合离散动作 | 可用于离散或连续动作 |
| 数据使用 | off-policy，可反复用 replay buffer | on-policy，主要使用当前策略的新 rollout |
| 探索 | 常用 epsilon-greedy | 从随机策略分布采样并可加熵奖励 |
| 稳定机制 | replay buffer、target network | Advantage、clipping、批量多轮更新 |
| 样本效率 | 通常较高 | 通常较低，但实现和训练行为较稳健 |

## 为什么本项目选择 PPO

CartPole 既能用 DQN，也能用 PPO。选择 PPO 不是因为 DQN 不好，而是因为：

1. Stable-Baselines3 提供成熟、简洁的 PPO 实现，适合先跑通标准训练流程。
2. PPO 同时展示 Policy Gradient、Actor-Critic、Value、Advantage 和 clipping，概念覆盖较完整。
3. 以后从离散动作扩展到连续控制时，PPO 的思路仍可继续使用。
4. 对这个简单任务，50,000 左右环境步可在 CPU 上快速获得可展示的基线。

代价是 PPO 只使用较新的 on-policy 数据，样本利用率不如 DQN。本项目也没有做两者公平对比，因此不能据本次结果声称 PPO 优于 DQN；把 DQN 作为同预算对照是合理的下一步。
