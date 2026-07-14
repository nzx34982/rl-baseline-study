# 实验日志

> 本文件由 `evaluate.py` 根据真实训练日志与真实评估结果生成，不含手工编造数据。

- 日期（UTC）：2026-07-14T06:59:46.965974+00:00
- Python：3.13.7
- 主要依赖：Gymnasium 1.3.0，Stable-Baselines3 2.9.0，PyTorch 2.13.0+cpu，NumPy 2.5.1，Matplotlib 3.11.0
- 环境：CartPole-v1
- 算法与策略：PPO + MlpPolicy
- PPO 主要参数：`learning_rate=0.0003`, `n_steps=1024`, `batch_size=64`, `n_epochs=10`, `gamma=0.99`, `gae_lambda=0.95`, `clip_range=0.2`, `ent_coef=0.0`
- 请求/实际 total timesteps：50000 / 50176
- seed：42
- 训练 episode 数：275
- 训练后期平均 reward：最后 20 回合为 500.00
- 评估 episode 数：100
- 评估 reward（mean/std/min/max）：500.00 / 0.00 / 500.00 / 500.00
- 模型生成：成功（`models/ppo_cartpole.zip`）
- Reward 曲线生成：成功（`results/reward_curve.png`）

## 已知问题和局限

- 仅使用一个训练随机种子，不能据此判断算法在不同随机种子下的稳定性。
- CartPole 状态和动作空间很小，结果不能直接外推到复杂控制任务。
- 评估使用 20 个固定种子的确定性回合，样本量仍然有限。
- Reward 上升只表示该任务上的策略改善，不代表掌握了通用强化学习能力。
