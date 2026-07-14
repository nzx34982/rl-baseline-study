# PPO CartPole 基线项目最终报告

## 1. 实际创建的文件

| 文件 | 用途 |
|---|---|
| `train_ppo_cartpole.py` | 固定随机种子，创建并 Monitor 包装训练环境，创建 PPO，训练、保存模型、导出训练数据和曲线 |
| `plot_rewards.py` | 读取真实 `monitor.csv`，处理短窗口，写逐回合 CSV，绘制原始 reward 和滑动平均 |
| `evaluate.py` | 加载模型，在独立环境中运行确定性评估，保存 JSON，生成实验日志 |
| `requirements.txt` | 记录项目直接依赖和本次实际验证版本 |
| `README.md` | 项目介绍、目录、运行步骤、配置、真实结果、数据流、局限和后续计划 |
| `notes/rl_basic_concepts.md` | 结合 CartPole 解释 Agent、MDP、Value、reward curve 等基础概念 |
| `notes/dqn_ppo_notes.md` | 解释 Q-learning、DQN、Policy Gradient、Actor-Critic、Advantage、PPO clipping 及对比 |
| `models/ppo_cartpole.zip` | Stable-Baselines3 保存的 Actor、Critic、超参数等模型数据 |
| `logs/monitor.csv` | Monitor 在真实训练中逐 episode 写入的原始 `r,l,t` 日志 |
| `results/training_rewards.csv` | 便于阅读的 episode、reward、length、时间和 20 回合滑动平均 |
| `results/training_summary.json` | 训练配置、依赖版本、episode 数和后期指标，用于自动生成实验记录 |
| `results/reward_curve.png` | 从 Monitor 数据生成的真实训练曲线 |
| `results/evaluation_results.json` | 20 个评估回合的 reward、length 与汇总统计 |
| `results/experiment_log.md` | 根据训练摘要与评估 JSON 自动生成的实验日志 |
| `.gitignore` | 忽略虚拟环境、IDE、缓存和字节码，不删除现有 `.venv` |

## 2. 实际运行的命令

所有命令均在 `C:\Users\聂之翔\Documents\rl-baseline-study` 下使用原有 `.venv` 执行：

```powershell
# 基本语法与导入检查
.venv\Scripts\python.exe -m py_compile train_ppo_cartpole.py plot_rewards.py evaluate.py
.venv\Scripts\python.exe -c "import train_ppo_cartpole, plot_rewards, evaluate; print('导入检查通过')"

# 真实训练；训练末尾也会自动生成 CSV 和曲线
.venv\Scripts\python.exe train_ppo_cartpole.py --total-timesteps 50000 --seed 42

# 独立从原始 Monitor 日志重绘
.venv\Scripts\python.exe plot_rewards.py --window 20

# 在新环境中评估并生成 JSON、实验日志
.venv\Scripts\python.exe evaluate.py --episodes 20 --seed 42
```

最终还执行了产物非空、CSV/Monitor 一致、JSON 数量和图像格式等验证，见本报告最后一节。

## 3. 真实实验结果

- 请求 total timesteps：50,000；实际：50,176。PPO 每次收集完整的 `n_steps=1024` rollout，最后一次不会只收 848 步，所以实际步数向上到 49 个 rollout。
- 训练 episode 数：275。
- 训练后期 reward：最后 20 个 episode 平均 500.00；最佳训练 episode 500.00。
- 评估 episode：20，`deterministic=True`，每回合 reset seed 依次为 42～61。
- 评估 mean / std / min / max：500.00 / 0.00 / 500.00 / 500.00。
- 模型路径：`models/ppo_cartpole.zip`。
- Reward curve：`results/reward_curve.png`。

在 CartPole-v1 中，500 是时间上限。20 个评估回合全部达到 500，说明保存的策略在本次评估集合上完成任务。这个结果不等于对任意 seed 都必然成功，也不代表 PPO 在复杂任务上同样有效。

## 4. 完整数据流

1. **Observation**：`env.reset()` 或 `env.step()` 给出 `[小车位置, 小车速度, 杆角度, 杆角速度]`。
2. **PPO Actor 输出动作分布**：`MlpPolicy` 的 Actor 把 4 维 observation 映射为左、右两个动作的概率。
3. **选择 Action**：训练时按分布采样以兼顾探索；评估时 `deterministic=True` 选择最可能动作。
4. **CartPole 执行动作**：环境推进动力学一步。
5. **返回新数据**：`step` 返回新 observation、reward、`terminated`、`truncated` 和 info。每存活一步 reward 为 1。
6. **收集 rollout**：PPO 连续收集 1,024 个环境步，同时 Monitor 在 episode 结束时把累计 reward 和 episode length 写到日志。
7. **Critic 估计 Value**：Critic 估计每个 observation 之后的预期折扣回报。
8. **计算 Return 和 Advantage**：Return 表示实际累计回报目标；Advantage 表示结果相对 Critic 预期好或差多少，GAE 用 `gamma=0.99`、`gae_lambda=0.95` 平滑估计。
9. **PPO clipping 更新 Actor 和 Critic**：rollout 被切成 64 个样本的小批量并训练 10 轮。Actor 的概率比受到 `clip_range=0.2` 限制，Critic 拟合 Value 目标。
10. **重复训练**：用更新后的策略继续采样，直到超过请求的 50,000 步并完成最后一个 rollout。
11. **保存模型**：`model.save()` 产生 `ppo_cartpole.zip`；Monitor 日志作为训练数据来源保留。
12. **生成结果**：绘图模块从日志读取 `r,l,t`，写 CSV 并绘制原始线和滑动平均。
13. **独立评估**：新建不带 Monitor 的 CartPole 环境，加载模型，运行 20 个确定性回合，写 JSON 和实验日志。

## 5. 逐脚本、逐 import 和逐函数说明

### 5.1 `train_ppo_cartpole.py`

**Imports**：`argparse` 解析步数和 seed；`json` 保存训练摘要；`os` 在导入 Matplotlib 前把缓存放入项目；`random` 固定 Python 随机数；`datetime/timezone` 记录 UTC 时间；`Path` 可靠拼接 Windows 路径；`Any` 标注可含不同类型的配置字典；`gymnasium` 创建环境；`numpy` 计算均值；`stable_baselines3`、`torch` 提供版本与训练；`PPO` 创建模型；`Monitor` 记录 episode；从 `plot_rewards` 导入日志解析、CSV 和绘图函数，避免重复逻辑。

- `parse_args() -> argparse.Namespace`：无显式输入，读取命令行；输出含 `total_timesteps` 与 `seed` 的 Namespace。
- `create_directories() -> None`：无输入输出；用 `mkdir(parents=True, exist_ok=True)` 创建 `models/logs/results`，重复运行也安全。
- `set_global_seed(seed: int) -> None`：输入整数 seed；固定 Python、NumPy、PyTorch，设置 PyTorch 单线程与确定性算法。固定 seed 能减少随机差异，但不同硬件、库版本仍可能造成差异。
- `create_training_env(seed: int) -> Monitor`：输入 seed；`gym.make(ENV_ID)` 是训练环境真正创建的位置。随后 reset、给 action space 设 seed，再由 `Monitor` 包装并返回。
- `create_model(env: Monitor, seed: int) -> PPO`：输入训练环境和 seed；`PPO("MlpPolicy", env, ...)` 是模型创建位置；输出未训练的 PPO 对象。Actor 与 Critic 都由 Stable-Baselines3 按 MLP 策略建立。
- `save_training_summary(...) -> dict[str, Any]`：输入 seed、请求/实际步数、真实 rewards 和 lengths；检查非空，计算最后最多 20 回合均值，输出字典并写 JSON。
- `main() -> None`：组织整个流程。检查步数、建目录、设 seed、建环境和模型、调用 `learn`、保存模型，确保环境在 `finally` 中关闭；再读日志、写 CSV、绘图、保存摘要并打印结果。

训练 reward 来自 Gymnasium 的 `env.step()`；SB3 在内部累计，Monitor 在 episode 结束时把总和写入 `monitor.csv`。代码没有生成假 reward。`model.save(MODEL_PATH)` 自动添加 `.zip`；评估使用 `PPO.load()` 恢复。

### 5.2 `plot_rewards.py`

**Imports**：`argparse` 提供独立绘图命令；`csv` 读写日志；`os` 设置项目内 Matplotlib 缓存；`dataclass` 定义简单不可变记录；`Path` 管理输入输出路径；`matplotlib`/`pyplot` 以 `Agg` 后端在无窗口环境保存 PNG。

- `EpisodeRecord`：包含一个 episode 的 `reward: float`、`length: int`、`elapsed_seconds: float`。
- `load_monitor_records(monitor_path: Path) -> list[EpisodeRecord]`：输入 Monitor 路径；检查文件、跳过 `#` 元数据行、检查 `r/l/t` 列、转换类型；空日志会给初学者可读错误；输出 episode 列表。
- `moving_average(values: list[float], window: int) -> list[float]`：输入数值序列和正窗口；维护 running sum，输出等长尾部平均。前 19 个 episode 使用已有 1～19 个数据，因此 episode 少于窗口也正确。
- `save_training_csv(records, output_path, window) -> None`：输入记录、路径、窗口；输出含 episode 编号、原始 reward、length、时间与移动平均的 UTF-8 CSV。
- `generate_reward_curve(records, output_path, window) -> None`：输入相同记录；画浅蓝原始 reward 与红色移动平均，加标题、轴名、图例、网格，保存 PNG 并关闭 figure。
- `parse_args()` 与 `main()`：允许从其他日志路径重绘；默认仍指向本项目真实日志。

Reward curve 的转换链是：`logs/monitor.csv` 的 r/l/t → `EpisodeRecord` → reward 列表及移动平均 → `training_rewards.csv` 与 `reward_curve.png`。两项输出共用同一内存记录，避免图和表不一致。

### 5.3 `evaluate.py`

**Imports**：`argparse` 处理 episode、seed、render；`json` 读写训练摘要和评估结果；`datetime/timezone` 写时间；`Path` 处理路径；`Any` 表示异构结果字典；`gymnasium` 创建独立环境；`numpy` 计算统计量；`PPO` 加载模型。

- `parse_args()`：默认 20 回合、seed 42、不渲染；`--render` 才打开窗口。
- `evaluate_model(model_path, episodes, seed, render=False) -> dict`：检查 episode 和模型，`PPO.load` 加载；`gym.make` 在这里创建与训练对象不同的独立环境。每回合用 `seed + episode_index` reset，反复 `model.predict(..., deterministic=True)` 和 `env.step()`，直到 `terminated or truncated`，累计 reward 与 length，最后返回明细及 mean/std/min/max。
- `write_experiment_log(evaluation) -> None`：读取真实训练摘要和当前评估字典，生成 Markdown。若缺训练摘要就明确报错。
- `save_evaluation_results(evaluation) -> None`：写 `evaluation_results.json` 并刷新实验日志。
- `main()`：串联参数解析、评估、保存和摘要打印。

`deterministic=True` 表示不从 Actor 概率分布随机采样，而选分布中最可能的动作，减少评估噪声。它不等于物理环境完全没有随机性，所以每个回合仍显式设置 reset seed。

`terminated` 表示任务本身达到终止状态，例如杆倒或小车越界；`truncated` 表示外部限制截断，例如 CartPole 到 500 步。无论哪个为真，当前 episode 都应结束。本项目用 `while not (terminated or truncated)` 正确处理二者。

## 6. 关键参数及变大/变小的可能影响

- **`MlpPolicy`**：使用多层感知机处理向量 observation，并包含 Actor/Critic。它不是数值大小参数。若是图像 observation 应考虑 CNN；对 4 维 CartPole 用 MLP 足够。
- **`total_timesteps=50000`**：环境交互预算。变大通常给更多学习机会但耗时增加，也不保证持续改善；变小更快，却可能尚未收敛。
- **`learning_rate=3e-4`**：梯度步长。变大可能学得快但更新震荡甚至破坏策略；变小较稳却可能在预算内学不完。
- **`n_steps=1024`**：每次 PPO 更新前每个环境收集的步数。变大能提供更大、相关性相对低的 rollout，但更新间隔和内存上升；变小更新频繁，Advantage 估计可能更噪。
- **`batch_size=64`**：每次梯度计算使用样本数。变大梯度更平滑、更新次数减少且占内存多；变小更新更噪但有时有正则化效果。应整除 rollout 大小，本项目 64 整除 1024。
- **`gamma=0.99`**：未来 reward 折扣。更大更重视长期平衡，但 Value 估计跨度和方差增大；更小更短视，可能难学长期任务。
- **`gae_lambda=0.95`**：GAE 偏差—方差折中。接近 1 更依赖长回报、偏差较小但方差较高；变小更依赖 Critic、方差低但 Critic 不准时偏差增大。
- **`clip_range=0.2`**：允许的新旧策略概率变化范围。变大限制更松、可能更新快也可能不稳；变小更保守，可能需要更多数据和时间。
- **`ent_coef=0.0`**：熵奖励权重。增大鼓励动作分布更随机、探索更强，但过大会妨碍形成稳定策略；减到 0 不额外鼓励探索，仍可由随机策略采样探索。
- **`seed=42`**：随机过程初值。改成其他数字并非“更好或更坏”，而是另一条实验轨迹；应运行多个 seed 判断稳健性。
- **`verbose=1`**：控制训练日志详细程度。变大只影响输出信息，不应改变算法；设 0 更安静但不利于观察进度。
- **`n_epochs=10`**：同一 rollout 被优化的轮数。变大提高数据利用率但更可能过拟合这批 on-policy 数据；变小更新保守、样本利用少。

## 7. 导师可能提问与回答（18 题）

### 1. 为什么选择 PPO？

PPO 的实现成熟、训练较稳，而且能在一个项目中展示 Policy Gradient、Actor-Critic、Value、Advantage 和 clipping。它也能扩展到连续动作。本项目选择它是教学与工程基线选择，不代表它总优于其他算法。

### 2. 为什么选择 CartPole？

它 observation 和动作都简单、CPU 训练快、reward 含义直观，适合检查完整数据流。缺点是任务太简单，结论不能直接外推到真实控制。

### 3. 为什么不用 DQN？

DQN 完全可以解决 CartPole。这里先用 PPO 是为了学习策略梯度和 Actor-Critic；DQN 的 replay buffer、target network 和 epsilon-greedy 会作为下一步对照，而不是因为 DQN 不适合。

### 4. Reward curve 说明了什么？

原始曲线展示逐回合表现和波动，滑动平均显示总体从约几十分上升到 500。它说明当前配置在本次训练中的行为改善，不说明所有 seed 都相同。

### 5. Reward 上升是否就能证明算法学会了？

不能单靠训练曲线。还要避免数据泄漏或手工修改，并进行独立评估、多 seed、基线对照和统计分析。本项目做了独立 20 回合评估，但多 seed 仍缺失。

### 6. 如何保证实验可复现？

记录 Python 和依赖版本、代码、超参数、seed、请求和实际步数；固定 Python/NumPy/PyTorch/环境 seed；保留原始 Monitor 日志。这里说“尽可能可复现”，因为硬件、底层库和并行行为仍可能造成差异。

### 7. PPO 的 Actor 和 Critic 分别是什么？

Actor 输出动作概率，决定如何行动；Critic 输出当前 observation 的 Value，估计未来回报。Critic 帮助构造较低方差的 Advantage，Actor 据此更新。

### 8. Advantage 是什么？

它衡量某动作带来的结果相对当前状态平均预期好多少。正值应提高该动作概率，负值应降低；本项目用 GAE 做估计。

### 9. Clipping 是什么？

它限制新旧策略对已采样动作概率比带来的优化收益。概率变化超过约 20% 后，继续推得更远不会获得同样目标收益，从而减少一次更新过猛。

### 10. 为什么实际 timesteps 是 50,176 而不是 50,000？

SB3 PPO 按完整 rollout 训练，`n_steps=1024`。48 个 rollout 是 49,152，仍不足 50,000；收完第 49 个就是 50,176。这样 Advantage 与 batch 结构保持完整。

### 11. Reward 和 episode reward 从哪里来？

每一步 reward 由 CartPole 的 `env.step()` 返回。Monitor 在 episode 结束时累计这些 reward 并写 `r`；脚本读取 `r` 绘图，没有手工生成。

### 12. 训练和评估有什么区别？

训练会采样动作、收集 rollout 并更新网络；评估加载冻结的模型，不更新参数，使用新环境和确定性动作来测量性能。

### 13. 为什么评估用 deterministic=True？

它选择 Actor 最可能动作，减少因动作采样造成的波动，便于比较。若研究随机策略本身，也可以额外报告 stochastic evaluation，但本基线先使用标准确定性评估。

### 14. terminated 和 truncated 有何区别？

前者是任务自然终止，如杆倒；后者是时间上限等外部限制。本项目用二者的逻辑或结束 episode，达到 500 通常是 truncated。

### 15. 为什么训练 reward 在 CartPole 中等于 episode length？

因为每存活一步 reward 都为 1，累计多少步就有多少分。其他环境不一定如此，例如可能有负奖励或不同尺度。

### 16. 项目还有什么不足？

只有单训练 seed、简单环境、20 回合评估，没有 DQN 对照、超参数消融、置信区间和训练/评估 seed 分离协议。达到 500 还存在指标天花板，无法区分更强策略。

### 17. 下一步怎么扩展？

先用 5～10 个 seed 重复 PPO，报告均值标准差和学习曲线置信带；再在相同步数预算下加入随机策略与 DQN；随后做关键参数消融，最后再尝试更复杂环境。

### 18. 为什么不用训练环境直接评估？

独立创建环境可以明确隔离训练和测量，避免残留 episode 状态或包装器统计影响，也让评估 seed 与回合逻辑可控。模型参数不因评估改变。

## 8. 联系导师用项目介绍（约 200 字）

老师您好，我近期主动补习了强化学习的基本概念，并完成了一个可复现的 PPO CartPole 入门基线。项目使用 Gymnasium 和 Stable-Baselines3，在固定环境、依赖版本、超参数与随机种子的条件下，跑通了训练日志记录、模型保存、reward 曲线生成和独立评估流程；所有图表和统计都来自真实运行数据。我目前能够解释 observation、action、reward、rollout、Actor-Critic、Advantage 与 PPO clipping 之间的关系，也清楚单随机种子和简单环境带来的局限。我希望有机会进入课题组继续参与真实研究任务，愿意先从论文与代码复现、规范实验、数据处理和基础工程工作做起，在实践中继续学习。

## 9. 结果应如何诚实表述

推荐说法是：“该 PPO 配置在本次 seed 42 的 50,176 步训练后，最后 20 个训练回合平均 500；独立的 20 个确定性评估回合均达到 500 步上限。”不要说“证明 PPO 一定收敛”“我已经精通强化学习”或“形成了创新算法”。

## 10. 验证清单

- 三个 Python 文件通过 `py_compile` 和导入检查。
- 模型、Monitor 日志、训练 CSV、PNG、评估 JSON、实验日志均存在且非空。
- Monitor 和训练 CSV 都有 275 个 episode，逐行 reward、length、elapsed time 相同。
- `evaluation_results.json` 有 20 个 reward 与 20 个 length，汇总统计可由明细重新计算。
- `reward_curve.png` 是有效 PNG，包含原始 reward、20 回合滑动平均、标题、轴名、图例和网格。
- 现有 `.venv` 未删除、未重建，Python 未升级或替换。
