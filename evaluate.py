"""Evaluate a saved PPO CartPole model in independent Gymnasium episodes."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO


PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "models" / "ppo_cartpole.zip"
RESULTS_DIR = PROJECT_ROOT / "results"
EVALUATION_PATH = RESULTS_DIR / "evaluation_results.json"
TRAINING_SUMMARY_PATH = RESULTS_DIR / "training_summary.json"
TRAINING_REWARDS_PATH = RESULTS_DIR / "training_rewards.csv"
EXPERIMENT_LOG_PATH = RESULTS_DIR / "experiment_log.md"
ENV_ID = "CartPole-v1"
DEFAULT_EPISODES = 20
DEFAULT_SEED = 42


def parse_args() -> argparse.Namespace:
    """Parse episode count, seed, and optional human rendering."""
    parser = argparse.ArgumentParser(description="独立评估 PPO CartPole 模型。")
    parser.add_argument("--episodes", type=int, default=DEFAULT_EPISODES)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--render",
        action="store_true",
        help="显示动画窗口；自动验证时不要使用此参数。",
    )
    return parser.parse_args()


def evaluate_model(
    model_path: Path, episodes: int, seed: int, render: bool = False
) -> dict[str, Any]:
    """Load a model and return statistics from fresh deterministic episodes."""
    if episodes <= 0:
        raise ValueError("--episodes 必须是正整数。")
    if not model_path.is_file():
        raise FileNotFoundError(
            f"找不到模型：{model_path}。请先运行 train_ppo_cartpole.py。"
        )

    model = PPO.load(model_path, device="cpu")
    render_mode = "human" if render else None
    env = gym.make(ENV_ID, render_mode=render_mode)
    env.action_space.seed(seed)
    rewards: list[float] = []
    lengths: list[int] = []
    try:
        for episode_index in range(episodes):
            observation, _ = env.reset(seed=seed + episode_index)
            episode_reward = 0.0
            episode_length = 0
            terminated = False
            truncated = False
            while not (terminated or truncated):
                action, _ = model.predict(observation, deterministic=True)
                observation, reward, terminated, truncated, _ = env.step(action)
                episode_reward += float(reward)
                episode_length += 1
            rewards.append(episode_reward)
            lengths.append(episode_length)
            print(
                f"Episode {episode_index + 1:02d}: "
                f"reward={episode_reward:.1f}, length={episode_length}"
            )
    finally:
        env.close()

    reward_array = np.asarray(rewards, dtype=np.float64)
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_path": "models/ppo_cartpole.zip",
        "environment": ENV_ID,
        "episodes": episodes,
        "seed": seed,
        "deterministic": True,
        "episode_rewards": rewards,
        "episode_lengths": lengths,
        "mean_reward": float(np.mean(reward_array)),
        "std_reward": float(np.std(reward_array)),
        "min_reward": float(np.min(reward_array)),
        "max_reward": float(np.max(reward_array)),
    }


def write_experiment_log(evaluation: dict[str, Any]) -> None:
    """Combine saved real training and evaluation results into Markdown."""
    if not TRAINING_SUMMARY_PATH.is_file():
        raise FileNotFoundError(
            f"找不到训练摘要：{TRAINING_SUMMARY_PATH}。请先完成训练。"
        )
    training = json.loads(TRAINING_SUMMARY_PATH.read_text(encoding="utf-8"))
    parameters = training["ppo_parameters"]
    versions = training["versions"]
    parameter_text = ", ".join(f"`{key}={value}`" for key, value in parameters.items())
    content = f"""# 实验日志

> 本文件由 `evaluate.py` 根据真实训练日志与真实评估结果生成，不含手工编造数据。

- 日期（UTC）：{evaluation['generated_at_utc']}
- Python：{versions['python']}
- 主要依赖：Gymnasium {versions['gymnasium']}，Stable-Baselines3 {versions['stable_baselines3']}，PyTorch {versions['torch']}，NumPy {versions['numpy']}，Matplotlib {versions['matplotlib']}
- 环境：{training['environment']}
- 算法与策略：{training['algorithm']} + {training['policy']}
- PPO 主要参数：{parameter_text}
- 请求/实际 total timesteps：{training['requested_total_timesteps']} / {training['actual_total_timesteps']}
- seed：{training['seed']}
- 训练 episode 数：{training['episode_count']}
- 训练后期平均 reward：最后 {training['last_window_size']} 回合为 {training['last_window_mean_reward']:.2f}
- 评估 episode 数：{evaluation['episodes']}
- 评估 reward（mean/std/min/max）：{evaluation['mean_reward']:.2f} / {evaluation['std_reward']:.2f} / {evaluation['min_reward']:.2f} / {evaluation['max_reward']:.2f}
- 模型生成：成功（`models/ppo_cartpole.zip`）
- Reward 曲线生成：成功（`results/reward_curve.png`）

## 已知问题和局限

- 仅使用一个训练随机种子，不能据此判断算法在不同随机种子下的稳定性。
- CartPole 状态和动作空间很小，结果不能直接外推到复杂控制任务。
- 评估使用 20 个固定种子的确定性回合，样本量仍然有限。
- Reward 上升只表示该任务上的策略改善，不代表掌握了通用强化学习能力。
"""
    EXPERIMENT_LOG_PATH.write_text(content, encoding="utf-8")


def save_evaluation_results(evaluation: dict[str, Any]) -> None:
    """Save evaluation JSON and refresh the human-readable experiment log."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    EVALUATION_PATH.write_text(
        json.dumps(evaluation, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_experiment_log(evaluation)


def main() -> None:
    """Run evaluation, persist results, and print summary statistics."""
    args = parse_args()
    evaluation = evaluate_model(MODEL_PATH, args.episodes, args.seed, args.render)
    save_evaluation_results(evaluation)
    print("\n评估完成")
    print(
        "mean/std/min/max reward："
        f"{evaluation['mean_reward']:.2f} / {evaluation['std_reward']:.2f} / "
        f"{evaluation['min_reward']:.2f} / {evaluation['max_reward']:.2f}"
    )
    print(f"结果：{EVALUATION_PATH}")
    print(f"实验日志：{EXPERIMENT_LOG_PATH}")


if __name__ == "__main__":
    main()
