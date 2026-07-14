"""Train a reproducible PPO baseline on Gymnasium CartPole-v1."""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Keep Matplotlib's cache inside the project so restricted/offline runs also work.
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".matplotlib"))

import gymnasium as gym
import matplotlib
import numpy as np
import stable_baselines3
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

from plot_rewards import generate_reward_curve, load_monitor_records, save_training_csv


PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"
LOGS_DIR = PROJECT_ROOT / "logs"
RESULTS_DIR = PROJECT_ROOT / "results"
MODEL_PATH = MODELS_DIR / "ppo_cartpole"
MONITOR_PATH = LOGS_DIR / "monitor.csv"
TRAINING_CSV_PATH = RESULTS_DIR / "training_rewards.csv"
CURVE_PATH = RESULTS_DIR / "reward_curve.png"
SUMMARY_PATH = RESULTS_DIR / "training_summary.json"

ENV_ID = "CartPole-v1"
DEFAULT_SEED = 42
DEFAULT_TOTAL_TIMESTEPS = 50_000
MOVING_AVERAGE_WINDOW = 20

# These are deliberately few and conventional so that beginners can explain them.
PPO_PARAMETERS: dict[str, Any] = {
    "learning_rate": 3e-4,  # Optimizer step size for actor and critic updates.
    "n_steps": 1024,  # Environment steps collected before each PPO update.
    "batch_size": 64,  # Samples used in one gradient mini-batch.
    "n_epochs": 10,  # Passes over each collected rollout.
    "gamma": 0.99,  # Discount factor for future rewards.
    "gae_lambda": 0.95,  # Bias/variance trade-off in advantage estimation.
    "clip_range": 0.2,  # Limits how far the policy changes in one update.
    "ent_coef": 0.0,  # No extra entropy bonus is needed for this baseline.
}


def parse_args() -> argparse.Namespace:
    """Parse optional command-line overrides and return them."""
    parser = argparse.ArgumentParser(description="使用 PPO 训练 CartPole-v1。")
    parser.add_argument(
        "--total-timesteps",
        type=int,
        default=DEFAULT_TOTAL_TIMESTEPS,
        help=f"训练环境步数（默认：{DEFAULT_TOTAL_TIMESTEPS}）。",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="随机种子。")
    return parser.parse_args()


def create_directories() -> None:
    """Create all output directories used by training."""
    for directory in (MODELS_DIR, LOGS_DIR, RESULTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def set_global_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch and prefer deterministic CPU execution."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def create_training_env(seed: int) -> Monitor:
    """Create, seed, and Monitor-wrap the CartPole training environment."""
    env = gym.make(ENV_ID)
    env.reset(seed=seed)
    env.action_space.seed(seed)
    return Monitor(env, filename=str(MONITOR_PATH), override_existing=True)


def create_model(env: Monitor, seed: int) -> PPO:
    """Create the PPO actor-critic model attached to the training environment."""
    return PPO(
        "MlpPolicy",
        env,
        seed=seed,
        verbose=1,
        device="cpu",
        **PPO_PARAMETERS,
    )


def save_training_summary(
    *,
    seed: int,
    requested_timesteps: int,
    actual_timesteps: int,
    rewards: list[float],
    lengths: list[int],
) -> dict[str, Any]:
    """Save machine-readable configuration and statistics from the real log."""
    if not rewards:
        raise ValueError("Monitor 日志中没有 episode，无法生成训练摘要。")

    tail_size = min(MOVING_AVERAGE_WINDOW, len(rewards))
    summary: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "environment": ENV_ID,
        "algorithm": "PPO",
        "policy": "MlpPolicy",
        "seed": seed,
        "requested_total_timesteps": requested_timesteps,
        "actual_total_timesteps": actual_timesteps,
        "ppo_parameters": PPO_PARAMETERS,
        "episode_count": len(rewards),
        "last_window_size": tail_size,
        "last_window_mean_reward": float(np.mean(rewards[-tail_size:])),
        "last_window_mean_length": float(np.mean(lengths[-tail_size:])),
        "best_training_episode_reward": float(np.max(rewards)),
        "versions": {
            "python": platform.python_version(),
            "gymnasium": gym.__version__,
            "stable_baselines3": stable_baselines3.__version__,
            "torch": torch.__version__,
            "numpy": np.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "artifacts": {
            "model": "models/ppo_cartpole.zip",
            "monitor_log": "logs/monitor.csv",
            "training_rewards": "results/training_rewards.csv",
            "reward_curve": "results/reward_curve.png",
        },
    }
    SUMMARY_PATH.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def main() -> None:
    """Run training, save the model, export logged rewards, and draw the curve."""
    args = parse_args()
    if args.total_timesteps <= 0:
        raise ValueError("--total-timesteps 必须是正整数。")

    create_directories()
    set_global_seed(args.seed)
    env = create_training_env(args.seed)
    try:
        model = create_model(env, args.seed)
        model.learn(total_timesteps=args.total_timesteps, progress_bar=False)
        model.save(MODEL_PATH)
        actual_timesteps = int(model.num_timesteps)
    finally:
        env.close()

    records = load_monitor_records(MONITOR_PATH)
    save_training_csv(records, TRAINING_CSV_PATH, MOVING_AVERAGE_WINDOW)
    generate_reward_curve(records, CURVE_PATH, MOVING_AVERAGE_WINDOW)
    rewards = [record.reward for record in records]
    lengths = [record.length for record in records]
    summary = save_training_summary(
        seed=args.seed,
        requested_timesteps=args.total_timesteps,
        actual_timesteps=actual_timesteps,
        rewards=rewards,
        lengths=lengths,
    )

    print("\n训练完成")
    print(f"模型：{MODEL_PATH.with_suffix('.zip')}")
    print(f"Monitor 日志：{MONITOR_PATH}")
    print(f"episode 数：{summary['episode_count']}")
    print(
        f"最后 {summary['last_window_size']} 个 episode 平均 reward："
        f"{summary['last_window_mean_reward']:.2f}"
    )
    print(f"Reward 曲线：{CURVE_PATH}")


if __name__ == "__main__":
    main()
