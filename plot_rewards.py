"""Convert Stable-Baselines3 Monitor data into a CSV and reward plot."""

from __future__ import annotations

import argparse
import csv
import os
from dataclasses import dataclass
from pathlib import Path

# Avoid relying on write access to the user's global Matplotlib cache directory.
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".matplotlib"))

import matplotlib

matplotlib.use("Agg")  # Plot successfully on machines without a display window.
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_MONITOR_PATH = PROJECT_ROOT / "logs" / "monitor.csv"
DEFAULT_CSV_PATH = PROJECT_ROOT / "results" / "training_rewards.csv"
DEFAULT_PLOT_PATH = PROJECT_ROOT / "results" / "reward_curve.png"
DEFAULT_WINDOW = 20


@dataclass(frozen=True)
class EpisodeRecord:
    """One completed training episode read from the Monitor CSV."""

    reward: float
    length: int
    elapsed_seconds: float


def load_monitor_records(monitor_path: Path) -> list[EpisodeRecord]:
    """Read real episode reward, length, and time values from a Monitor file."""
    if not monitor_path.is_file():
        raise FileNotFoundError(
            f"找不到训练日志：{monitor_path}。请先运行 train_ppo_cartpole.py。"
        )

    with monitor_path.open("r", encoding="utf-8", newline="") as file:
        data_lines = [line for line in file if not line.startswith("#")]

    reader = csv.DictReader(data_lines)
    required_columns = {"r", "l", "t"}
    if reader.fieldnames is None or not required_columns.issubset(reader.fieldnames):
        raise ValueError(
            f"Monitor 日志缺少列 {sorted(required_columns)}：{monitor_path}"
        )

    records = [
        EpisodeRecord(
            reward=float(row["r"]),
            length=int(row["l"]),
            elapsed_seconds=float(row["t"]),
        )
        for row in reader
    ]
    if not records:
        raise ValueError(f"训练日志为空：{monitor_path}")
    return records


def moving_average(values: list[float], window: int) -> list[float]:
    """Return a trailing average, also working when episodes < window."""
    if window <= 0:
        raise ValueError("滑动窗口必须是正整数。")
    averages: list[float] = []
    running_sum = 0.0
    for index, value in enumerate(values):
        running_sum += value
        if index >= window:
            running_sum -= values[index - window]
        current_size = min(index + 1, window)
        averages.append(running_sum / current_size)
    return averages


def save_training_csv(
    records: list[EpisodeRecord], output_path: Path, window: int = DEFAULT_WINDOW
) -> None:
    """Write episode data and its trailing average to a beginner-friendly CSV."""
    if not records:
        raise ValueError("没有 episode 数据可保存。")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rewards = [record.reward for record in records]
    averages = moving_average(rewards, window)
    with output_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["episode", "reward", "episode_length", "elapsed_seconds", f"moving_average_{window}"]
        )
        for episode, (record, average) in enumerate(zip(records, averages), start=1):
            writer.writerow(
                [episode, record.reward, record.length, record.elapsed_seconds, average]
            )


def generate_reward_curve(
    records: list[EpisodeRecord], output_path: Path, window: int = DEFAULT_WINDOW
) -> None:
    """Plot raw episode rewards and the trailing moving average."""
    if not records:
        raise ValueError("没有 episode 数据可绘图。")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rewards = [record.reward for record in records]
    episodes = list(range(1, len(rewards) + 1))
    averages = moving_average(rewards, window)

    fig, axis = plt.subplots(figsize=(10, 6))
    axis.plot(episodes, rewards, color="#4C78A8", alpha=0.32, linewidth=1, label="Raw reward")
    axis.plot(
        episodes,
        averages,
        color="#E45756",
        linewidth=2.2,
        label=f"Moving average (window={window})",
    )
    axis.set_title("PPO Training on CartPole-v1")
    axis.set_xlabel("Episode")
    axis.set_ylabel("Episode reward")
    axis.grid(True, linestyle="--", alpha=0.35)
    axis.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    """Parse standalone plotting options."""
    parser = argparse.ArgumentParser(description="从真实 Monitor 日志重绘 reward 曲线。")
    parser.add_argument("--monitor", type=Path, default=DEFAULT_MONITOR_PATH)
    parser.add_argument("--csv-output", type=Path, default=DEFAULT_CSV_PATH)
    parser.add_argument("--plot-output", type=Path, default=DEFAULT_PLOT_PATH)
    parser.add_argument("--window", type=int, default=DEFAULT_WINDOW)
    return parser.parse_args()


def main() -> None:
    """Load one Monitor log and regenerate both data and image outputs."""
    args = parse_args()
    records = load_monitor_records(args.monitor)
    save_training_csv(records, args.csv_output, args.window)
    generate_reward_curve(records, args.plot_output, args.window)
    print(f"已读取 {len(records)} 个真实训练 episode。")
    print(f"CSV：{args.csv_output.resolve()}")
    print(f"曲线：{args.plot_output.resolve()}")


if __name__ == "__main__":
    main()
