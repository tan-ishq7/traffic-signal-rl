import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sumo_rl
import supersuit as ss
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.vec_env import VecMonitor

ALGOS = {"dqn": DQN, "ppo": PPO}
SEEDS = [42, 123, 456]
NUM_STEPS = 720  # 3600s simulation / 5s delta_time


# ── Evaluation runs ──────────────────────────────────────────────────────────


def make_vec_env(out_csv_name):
    env = sumo_rl.grid4x4(use_gui=False, out_csv_name=out_csv_name)
    if not hasattr(env.unwrapped, "render_mode"):
        env.unwrapped.render_mode = None
    env = ss.pettingzoo_env_to_vec_env_v1(env)
    env = ss.concat_vec_envs_v1(env, 1, num_cpus=1, base_class="stable_baselines3")
    if not hasattr(env, "seed"):
        env.seed = lambda seed=None: None
    return env


def evaluate_rl(algo, seed):
    """Load trained model, run one episode, sumo-rl writes CSV automatically."""
    env = make_vec_env(f"outputs/eval_{algo}_seed{seed}")
    env = VecMonitor(env)

    model = ALGOS[algo].load(f"models/{algo}_seed{seed}", env=env)
    obs = env.reset()
    for _ in range(NUM_STEPS):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, dones, infos = env.step(action)
    env.close()


def evaluate_fixed_time():
    """Run fixed-time baseline for evaluation."""
    env = make_vec_env("outputs/eval_fixed")
    env = VecMonitor(env)

    obs = env.reset()
    n_envs = env.num_envs
    for step in range(NUM_STEPS):
        phase = (step // 6) % 4
        actions = np.array([phase] * n_envs)
        obs, reward, dones, infos = env.step(actions)
    env.close()


# ── CSV parsing ──────────────────────────────────────────────────────────────


def parse_sumo_csv(pattern):
    """Read last matching sumo-rl CSV (last episode) and extract system metrics."""
    files = sorted(glob.glob(pattern))
    if not files:
        return None
    df = pd.read_csv(files[-1])  # last episode = best trained
    metrics = {}
    if "system_mean_waiting_time" in df.columns:
        metrics["avg_waiting_time"] = df["system_mean_waiting_time"].mean()
    if "system_total_stopped" in df.columns:
        metrics["avg_queue_length"] = df["system_total_stopped"].mean() / 16
    if "system_mean_speed" in df.columns:
        metrics["avg_speed"] = df["system_mean_speed"].mean()
    return metrics if metrics else None


# ── Plots ────────────────────────────────────────────────────────────────────


def plot_training_curves():
    """Reward curves from VecMonitor logs (one per seed)."""
    fig, ax = plt.subplots(figsize=(10, 6))
    has_data = False

    for algo in ["dqn", "ppo"]:
        all_rewards = []
        for f in sorted(glob.glob(f"logs/{algo}_seed*.monitor.csv")):
            df = pd.read_csv(f, skiprows=1)
            if "r" in df.columns:
                all_rewards.append(df["r"].rolling(window=20, min_periods=1).mean().values)

        if not all_rewards:
            continue
        has_data = True

        max_len = max(len(r) for r in all_rewards)
        padded = np.array(
            [np.pad(r, (0, max_len - len(r)), constant_values=np.nan) for r in all_rewards]
        )
        mean = np.nanmean(padded, axis=0)
        std = np.nanstd(padded, axis=0)

        ax.plot(mean, label=algo.upper(), linewidth=2)
        ax.fill_between(range(len(mean)), mean - std, mean + std, alpha=0.2)

    if not has_data:
        print("No monitor logs found — skipping training curves.")
        plt.close()
        return

    ax.set_xlabel("Episode (per agent)")
    ax.set_ylabel("Reward (smoothed)")
    ax.set_title("Training Reward Curves")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("plots/training_curves.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved plots/training_curves.png")


def plot_comparison():
    """Bar chart comparing fixed-time vs DQN vs PPO."""
    methods = {}

    # Fixed-time — use eval CSV, fall back to training CSV
    m = parse_sumo_csv("outputs/eval_fixed_conn*_ep*.csv")
    if not m:
        m = parse_sumo_csv("outputs/fixed_time_conn*_ep*.csv")
    if m:
        methods["Fixed-Time"] = m

    # RL agents — average across seeds (use eval CSVs, fall back to training CSVs)
    for algo in ["dqn", "ppo"]:
        seed_metrics = []
        for seed in SEEDS:
            m = parse_sumo_csv(f"outputs/eval_{algo}_seed{seed}_conn*_ep*.csv")
            if not m:
                m = parse_sumo_csv(f"outputs/{algo}_seed{seed}_conn*_ep*.csv")
            if m:
                seed_metrics.append(m)
        if seed_metrics:
            avg = {k: np.mean([s[k] for s in seed_metrics if k in s]) for k in seed_metrics[0]}
            methods[algo.upper()] = avg

    if not methods:
        print("No evaluation CSVs found — skipping comparison chart.")
        return

    names = list(methods.keys())
    colors = ["#e74c3c", "#3498db", "#2ecc71"][: len(names)]

    plot_specs = [
        ("avg_waiting_time", "Avg Waiting Time (s)"),
        ("avg_queue_length", "Avg Queue Length (veh)"),
        ("avg_speed", "Avg Speed (m/s)"),
    ]
    available = [(k, l) for k, l in plot_specs if any(k in methods.get(n, {}) for n in names)]

    if not available:
        print("No comparable metrics found.")
        return

    fig, axes = plt.subplots(1, len(available), figsize=(5 * len(available), 5))
    if len(available) == 1:
        axes = [axes]

    for ax, (key, label) in zip(axes, available):
        vals = [methods[n].get(key, 0) for n in names]
        bars = ax.bar(names, vals, color=colors)
        ax.set_ylabel(label)
        ax.set_title(label)
        ax.grid(True, alpha=0.3, axis="y")
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    f"{val:.1f}", ha="center", va="bottom", fontsize=10)

    plt.tight_layout()
    plt.savefig("plots/comparison.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved plots/comparison.png")


# ── Main ─────────────────────────────────────────────────────────────────────


def main():
    os.makedirs("plots", exist_ok=True)

    print("=== Running evaluation episodes ===")
    print("Evaluating fixed-time baseline...")
    evaluate_fixed_time()

    for algo in ["dqn", "ppo"]:
        for seed in SEEDS:
            if os.path.exists(f"models/{algo}_seed{seed}.zip"):
                print(f"Evaluating {algo.upper()} seed={seed}...")
                evaluate_rl(algo, seed)
            else:
                print(f"Skipping {algo.upper()} seed={seed} (model not found)")

    print("\n=== Generating plots ===")
    plot_training_curves()
    plot_comparison()
    print("\nDone! Check the plots/ folder.")


if __name__ == "__main__":
    main()
