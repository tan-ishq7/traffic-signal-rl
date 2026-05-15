import argparse
import os

import torch
import sumo_rl
import supersuit as ss
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import VecMonitor

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def make_env(out_csv_name):
    """Create SB3-compatible vectorized env from sumo-rl grid4x4."""
    env = sumo_rl.grid4x4(use_gui=False, out_csv_name=out_csv_name)
    if not hasattr(env.unwrapped, "render_mode"):
        env.unwrapped.render_mode = None
    env = ss.pettingzoo_env_to_vec_env_v1(env)
    env = ss.concat_vec_envs_v1(env, 1, num_cpus=1, base_class="stable_baselines3")
    if not hasattr(env, "seed"):
        env.seed = lambda seed=None: None
    return env


def train(algo, seed, timesteps):
    os.makedirs("models", exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    set_random_seed(seed)

    env = make_env(f"outputs/{algo}_seed{seed}")
    env = VecMonitor(env, filename=f"logs/{algo}_seed{seed}")

    if algo == "dqn":
        model = DQN(
            "MlpPolicy",
            env,
            learning_rate=1e-3,
            learning_starts=0,
            train_freq=1,
            target_update_interval=500,
            exploration_initial_eps=0.05,
            exploration_final_eps=0.01,
            verbose=1,
            device=DEVICE,
        )
    else:
        model = PPO(
            "MlpPolicy",
            env,
            learning_rate=6.2e-4,
            gamma=0.95,
            n_steps=256,
            ent_coef=0.09,
            vf_coef=0.04,
            max_grad_norm=0.9,
            gae_lambda=0.99,
            n_epochs=5,
            clip_range=0.3,
            batch_size=256,
            verbose=1,
            device=DEVICE,
        )

    model.learn(total_timesteps=timesteps)
    model.save(f"models/{algo}_seed{seed}")
    env.close()
    print(f"Done: {algo} seed={seed}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--algo", choices=["dqn", "ppo"], required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--timesteps", type=int, default=100000)
    args = p.parse_args()
    train(args.algo, args.seed, args.timesteps)
