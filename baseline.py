import os

import numpy as np
import sumo_rl
import supersuit as ss
from stable_baselines3.common.vec_env import VecMonitor


def run_fixed_time():
    os.makedirs("outputs", exist_ok=True)

    env = sumo_rl.grid4x4(use_gui=False, out_csv_name="outputs/fixed_time")
    if not hasattr(env.unwrapped, "render_mode"):
        env.unwrapped.render_mode = None
    env = ss.pettingzoo_env_to_vec_env_v1(env)
    env = ss.concat_vec_envs_v1(env, 1, num_cpus=1, base_class="stable_baselines3")
    if not hasattr(env, "seed"):
        env.seed = lambda seed=None: None
    env = VecMonitor(env)

    obs = env.reset()
    n_envs = env.num_envs
    for step in range(720):  # 3600s / 5s delta_time
        # Cycle through 4 phases, 6 steps (30s) per phase
        phase = (step // 6) % 4
        actions = np.array([phase] * n_envs)
        obs, reward, dones, infos = env.step(actions)

    env.close()
    print("Fixed-time baseline done")


if __name__ == "__main__":
    run_fixed_time()
