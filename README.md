# Reinforcement Learning for Smart Traffic Signal Control

**Dataset:** SUMO Traffic Simulation (RESCO 4x4 Grid Network)

---

## 1. Introduction

Urban traffic congestion leads to increased fuel consumption, air pollution, and commuter frustration. Traditional traffic signal controllers use fixed-time plans that cycle through green phases on a static schedule, regardless of real-time traffic conditions. This approach is inherently suboptimal because traffic demand varies throughout the day and across intersections.

Reinforcement Learning (RL) offers a data-driven alternative: an agent observes the current traffic state and learns to select signal phases that minimize vehicle waiting time. Unlike fixed-time controllers, RL agents adapt their policy based on experience, enabling them to respond dynamically to changing traffic patterns.

In this project, we train two RL algorithms — Deep Q-Network (DQN) and Proximal Policy Optimization (PPO) — to control 16 traffic signals in a 4x4 grid network simulated using SUMO (Simulation of Urban Mobility). We compare their performance against a fixed-time baseline.

## 2. MDP Formulation

We model the traffic signal control problem as a Markov Decision Process (MDP):

**State:** For each intersection, the observation vector includes:
- One-hot encoding of the current green phase
- Binary indicator for whether the minimum green time has elapsed
- Lane density (number of vehicles / lane capacity) for each incoming lane
- Queue ratio (number of stopped vehicles / lane capacity) for each incoming lane

**Action:** Discrete selection of the next green phase. The 4x4 grid network has 4 possible green phases per intersection. If the selected phase differs from the current one, a yellow transition phase is inserted automatically.

**Reward:** The `diff-waiting-time` reward function computes the change in cumulative vehicle waiting time between consecutive decision steps. A negative reward indicates that total waiting time increased; the agent learns to minimize this.

**Transition dynamics:** Governed by the SUMO microsimulation engine, which models individual vehicle movements, lane changes, and intersection conflicts at sub-second resolution.

**Episode:** One episode corresponds to 3600 simulated seconds (1 hour) of traffic. The agent makes a decision every 5 seconds (`delta_time = 5`), yielding 720 decision steps per episode.

## 3. Methodology

### 3.1 Environment

We use the RESCO 4x4 grid network bundled with the `sumo-rl` library. This network consists of 16 signalized intersections arranged in a grid, with bidirectional traffic flow. The PettingZoo multi-agent interface is used, where each intersection is controlled by a shared-parameter agent via the SuperSuit vectorization wrapper.

### 3.2 Algorithms

**DQN (Deep Q-Network):** An off-policy algorithm that approximates the Q-value function using a neural network. It uses experience replay and a target network for stable training.

| Hyperparameter | Value |
|---|---|
| Learning rate | 0.001 |
| Learning starts | 0 |
| Train frequency | 1 step |
| Target update interval | 500 steps |
| Exploration (initial) | 0.05 |
| Exploration (final) | 0.01 |
| Total timesteps | 100,000 |

**PPO (Proximal Policy Optimization):** An on-policy algorithm that uses a clipped surrogate objective to ensure stable policy updates. It collects rollouts and performs multiple epochs of mini-batch gradient descent.

| Hyperparameter | Value |
|---|---|
| Learning rate | 0.00062 |
| Discount factor | 0.95 |
| Steps per rollout | 256 |
| Entropy coefficient | 0.09 |
| Value function coefficient | 0.04 |
| GAE lambda | 0.99 |
| Epochs per update | 5 |
| Clip range | 0.3 |
| Batch size | 256 |
| Total timesteps | 100,000 |

**Fixed-Time Baseline:** Cycles through all 4 green phases in order, allocating 30 seconds (6 decision steps) to each phase equally. No learning is involved.

### 3.3 Training Setup

Each RL algorithm was trained with 3 random seeds (42, 123, 456) to account for stochastic variation. Training was performed on Apple Silicon (M-series) using the MPS backend for PyTorch acceleration. Both algorithms used a 2-layer MLP policy (`MlpPolicy`) provided by Stable-Baselines3.

## 4. Results

### 4.1 Training Reward Curves

![Training Reward Curves](plots/training_curves.png)

DQN exhibits high initial variance due to its exploration strategy but converges to near-zero reward (indicating minimal change in waiting time per step). PPO shows more stable training from the start, consistent with its on-policy nature and clipped updates.

### 4.2 Performance Comparison

| Metric | Fixed-Time | DQN (mean +/- std) | PPO (mean +/- std) |
|---|---|---|---|
| Avg Waiting Time (s) | 702.2 | **37.6 +/- 25.5** | 88.9 +/- 3.4 |
| Avg Queue Length (veh) | 35.6 | **2.3 +/- 1.7** | 2.7 +/- 0.2 |
| Avg Speed (m/s) | 1.1 | **7.0 +/- 1.9** | 6.0 +/- 0.2 |

![Performance Comparison](plots/comparison.png)

### 4.3 Key Findings

1. **Both RL agents dramatically outperform fixed-time control.** DQN reduces average waiting time by 94.6%, and PPO by 87.3%, compared to the fixed-time baseline.

2. **DQN achieves lower average waiting time but with higher variance** across seeds (std = 25.5s). This is characteristic of off-policy methods where the learned Q-function can vary significantly depending on the replay buffer contents.

3. **PPO is more consistent** (std = 3.4s), making it a more reliable choice in practice despite slightly higher average waiting time. Its on-policy updates lead to more stable convergence.

4. **Queue lengths drop from ~36 vehicles to ~2-3 vehicles** per intersection under RL control, indicating that the agents learn to clear queues efficiently rather than letting them build up.

5. **Average vehicle speed increases 5-6x** under RL control, from 1.1 m/s (near-gridlock) to 6-7 m/s (free-flowing traffic).

## 5. Conclusion

This project demonstrates that reinforcement learning can significantly improve traffic signal control compared to traditional fixed-time strategies. On a 4x4 grid network with 16 intersections, both DQN and PPO learned policies that reduced average vehicle waiting time by over 87%, cut queue lengths by over 90%, and increased average traffic speed by 5-6x.

DQN achieved the best average performance but with higher variability, while PPO offered more consistent results across different random seeds. Both approaches are viable for adaptive traffic signal control.

### Limitations and Future Work

- **Single network topology:** Results are specific to the 4x4 grid; performance on real-world networks with irregular layouts may differ.
- **Independent agents:** Each intersection makes decisions independently with shared parameters. Multi-agent RL with explicit communication between intersections could improve coordination.
- **Static demand:** The route file defines a fixed traffic demand pattern. Real traffic is non-stationary, requiring continual adaptation.
- **Simulation-to-real gap:** Policies trained in SUMO may not transfer directly to physical intersections due to modelling simplifications.
- **Scalability:** Extending to larger networks (e.g., city-scale with hundreds of intersections) would require more efficient multi-agent architectures.

## References

1. L. N. Alegre, "SUMO-RL: Reinforcement Learning using SUMO Traffic Simulator," GitHub, 2019. https://github.com/LucasAlegre/sumo-rl
2. P. A. Lopez et al., "Microscopic Traffic Simulation using SUMO," IEEE ITSC, 2018.
3. V. Mnih et al., "Human-level control through deep reinforcement learning," Nature, 2015.
4. J. Schulman et al., "Proximal Policy Optimization Algorithms," arXiv:1707.06347, 2017.
5. A. Raffin et al., "Stable-Baselines3: Reliable Reinforcement Learning Implementations," JMLR, 2021.
