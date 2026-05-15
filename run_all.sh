#!/bin/bash
set -e

echo "=== Training DQN (3 seeds) ==="
for seed in 42 123 456; do
    echo "  seed=$seed"
    python train.py --algo dqn --seed $seed --timesteps 100000
done

echo "=== Training PPO (3 seeds) ==="
for seed in 42 123 456; do
    echo "  seed=$seed"
    python train.py --algo ppo --seed $seed --timesteps 100000
done

echo "=== Running Fixed-Time Baseline ==="
python baseline.py

echo "=== Evaluating & Plotting ==="
python evaluate.py

echo "=== All done! Check plots/ ==="
