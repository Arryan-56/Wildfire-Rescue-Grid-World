"""
train_all.py - Pre-train and serialize all 6 RL models to models/ directory.

Generates:
- models/value_iteration.pkl
- models/policy_iteration.pkl
- models/monte_carlo.pkl
- models/sarsa.pkl
- models/q_learning.pkl
- models/linear_fa.pkl

Each pickle stores:
- algorithm: str
- type: 'tabular' or 'linear_fa'
- Q: dict of Q-values (for tabular)
- weights: np.ndarray of shape (32,) (for linear_fa)
- policy: dict mapping state -> action (or callable)
- reward_history: list of episode rewards
- cell_values: 6x6 numpy array of V(s) for initial state (mask=0, energy=40)
- visit_counts: 6x6 numpy array of cell visit frequencies
- eval_metrics: dict of test benchmark performance
"""

import os
import pickle
import time
import numpy as np

from env import WildfireRescueEnv, ACTIONS
import algorithms

MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
os.makedirs(MODELS_DIR, exist_ok=True)


def compute_visitations(env, policy, episodes=200):
    """Run episodes with greedy policy and count cell visits on a 6x6 grid."""
    visits = np.zeros((env.grid_size, env.grid_size), dtype=np.int32)
    for _ in range(episodes):
        s = env.reset()
        done = False
        visits[s[0], s[1]] += 1
        while not done:
            a = algorithms.get_policy_action(policy, s)
            next_s, _, done, _ = env.step(a)
            visits[next_s[0], next_s[1]] += 1
            s = next_s
    return visits


def extract_cell_values(env, Q_or_weights, is_linear=False):
    """Extract a 6x6 grid of state values V(s) for mask=0, energy=40."""
    grid = np.zeros((env.grid_size, env.grid_size), dtype=np.float64)
    for r in range(env.grid_size):
        for c in range(env.grid_size):
            s = (r, c, 0, env.initial_energy)
            if (r, c) in env.walls:
                grid[r, c] = 0.0
            elif (r, c) in env.fire_layouts[0]:
                grid[r, c] = -50.0
            elif (r, c) == env.exit_cell:
                grid[r, c] = 0.0
            else:
                if is_linear:
                    q_vals = [float(np.dot(Q_or_weights, env.features(s, a))) for a in ACTIONS]
                    grid[r, c] = max(q_vals)
                else:
                    q_vals = Q_or_weights.get(s, None)
                    if q_vals is not None:
                        grid[r, c] = float(np.max(q_vals))
                    else:
                        grid[r, c] = 0.0
    return grid


def train_and_save_all():
    print("=" * 70)
    print("PRE-TRAINING ALL 6 ALGORITHMS FOR PYGAME APPLICATION")
    print(f"Output directory: {MODELS_DIR}")
    print("=" * 70)

    env = WildfireRescueEnv(slip_prob=0.2)
    total_start = time.time()

    # 1. Value Iteration (Layout 0)
    print("\n[1/6] Training Value Iteration...")
    t0 = time.time()
    Q_vi, pi_vi, hist_vi = algorithms.value_iteration(env, fixed_layout=0)
    eval_vi = algorithms.evaluate_policy(env, pi_vi, episodes=300, fixed_layout=0)
    visits_vi = compute_visitations(env, pi_vi)
    cell_v_vi = extract_cell_values(env, Q_vi, is_linear=False)

    vi_model = {
        "algorithm": "Value Iteration",
        "type": "tabular",
        "Q": dict(Q_vi),
        "policy": {s: int(a) for s, a in pi_vi.items()},
        "reward_history": hist_vi,
        "cell_values": cell_v_vi,
        "visit_counts": visits_vi,
        "eval_metrics": eval_vi
    }
    with open(os.path.join(MODELS_DIR, "value_iteration.pkl"), "wb") as f:
        pickle.dump(vi_model, f)
    print(f"      Done in {time.time() - t0:.2f}s | Test Rew: {eval_vi['avg_reward']:.1f}, Success: {eval_vi['success_rate']*100:.1f}%")

    # 2. Policy Iteration (Layout 0)
    print("\n[2/6] Training Policy Iteration...")
    t0 = time.time()
    Q_pi, pi_pi, hist_pi = algorithms.policy_iteration(env, fixed_layout=0)
    eval_pi = algorithms.evaluate_policy(env, pi_pi, episodes=300, fixed_layout=0)
    visits_pi = compute_visitations(env, pi_pi)
    cell_v_pi = extract_cell_values(env, Q_pi, is_linear=False)

    pi_model = {
        "algorithm": "Policy Iteration",
        "type": "tabular",
        "Q": dict(Q_pi),
        "policy": {s: int(a) for s, a in pi_pi.items()},
        "reward_history": hist_pi,
        "cell_values": cell_v_pi,
        "visit_counts": visits_pi,
        "eval_metrics": eval_pi
    }
    with open(os.path.join(MODELS_DIR, "policy_iteration.pkl"), "wb") as f:
        pickle.dump(pi_model, f)
    print(f"      Done in {time.time() - t0:.2f}s | Test Rew: {eval_pi['avg_reward']:.1f}, Success: {eval_pi['success_rate']*100:.1f}%")

    # 3. Monte Carlo Control
    print("\n[3/6] Training Monte Carlo Control (2500 episodes)...")
    t0 = time.time()
    Q_mc, pi_mc, hist_mc = algorithms.monte_carlo_control(env, episodes=2500, gamma=0.95, epsilon=0.1, alpha=0.05)
    eval_mc = algorithms.evaluate_policy(env, pi_mc, episodes=300)
    visits_mc = compute_visitations(env, pi_mc)
    cell_v_mc = extract_cell_values(env, Q_mc, is_linear=False)

    mc_model = {
        "algorithm": "Monte Carlo Control",
        "type": "tabular",
        "Q": dict(Q_mc),
        "policy": {s: int(a) for s, a in pi_mc.items()},
        "reward_history": hist_mc,
        "cell_values": cell_v_mc,
        "visit_counts": visits_mc,
        "eval_metrics": eval_mc
    }
    with open(os.path.join(MODELS_DIR, "monte_carlo.pkl"), "wb") as f:
        pickle.dump(mc_model, f)
    print(f"      Done in {time.time() - t0:.2f}s | Test Rew: {eval_mc['avg_reward']:.1f}, Rescue: {eval_mc['rescue_rate']*100:.1f}%")

    # 4. SARSA
    print("\n[4/6] Training SARSA (2500 episodes)...")
    t0 = time.time()
    Q_sarsa, pi_sarsa, hist_sarsa = algorithms.sarsa(env, episodes=2500, alpha=0.1, gamma=0.95, epsilon=0.1)
    eval_sarsa = algorithms.evaluate_policy(env, pi_sarsa, episodes=300)
    visits_sarsa = compute_visitations(env, pi_sarsa)
    cell_v_sarsa = extract_cell_values(env, Q_sarsa, is_linear=False)

    sarsa_model = {
        "algorithm": "SARSA",
        "type": "tabular",
        "Q": dict(Q_sarsa),
        "policy": {s: int(a) for s, a in pi_sarsa.items()},
        "reward_history": hist_sarsa,
        "cell_values": cell_v_sarsa,
        "visit_counts": visits_sarsa,
        "eval_metrics": eval_sarsa
    }
    with open(os.path.join(MODELS_DIR, "sarsa.pkl"), "wb") as f:
        pickle.dump(sarsa_model, f)
    print(f"      Done in {time.time() - t0:.2f}s | Test Rew: {eval_sarsa['avg_reward']:.1f}, Success: {eval_sarsa['success_rate']*100:.1f}%")

    # 5. Q-Learning
    print("\n[5/6] Training Q-Learning (2500 episodes)...")
    t0 = time.time()
    Q_ql, pi_ql, hist_ql = algorithms.q_learning(env, episodes=2500, alpha=0.1, gamma=0.95, epsilon=0.1)
    eval_ql = algorithms.evaluate_policy(env, pi_ql, episodes=300)
    visits_ql = compute_visitations(env, pi_ql)
    cell_v_ql = extract_cell_values(env, Q_ql, is_linear=False)

    ql_model = {
        "algorithm": "Q-Learning",
        "type": "tabular",
        "Q": dict(Q_ql),
        "policy": {s: int(a) for s, a in pi_ql.items()},
        "reward_history": hist_ql,
        "cell_values": cell_v_ql,
        "visit_counts": visits_ql,
        "eval_metrics": eval_ql
    }
    with open(os.path.join(MODELS_DIR, "q_learning.pkl"), "wb") as f:
        pickle.dump(ql_model, f)
    print(f"      Done in {time.time() - t0:.2f}s | Test Rew: {eval_ql['avg_reward']:.1f}, Success: {eval_ql['success_rate']*100:.1f}%")

    # 6. Linear FA Q-Learning
    print("\n[6/6] Training Linear FA Q-Learning (2500 episodes)...")
    t0 = time.time()
    w_fa, pi_fa, hist_fa = algorithms.linear_fa_q_learning(env, episodes=2500, alpha=0.01, gamma=0.95, epsilon=0.1)
    eval_fa = algorithms.evaluate_policy(env, pi_fa, episodes=300)
    visits_fa = compute_visitations(env, pi_fa)
    cell_v_fa = extract_cell_values(env, w_fa, is_linear=True)

    fa_model = {
        "algorithm": "Linear FA Q-Learning",
        "type": "linear_fa",
        "weights": w_fa,
        "reward_history": hist_fa,
        "cell_values": cell_v_fa,
        "visit_counts": visits_fa,
        "eval_metrics": eval_fa
    }
    with open(os.path.join(MODELS_DIR, "linear_fa.pkl"), "wb") as f:
        pickle.dump(fa_model, f)
    print(f"      Done in {time.time() - t0:.2f}s | Test Rew: {eval_fa['avg_reward']:.1f}, Success: {eval_fa['success_rate']*100:.1f}%")

    elapsed = time.time() - total_start
    print("\n" + "=" * 70)
    print(f"ALL 6 MODELS SAVED SUCCESSFULLY IN {elapsed:.1f} SECONDS!")
    print("=" * 70)


if __name__ == "__main__":
    train_and_save_all()
