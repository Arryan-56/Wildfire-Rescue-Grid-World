"""
main.py - Wildfire Rescue Grid World RL Experiments & Benchmarking

Conducts comprehensive experiments comparing Dynamic Programming, Monte Carlo,
Temporal Difference (SARSA, Q-Learning), and Linear Function Approximation:
1. Training curves comparison across all 6 algorithms (100-episode moving average)
2. Quantitative benchmark table (500 test episodes) saved to results/results.csv
3. Experiment A: Epsilon sensitivity (0.05, 0.1, 0.3)
4. Experiment B: Gamma discount sensitivity (0.8, 0.9, 0.99)
5. Experiment C: Slip probability sensitivity (0.0, 0.2, 0.4)
6. Experiment D: SARSA vs Q-Learning safety near fire
7. Experiment E: Tabular Q-Learning vs Linear Function Approximation across fire layouts
8. Policy visualization (directional arrows) and sample rescue episode trajectory
9. Save all artifacts to /results
"""

import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from env import WildfireRescueEnv, ACTIONS, ACTION_NAMES
from algorithms import (
    value_iteration,
    policy_iteration,
    monte_carlo_control,
    sarsa,
    q_learning,
    linear_fa_q_learning,
    evaluate_policy,
    moving_average,
    get_policy_action
)

# Output directory for results
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def experiment_1_and_2_train_and_benchmark(env):
    """
    Train all 6 algorithms, plot training reward curves, and evaluate on 500 test episodes.
    Saves:
        - results/all_algorithms_training.png
        - results/results.csv
    """
    print("\n" + "=" * 70)
    print("STEP 1 & 2: TRAINING ALL 6 ALGORITHMS & QUANTITATIVE BENCHMARK")
    print("=" * 70)

    episodes = 2500
    trained_models = {}

    # 1. Value Iteration (Layout 0 baseline)
    print("--> Running Value Iteration (Layout 0)...")
    t0 = time.time()
    q_vi, pi_vi, hist_vi = value_iteration(env, gamma=0.95, theta=1e-4, fixed_layout=0)
    print(f"    Completed in {time.time() - t0:.2f}s")
    trained_models["Value Iteration"] = (q_vi, pi_vi, hist_vi)

    # 2. Policy Iteration (Layout 0 baseline)
    print("--> Running Policy Iteration (Layout 0)...")
    t0 = time.time()
    q_pi, pi_pi, hist_pi = policy_iteration(env, gamma=0.95, theta=1e-4, fixed_layout=0)
    print(f"    Completed in {time.time() - t0:.2f}s")
    trained_models["Policy Iteration"] = (q_pi, pi_pi, hist_pi)

    # 3. Monte Carlo Control
    print(f"--> Running Monte Carlo Control ({episodes} episodes)...")
    t0 = time.time()
    q_mc, pi_mc, hist_mc = monte_carlo_control(env, episodes=episodes, gamma=0.95, epsilon=0.1, alpha=0.05)
    print(f"    Completed in {time.time() - t0:.2f}s")
    trained_models["Monte Carlo Control"] = (q_mc, pi_mc, hist_mc)

    # 4. SARSA
    print(f"--> Running SARSA ({episodes} episodes)...")
    t0 = time.time()
    q_sarsa, pi_sarsa, hist_sarsa = sarsa(env, episodes=episodes, alpha=0.1, gamma=0.95, epsilon=0.1)
    print(f"    Completed in {time.time() - t0:.2f}s")
    trained_models["SARSA"] = (q_sarsa, pi_sarsa, hist_sarsa)

    # 5. Q-Learning
    print(f"--> Running Q-Learning ({episodes} episodes)...")
    t0 = time.time()
    q_ql, pi_ql, hist_ql = q_learning(env, episodes=episodes, alpha=0.1, gamma=0.95, epsilon=0.1)
    print(f"    Completed in {time.time() - t0:.2f}s")
    trained_models["Q-Learning"] = (q_ql, pi_ql, hist_ql)

    # 6. Linear Function Approximation Q-Learning
    print(f"--> Running Linear FA Q-Learning ({episodes} episodes)...")
    t0 = time.time()
    w_fa, pi_fa, hist_fa = linear_fa_q_learning(env, episodes=episodes, alpha=0.01, gamma=0.95, epsilon=0.1)
    print(f"    Completed in {time.time() - t0:.2f}s")
    trained_models["Linear FA Q-Learning"] = (w_fa, pi_fa, hist_fa)

    # Plot training curves (100-episode moving average)
    plt.figure(figsize=(11, 6))
    colors = {
        "Value Iteration": "#2980b9",
        "Policy Iteration": "#16a085",
        "Monte Carlo Control": "#8e44ad",
        "SARSA": "#e67e22",
        "Q-Learning": "#c0392b",
        "Linear FA Q-Learning": "#27ae60"
    }

    for name, (_, _, history) in trained_models.items():
        smoothed = moving_average(history, window_size=100)
        linestyle = '--' if 'Iteration' in name else '-'
        plt.plot(smoothed, label=name, color=colors[name], linewidth=2.0, linestyle=linestyle)

    plt.title("Wildfire Rescue Grid World: Training Performance\n(100-Episode Moving Average Reward)", fontsize=13, weight='bold', pad=12)
    plt.xlabel("Episode", fontsize=11)
    plt.ylabel("Cumulative Reward", fontsize=11)
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend(loc='lower right', framealpha=0.95, fontsize=10)
    plt.tight_layout()
    plot_path = os.path.join(RESULTS_DIR, "all_algorithms_training.png")
    plt.savefig(plot_path, dpi=200)
    plt.close()
    print(f"[Saved] Training curves saved to {plot_path}")

    # Evaluate each learned policy over 500 test episodes
    print("\n--> Evaluating all policies over 500 test episodes (Greedy evaluation)...")
    benchmark_records = []
    for name, (_, policy, _) in trained_models.items():
        # For VI and PI (which solve Layout 0), evaluate on Layout 0 to test theoretical mastery,
        # and on random layouts to test adaptation.
        if "Iteration" in name:
            eval_metrics = evaluate_policy(env, policy, episodes=500, fixed_layout=0)
            eval_metrics_rand = evaluate_policy(env, policy, episodes=500, fixed_layout=None)
            benchmark_records.append({
                "Algorithm": f"{name} (Layout 0)",
                "Average Reward": round(eval_metrics["avg_reward"], 2),
                "Reward Std": round(eval_metrics["std_reward"], 2),
                "Rescue Rate (%)": round(eval_metrics["rescue_rate"] * 100, 1),
                "Success Rate (%)": round(eval_metrics["success_rate"] * 100, 1),
                "Average Steps": round(eval_metrics["avg_steps"], 1)
            })
            benchmark_records.append({
                "Algorithm": f"{name} (Random Layouts)",
                "Average Reward": round(eval_metrics_rand["avg_reward"], 2),
                "Reward Std": round(eval_metrics_rand["std_reward"], 2),
                "Rescue Rate (%)": round(eval_metrics_rand["rescue_rate"] * 100, 1),
                "Success Rate (%)": round(eval_metrics_rand["success_rate"] * 100, 1),
                "Average Steps": round(eval_metrics_rand["avg_steps"], 1)
            })
        else:
            eval_metrics = evaluate_policy(env, policy, episodes=500, fixed_layout=None)
            benchmark_records.append({
                "Algorithm": name,
                "Average Reward": round(eval_metrics["avg_reward"], 2),
                "Reward Std": round(eval_metrics["std_reward"], 2),
                "Rescue Rate (%)": round(eval_metrics["rescue_rate"] * 100, 1),
                "Success Rate (%)": round(eval_metrics["success_rate"] * 100, 1),
                "Average Steps": round(eval_metrics["avg_steps"], 1)
            })

    df = pd.DataFrame(benchmark_records)
    csv_path = os.path.join(RESULTS_DIR, "results.csv")
    df.to_csv(csv_path, index=False)
    print(f"[Saved] Benchmark results saved to {csv_path}\n")
    print(df.to_string(index=False))

    return trained_models


def experiment_a_epsilon(env):
    """
    Experiment A: Epsilon sensitivity (0.05, 0.1, 0.3) for Q-learning.
    Saves: results/exp_a_epsilon.png
    """
    print("\n" + "=" * 70)
    print("EXPERIMENT A: EPSILON SENSITIVITY (Q-LEARNING)")
    print("=" * 70)

    epsilons = [0.05, 0.1, 0.3]
    episodes = 2000
    results = {}

    plt.figure(figsize=(10, 5))
    colors = {0.05: '#2980b9', 0.1: '#e67e22', 0.3: '#c0392b'}

    for eps in epsilons:
        print(f"--> Training Q-learning with epsilon = {eps}...")
        _, pi, hist = q_learning(env, episodes=episodes, alpha=0.1, gamma=0.95, epsilon=eps)
        eval_metrics = evaluate_policy(env, pi, episodes=300)
        results[eps] = eval_metrics
        smoothed = moving_average(hist, window_size=100)
        plt.plot(smoothed, label=f"epsilon = {eps} (Test Rew: {eval_metrics['avg_reward']:.1f})",
                 color=colors[eps], linewidth=2.0)

    plt.title("Experiment A: Epsilon Sensitivity in Q-Learning\n(Exploration vs Exploitation Trade-off)", fontsize=12, weight='bold', pad=10)
    plt.xlabel("Episode", fontsize=10)
    plt.ylabel("100-Episode Moving Average Reward", fontsize=10)
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend(loc='lower right', framealpha=0.95)
    plt.tight_layout()
    plot_path = os.path.join(RESULTS_DIR, "exp_a_epsilon.png")
    plt.savefig(plot_path, dpi=200)
    plt.close()
    print(f"[Saved] Experiment A plot saved to {plot_path}")


def experiment_b_gamma(env):
    """
    Experiment B: Gamma sensitivity (0.8, 0.9, 0.99) for Q-learning.
    Saves: results/exp_b_gamma.png
    """
    print("\n" + "=" * 70)
    print("EXPERIMENT B: GAMMA DISCOUNT FACTOR SENSITIVITY")
    print("=" * 70)

    gammas = [0.8, 0.9, 0.99]
    episodes = 2000
    plt.figure(figsize=(10, 5))
    colors = {0.8: '#9b59b6', 0.9: '#3498db', 0.99: '#e74c3c'}

    for gam in gammas:
        print(f"--> Training Q-learning with gamma = {gam}...")
        _, pi, hist = q_learning(env, episodes=episodes, alpha=0.1, gamma=gam, epsilon=0.1)
        eval_metrics = evaluate_policy(env, pi, episodes=300)
        smoothed = moving_average(hist, window_size=100)
        plt.plot(smoothed, label=f"gamma = {gam} (Test Rew: {eval_metrics['avg_reward']:.1f}, Steps: {eval_metrics['avg_steps']:.1f})",
                 color=colors[gam], linewidth=2.0)

    plt.title("Experiment B: Gamma Discount Factor Sensitivity in Q-Learning\n(Myopic vs Far-Sighted Planning)", fontsize=12, weight='bold', pad=10)
    plt.xlabel("Episode", fontsize=10)
    plt.ylabel("100-Episode Moving Average Reward", fontsize=10)
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend(loc='lower right', framealpha=0.95)
    plt.tight_layout()
    plot_path = os.path.join(RESULTS_DIR, "exp_b_gamma.png")
    plt.savefig(plot_path, dpi=200)
    plt.close()
    print(f"[Saved] Experiment B plot saved to {plot_path}")


def experiment_c_slip_prob():
    """
    Experiment C: Slip probability sensitivity (0.0, 0.2, 0.4).
    Saves: results/exp_c_slip_prob.png
    """
    print("\n" + "=" * 70)
    print("EXPERIMENT C: SLIP PROBABILITY SENSITIVITY (STOCHASTIC TRANSITIONS)")
    print("=" * 70)

    slip_probs = [0.0, 0.2, 0.4]
    episodes = 2000
    plt.figure(figsize=(10, 5))
    colors = {0.0: '#27ae60', 0.2: '#f39c12', 0.4: '#c0392b'}

    for slip in slip_probs:
        print(f"--> Training Q-learning with slip_prob = {slip}...")
        custom_env = WildfireRescueEnv(slip_prob=slip)
        _, pi, hist = q_learning(custom_env, episodes=episodes, alpha=0.1, gamma=0.95, epsilon=0.1)
        eval_metrics = evaluate_policy(custom_env, pi, episodes=300)
        smoothed = moving_average(hist, window_size=100)
        plt.plot(smoothed, label=f"slip = {slip} (Test Success: {eval_metrics['success_rate']*100:.1f}%, Rew: {eval_metrics['avg_reward']:.1f})",
                 color=colors[slip], linewidth=2.0)

    plt.title("Experiment C: Impact of Stochastic Slips on Learning Stability\n(Deterministic vs Moderate vs High Slipping)", fontsize=12, weight='bold', pad=10)
    plt.xlabel("Episode", fontsize=10)
    plt.ylabel("100-Episode Moving Average Reward", fontsize=10)
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend(loc='lower right', framealpha=0.95)
    plt.tight_layout()
    plot_path = os.path.join(RESULTS_DIR, "exp_c_slip_prob.png")
    plt.savefig(plot_path, dpi=200)
    plt.close()
    print(f"[Saved] Experiment C plot saved to {plot_path}")


def experiment_d_sarsa_vs_qlearning_safety(env):
    """
    Experiment D: Compare SARSA vs Q-Learning path safety near fire.
    Trains both on fixed Layout 0 to isolate safety margins.
    Generates side-by-side path visualization and safety distance profile.
    Saves: results/exp_d_sarsa_vs_qlearning_safety.png
    """
    print("\n" + "=" * 70)
    print("EXPERIMENT D: SARSA VS Q-LEARNING PATH SAFETY NEAR FIRE")
    print("=" * 70)

    episodes = 3000
    custom_env = WildfireRescueEnv(slip_prob=0.2)

    print("--> Training SARSA on Layout 0 (On-Policy)...")
    _, pi_sarsa, _ = sarsa(custom_env, episodes=episodes, alpha=0.1, gamma=0.95, epsilon=0.1, fixed_layout=0)

    print("--> Training Q-Learning on Layout 0 (Off-Policy)...")
    _, pi_ql, _ = q_learning(custom_env, episodes=episodes, alpha=0.1, gamma=0.95, epsilon=0.1, fixed_layout=0)

    # Roll out deterministic trajectory on Layout 0
    def rollout_path(policy):
        custom_env.reset(layout_idx=0)
        s = custom_env.current_state
        path = [(s[0], s[1])]
        min_fire_dists = []
        fires = custom_env.current_fire_layout

        done = False
        step = 0
        while not done and step < 40:
            a = get_policy_action(policy, s)
            next_s, r, done = custom_env._transition_logic(s[0], s[1], s[2], s[3], a)
            path.append((next_s[0], next_s[1]))
            # Distance to nearest fire
            d_fire = min(abs(next_s[0] - fr) + abs(next_s[1] - fc) for fr, fc in fires)
            min_fire_dists.append(d_fire)
            s = next_s
            step += 1
        return path, min_fire_dists

    path_sarsa, dists_sarsa = rollout_path(pi_sarsa)
    path_ql, dists_ql = rollout_path(pi_ql)

    print(f"    SARSA Path Length: {len(path_sarsa)}, Min Fire Dist: {min(dists_sarsa) if dists_sarsa else 'N/A'}")
    print(f"    Q-Learning Path Length: {len(path_ql)}, Min Fire Dist: {min(dists_ql) if dists_ql else 'N/A'}")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Left: Grid comparison
    ax = axes[0]
    ax.set_xlim(0, custom_env.grid_size)
    ax.set_ylim(custom_env.grid_size, 0)
    ax.set_xticks(range(custom_env.grid_size + 1))
    ax.set_yticks(range(custom_env.grid_size + 1))
    ax.grid(color='#bdc3c7', linestyle='-', linewidth=1.5)

    # Draw cells
    for r in range(custom_env.grid_size):
        for c in range(custom_env.grid_size):
            pos = (r, c)
            if pos in custom_env.walls:
                ax.fill([c, c+1, c+1, c], [r, r, r+1, r+1], color='#2c3e50')
                ax.text(c + 0.5, r + 0.5, "WALL", color='white', weight='bold', fontsize=8, ha='center', va='center')
            elif pos in custom_env.fire_layouts[0]:
                ax.fill([c, c+1, c+1, c], [r, r, r+1, r+1], color='#e74c3c', alpha=0.85)
                ax.text(c + 0.5, r + 0.5, "FIRE", color='white', weight='bold', fontsize=8, ha='center', va='center')
            elif pos == custom_env.exit_cell:
                ax.fill([c, c+1, c+1, c], [r, r, r+1, r+1], color='#2ecc71', alpha=0.85)
                ax.text(c + 0.5, r + 0.5, "EXIT", color='white', weight='bold', fontsize=8, ha='center', va='center')
            elif pos in custom_env.victims:
                v_num = custom_env.victims.index(pos) + 1
                ax.fill([c, c+1, c+1, c], [r, r, r+1, r+1], color='#f39c12', alpha=0.85)
                ax.text(c + 0.5, r + 0.5, f"V{v_num}", color='white', weight='bold', fontsize=8, ha='center', va='center')

    # Draw SARSA path (blue) and QL path (red/purple)
    xs_s = [p[1] + 0.4 for p in path_sarsa]
    ys_s = [p[0] + 0.4 for p in path_sarsa]
    ax.plot(xs_s, ys_s, color='#2980b9', linewidth=3, marker='o', markersize=5, label='SARSA Path (Safer)')

    xs_q = [p[1] + 0.6 for p in path_ql]
    ys_q = [p[0] + 0.6 for p in path_ql]
    ax.plot(xs_q, ys_q, color='#8e44ad', linewidth=3, marker='s', markersize=5, linestyle='--', label='Q-Learning Path (Bolder)')

    ax.set_title("Trajectory Comparison (Fire Layout 0)", fontsize=11, weight='bold')
    ax.set_xlabel("Column")
    ax.set_ylabel("Row")
    ax.legend(loc='lower left', fontsize=9)

    # Right: Fire Distance profile per step
    ax2 = axes[1]
    ax2.plot(dists_sarsa, label='SARSA (On-Policy)', color='#2980b9', linewidth=2.5, marker='o')
    ax2.plot(dists_ql, label='Q-Learning (Off-Policy)', color='#8e44ad', linewidth=2.5, marker='s', linestyle='--')
    ax2.axhline(y=1.0, color='#e74c3c', linestyle=':', label='Immediate Danger Zone (Dist = 1)')
    ax2.set_title("Safety Margin: Distance to Nearest Fire per Step", fontsize=11, weight='bold')
    ax2.set_xlabel("Path Step", fontsize=10)
    ax2.set_ylabel("Manhattan Distance to Fire", fontsize=10)
    ax2.grid(True, linestyle=':', alpha=0.6)
    ax2.legend(loc='upper right', fontsize=9)

    plt.tight_layout()
    plot_path = os.path.join(RESULTS_DIR, "exp_d_sarsa_vs_qlearning_safety.png")
    plt.savefig(plot_path, dpi=200)
    plt.close()
    print(f"[Saved] Experiment D plot saved to {plot_path}")


def experiment_e_tabular_vs_linear_fa(env):
    """
    Experiment E: Tabular Q-learning vs Linear Function Approximation.
    - Learning speed & training curves
    - Performance evaluated on each of the 3 fire layouts separately
    Saves: results/exp_e_tabular_vs_linear_fa.png
    """
    print("\n" + "=" * 70)
    print("EXPERIMENT E: TABULAR Q-LEARNING VS LINEAR FUNCTION APPROXIMATION")
    print("=" * 70)

    episodes = 2500

    print("--> Training Tabular Q-Learning...")
    t0 = time.time()
    _, pi_tab, hist_tab = q_learning(env, episodes=episodes, alpha=0.1, gamma=0.95, epsilon=0.1)
    t_tab = time.time() - t0

    print("--> Training Linear FA Q-Learning...")
    t0 = time.time()
    w_fa, pi_fa, hist_fa = linear_fa_q_learning(env, episodes=episodes, alpha=0.01, gamma=0.95, epsilon=0.1)
    t_fa = time.time() - t0

    print(f"    Tabular training time: {t_tab:.2f}s | Linear FA training time: {t_fa:.2f}s")

    # Evaluate on each layout separately (300 episodes each)
    layout_results = {"Tabular": {}, "Linear FA": {}}
    for layout in [0, 1, 2]:
        m_tab = evaluate_policy(env, pi_tab, episodes=300, fixed_layout=layout)
        m_fa = evaluate_policy(env, pi_fa, episodes=300, fixed_layout=layout)
        layout_results["Tabular"][layout] = m_tab
        layout_results["Linear FA"][layout] = m_fa
        print(f"    Layout {layout} -> Tabular: Rew={m_tab['avg_reward']:.1f}, Succ={m_tab['success_rate']*100:.1f}% | Linear FA: Rew={m_fa['avg_reward']:.1f}, Succ={m_fa['success_rate']*100:.1f}%")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: Training curves comparison
    ax = axes[0]
    ax.plot(moving_average(hist_tab, 100), label='Tabular Q-Learning', color='#c0392b', linewidth=2)
    ax.plot(moving_average(hist_fa, 100), label='Linear FA Q-Learning', color='#27ae60', linewidth=2)
    ax.set_title("Learning Curves (100-Episode Moving Average)", fontsize=11, weight='bold')
    ax.set_xlabel("Episode", fontsize=10)
    ax.set_ylabel("Cumulative Reward", fontsize=10)
    ax.grid(True, linestyle=':', alpha=0.6)
    ax.legend(loc='lower right')

    # Right: Layout generalization bar chart
    ax2 = axes[1]
    layouts = ['Layout 0', 'Layout 1', 'Layout 2']
    x = np.arange(len(layouts))
    width = 0.35

    tab_rewards = [layout_results["Tabular"][l]["avg_reward"] for l in [0, 1, 2]]
    fa_rewards = [layout_results["Linear FA"][l]["avg_reward"] for l in [0, 1, 2]]

    rects1 = ax2.bar(x - width/2, tab_rewards, width, label='Tabular Q-Learning', color='#c0392b', alpha=0.85)
    rects2 = ax2.bar(x + width/2, fa_rewards, width, label='Linear FA Q-Learning', color='#27ae60', alpha=0.85)

    ax2.set_ylabel('Average Test Reward', fontsize=10)
    ax2.set_title('Generalization Across 3 Fire Layouts', fontsize=11, weight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(layouts)
    ax2.grid(True, linestyle=':', alpha=0.6, axis='y')
    ax2.legend()

    # Add values on top of bars
    for rect in rects1 + rects2:
        h = rect.get_height()
        va = 'bottom' if h >= 0 else 'top'
        ax2.annotate(f'{h:.1f}',
                     xy=(rect.get_x() + rect.get_width() / 2, h),
                     xytext=(0, 3 if h >= 0 else -10),
                     textcoords="offset points",
                     ha='center', va=va, fontsize=9, weight='bold')

    plt.tight_layout()
    plot_path = os.path.join(RESULTS_DIR, "exp_e_tabular_vs_linear_fa.png")
    plt.savefig(plot_path, dpi=200)
    plt.close()
    print(f"[Saved] Experiment E plot saved to {plot_path}")


def experiment_policy_and_episode_visualization(env, trained_models):
    """
    Render directional policy arrows and one complete rescue episode.
    Saves:
        - results/policy_arrows.png
        - results/rescue_episode_path.png
    """
    print("\n" + "=" * 70)
    print("POLICY & RESCUE EPISODE VISUALIZATION")
    print("=" * 70)

    # Use Value Iteration policy (optimal on layout 0) for cleanest arrow illustration
    _, pi_vi, _ = trained_models["Value Iteration"]

    # 1. Render policy arrows for initial state (mask = 0, energy = 40)
    arrow_path = os.path.join(RESULTS_DIR, "policy_arrows.png")
    env.render_policy(pi_vi, mask=0, energy=40, title="Optimal Policy Action Field (Value Iteration)", save_path=arrow_path)
    print(f"[Saved] Policy arrow field saved to {arrow_path}")

    # 2. Simulate one rescue episode on Layout 0
    env.reset(layout_idx=0)
    s = env.current_state
    trajectory = [(s[0], s[1])]
    done = False
    total_reward = 0.0

    while not done:
        a = get_policy_action(pi_vi, s)
        next_s, r, done, _ = env.step(a)
        total_reward += r
        trajectory.append((next_s[0], next_s[1]))
        s = next_s

    r, c, mask, energy = s
    rescued_count = bin(mask).count('1')
    episode_path = os.path.join(RESULTS_DIR, "rescue_episode_path.png")
    env.render(path=trajectory,
               title=f"Sample Rescue Episode (Reward: {total_reward:.0f}, Rescued: {rescued_count}/3)",
               save_path=episode_path)
    print(f"[Saved] Sample rescue episode path saved to {episode_path}")


def main():
    start_time = time.time()
    print("=" * 70)
    print("WILDFIRE RESCUE GRID WORLD - REINFORCEMENT LEARNING COURSE PROJECT")
    print("=" * 70)

    # Initialize Environment
    env = WildfireRescueEnv(slip_prob=0.2, initial_energy=40)

    # Run Part 1 & 2: All 6 algorithms + benchmark CSV
    trained_models = experiment_1_and_2_train_and_benchmark(env)

    # Run Part 3: Experiment A (Epsilon sensitivity)
    experiment_a_epsilon(env)

    # Run Part 4: Experiment B (Gamma sensitivity)
    experiment_b_gamma(env)

    # Run Part 5: Experiment C (Slip probability sensitivity)
    experiment_c_slip_prob()

    # Run Part 6: Experiment D (SARSA vs Q-Learning safety near fire)
    experiment_d_sarsa_vs_qlearning_safety(env)

    # Run Part 7: Experiment E (Tabular vs Linear FA)
    experiment_e_tabular_vs_linear_fa(env)

    # Run Part 8: Policy Arrows & Rescue Episode Visualization
    experiment_policy_and_episode_visualization(env, trained_models)

    elapsed = time.time() - start_time
    print("\n" + "=" * 70)
    print(f"ALL EXPERIMENTS COMPLETED SUCCESSFULLY IN {elapsed:.1f} SECONDS!")
    print(f"All artifacts saved in: {RESULTS_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()
