
"""
algorithms.py - Reinforcement Learning Algorithms

Implements classic tabular and value function approximation RL algorithms:
1. Value Iteration (Dynamic Programming)
2. Policy Iteration (Dynamic Programming)
3. Monte Carlo Control (First-Visit, Epsilon-Greedy)
4. SARSA (On-Policy TD Control)
5. Q-Learning (Off-Policy TD Control)
6. Linear Function Approximation Q-Learning (Semi-Gradient TD Control)

Only allowed libraries: numpy, standard libraries.
Simple, modular, well-commented code following Sutton & Barto.
"""

import random
from collections import defaultdict
import numpy as np

# Actions: 0: UP, 1: DOWN, 2: LEFT, 3: RIGHT
ACTIONS = [0, 1, 2, 3]


def get_policy_action(policy, state):
    """
    Unified helper to query an action from either:
    - a callable policy function: policy(state) -> action
    - a dictionary: policy[state] -> action or Q-values
    """
    if callable(policy):
        return policy(state)
    elif isinstance(policy, dict):
        val = policy.get(state, None)
        if val is None:
            return random.choice(ACTIONS)
        elif isinstance(val, (int, np.integer)):
            return int(val)
        else:
            return int(np.argmax(val))
    else:
        return random.choice(ACTIONS)


def evaluate_policy(env, policy, episodes=500, fixed_layout=None):
    """
    Evaluate a learned policy over a set number of test episodes with greedy action selection.
    
    Parameters:
        env: WildfireRescueEnv instance
        policy: dict or callable
        episodes: number of test episodes (default 500)
        fixed_layout: int (0, 1, 2) or None for random fire layout per episode

    Returns:
        dict with metrics:
            - avg_reward: mean cumulative reward
            - std_reward: standard deviation of reward
            - rescue_rate: fraction of victims rescued (mean rescued / 3)
            - success_rate: fraction of episodes reaching exit safely
            - avg_steps: mean number of steps per episode
    """
    rewards = []
    rescues = []
    successes = []
    steps = []

    for _ in range(episodes):
        state = env.reset(layout_idx=fixed_layout)
        done = False
        ep_reward = 0.0
        step_count = 0

        while not done:
            action = get_policy_action(policy, state)
            next_state, reward, done, _ = env.step(action)
            ep_reward += reward
            step_count += 1
            state = next_state

        r, c, mask, energy = state
        victims_rescued = bin(mask).count('1')
        reached_exit = (r == env.exit_cell[0] and c == env.exit_cell[1])

        rewards.append(ep_reward)
        rescues.append(victims_rescued / float(env.num_victims))
        successes.append(1.0 if reached_exit else 0.0)
        steps.append(step_count)

    return {
        "avg_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
        "rescue_rate": float(np.mean(rescues)),
        "success_rate": float(np.mean(successes)),
        "avg_steps": float(np.mean(steps))
    }


def moving_average(data, window_size=100):
    """
    Compute 100-episode moving average of a 1D sequence for smooth plotting.
    Uses cumulative sums to handle edges cleanly.
    """
    data = np.asarray(data, dtype=np.float64)
    if len(data) < window_size:
        return np.cumsum(data) / np.arange(1, len(data) + 1)
    
    ret = np.cumsum(data, dtype=np.float64)
    ret[window_size:] = ret[window_size:] - ret[:-window_size]
    # For initial elements smaller than window_size:
    initial = np.cumsum(data[:window_size - 1]) / np.arange(1, window_size)
    full = np.concatenate([initial, ret[window_size - 1:] / float(window_size)])
    return full


# =====================================================================
# 1. VALUE ITERATION
# =====================================================================
def value_iteration(env, gamma=0.95, theta=1e-4, fixed_layout=0, callback=None):
    """
    Value Iteration solves the Bellman Optimality Equation:
        V(s) <- max_a sum_{s', r} P(s', r | s, a) [r + gamma * V(s')]
    
    Operates on a fixed fire layout (default layout 0).
    Precomputes reachable non-terminal states using BFS.

    Returns:
        Q: dict mapping state -> np.ndarray of shape (4,) with Q-values
        policy: dict mapping state -> optimal action
        reward_history: simulated training reward baseline over 500 episodes
    """
    env.reset(layout_idx=fixed_layout)
    reachable_states = env.get_reachable_states()

    # Pre-cache transitions for efficiency
    transitions = {s: [env.get_transitions(s, a) for a in ACTIONS] for s in reachable_states}

    # Initialize state values
    V = {s: 0.0 for s in reachable_states}

    iteration = 0
    while True:
        iteration += 1
        delta = 0.0
        for s in reachable_states:
            v_old = V[s]
            best_q = -1e9
            for a in ACTIONS:
                q_sa = 0.0
                for prob, s_prime, rew, done in transitions[s][a]:
                    if done:
                        q_sa += prob * rew
                    else:
                        q_sa += prob * (rew + gamma * V.get(s_prime, 0.0))
                if q_sa > best_q:
                    best_q = q_sa
            V[s] = best_q
            delta = max(delta, abs(v_old - best_q))

        if callback is not None:
            stop = callback(iteration, delta, V)
            if stop:
                break

        if delta < theta:
            break

    # Extract Q-table and greedy policy
    Q = {}
    policy = {}
    for s in reachable_states:
        q_vals = np.zeros(len(ACTIONS), dtype=np.float64)
        for a in ACTIONS:
            q_sa = 0.0
            for prob, s_prime, rew, done in transitions[s][a]:
                if done:
                    q_sa += prob * rew
                else:
                    q_sa += prob * (rew + gamma * V.get(s_prime, 0.0))
            q_vals[a] = q_sa
        Q[s] = q_vals
        policy[s] = int(np.argmax(q_vals))

    # Generate evaluation trajectory history on the training environment for visualization
    reward_history = []
    for ep in range(2000):
        s = env.reset(layout_idx=fixed_layout)
        done = False
        ep_r = 0.0
        while not done:
            a = policy.get(s, random.choice(ACTIONS))
            s_next, r, done, _ = env.step(a)
            ep_r += r
            s = s_next
        reward_history.append(ep_r)
        if callback is not None and ep % 50 == 0:
            callback(ep, ep_r, Q, policy)

    return Q, policy, reward_history


# =====================================================================
# 2. POLICY ITERATION
# =====================================================================
def policy_iteration(env, gamma=0.95, theta=1e-4, fixed_layout=0, callback=None):
    """
    Policy Iteration alternating between:
    1. Policy Evaluation:
       V(s) <- sum_{s', r} P(s', r | s, pi(s)) [r + gamma * V(s')]
    2. Policy Improvement:
       pi(s) <- argmax_a sum_{s', r} P(s', r | s, a) [r + gamma * V(s')]

    Operates on a fixed fire layout (default layout 0).

    Returns:
        Q: dict mapping state -> np.ndarray of shape (4,) with Q-values
        policy: dict mapping state -> optimal action
        reward_history: simulated training reward baseline over 500 episodes
    """
    env.reset(layout_idx=fixed_layout)
    reachable_states = env.get_reachable_states()

    transitions = {s: [env.get_transitions(s, a) for a in ACTIONS] for s in reachable_states}

    # Initialize arbitrary policy and value function
    policy = {s: 0 for s in reachable_states}
    V = {s: 0.0 for s in reachable_states}

    iteration = 0
    while True:
        iteration += 1
        # Policy Evaluation
        while True:
            delta = 0.0
            for s in reachable_states:
                v_old = V[s]
                a = policy[s]
                new_v = 0.0
                for prob, s_prime, rew, done in transitions[s][a]:
                    if done:
                        new_v += prob * rew
                    else:
                        new_v += prob * (rew + gamma * V.get(s_prime, 0.0))
                V[s] = new_v
                delta = max(delta, abs(v_old - new_v))
            if delta < theta:
                break

        # Policy Improvement
        policy_stable = True
        for s in reachable_states:
            old_action = policy[s]
            best_q = -1e9
            best_action = old_action
            for a in ACTIONS:
                q_sa = 0.0
                for prob, s_prime, rew, done in transitions[s][a]:
                    if done:
                        q_sa += prob * rew
                    else:
                        q_sa += prob * (rew + gamma * V.get(s_prime, 0.0))
                if q_sa > best_q + 1e-8:
                    best_q = q_sa
                    best_action = a
            if best_action != old_action:
                policy_stable = False
                policy[s] = best_action

        if callback is not None:
            stop = callback(iteration, 0.0, V)
            if stop:
                break

        if policy_stable:
            break

    # Extract final Q-table
    Q = {}
    for s in reachable_states:
        q_vals = np.zeros(len(ACTIONS), dtype=np.float64)
        for a in ACTIONS:
            q_sa = 0.0
            for prob, s_prime, rew, done in transitions[s][a]:
                if done:
                    q_sa += prob * rew
                else:
                    q_sa += prob * (rew + gamma * V.get(s_prime, 0.0))
            q_vals[a] = q_sa
        Q[s] = q_vals

    reward_history = []
    for ep in range(2000):
        s = env.reset(layout_idx=fixed_layout)
        done = False
        ep_r = 0.0
        while not done:
            a = policy.get(s, random.choice(ACTIONS))
            s_next, r, done, _ = env.step(a)
            ep_r += r
            s = s_next
        reward_history.append(ep_r)
        if callback is not None and ep % 50 == 0:
            callback(ep, ep_r, Q, policy)

    return Q, policy, reward_history


# =====================================================================
# 3. MONTE CARLO CONTROL (First-Visit, Epsilon-Greedy)
# =====================================================================
def monte_carlo_control(env, episodes=2000, gamma=0.95, epsilon=0.1, alpha=0.05, fixed_layout=None, callback=None):
    """
    First-Visit Monte Carlo Control with epsilon-greedy action selection.

    In each episode:
    1. Sample an entire trajectory (S_0, A_0, R_1, ..., S_T) under epsilon-greedy policy.
    2. Compute discounted returns G_t backwards from t = T-1 down to 0:
       G_t = R_{t+1} + gamma * G_{t+1}
    3. Update Q(S_t, A_t) for the first occurrence of state-action pair (S_t, A_t):
       Q(S_t, A_t) <- Q(S_t, A_t) + alpha * (G_t - Q(S_t, A_t))

    Returns:
        Q: dict mapping state -> np.ndarray of shape (4,)
        policy: dict mapping state -> greedy action
        reward_history: list of undiscounted cumulative rewards per episode
    """
    Q = defaultdict(lambda: np.zeros(len(ACTIONS), dtype=np.float64))
    N = defaultdict(lambda: np.zeros(len(ACTIONS), dtype=np.int32))
    reward_history = []

    for ep in range(episodes):
        state = env.reset(layout_idx=fixed_layout)
        episode_trajectory = []
        done = False
        total_ep_reward = 0.0

        # Generate episode
        while not done:
            # Epsilon-greedy action selection
            if random.random() < epsilon:
                action = random.choice(ACTIONS)
            else:
                action = int(np.argmax(Q[state]))

            next_state, reward, done, _ = env.step(action)
            total_ep_reward += reward
            episode_trajectory.append((state, action, reward))
            state = next_state

        reward_history.append(total_ep_reward)

        # Backward pass for first-visit discounted returns
        G = 0.0
        # Find first visit indices
        first_visits = {}
        for t, (s, a, r) in enumerate(episode_trajectory):
            if (s, a) not in first_visits:
                first_visits[(s, a)] = t

        for t in reversed(range(len(episode_trajectory))):
            s, a, r = episode_trajectory[t]
            G = gamma * G + r
            if first_visits[(s, a)] == t:
                N[s][a] += 1
                if alpha is None:
                    step_size = 1.0 / N[s][a]
                else:
                    step_size = alpha
                Q[s][a] += step_size * (G - Q[s][a])

        if callback is not None:
            stop = callback(ep, total_ep_reward, Q)
            if stop:
                break

    # Extract greedy policy
    policy = {s: int(np.argmax(q_vals)) for s, q_vals in Q.items()}
    return Q, policy, reward_history


# =====================================================================
# 4. SARSA (On-Policy TD Control)
# =====================================================================
def sarsa(env, episodes=2000, alpha=0.1, gamma=0.95, epsilon=0.1, fixed_layout=None, callback=None):
    """
    SARSA (State-Action-Reward-State-Action) on-policy temporal difference control:
        Q(S, A) <- Q(S, A) + alpha * [R + gamma * Q(S', A') - Q(S, A)]
    where A' is chosen from S' using the same epsilon-greedy policy.

    Returns:
        Q: dict mapping state -> np.ndarray of shape (4,)
        policy: dict mapping state -> greedy action
        reward_history: list of cumulative rewards per episode
    """
    Q = defaultdict(lambda: np.zeros(len(ACTIONS), dtype=np.float64))
    reward_history = []

    for ep in range(episodes):
        state = env.reset(layout_idx=fixed_layout)
        done = False
        total_reward = 0.0

        # Choose initial action A from S using epsilon-greedy
        if random.random() < epsilon:
            action = random.choice(ACTIONS)
        else:
            action = int(np.argmax(Q[state]))

        while not done:
            next_state, reward, done, _ = env.step(action)
            total_reward += reward

            if done:
                # Terminal transition: target is just reward
                target = reward
                Q[state][action] += alpha * (target - Q[state][action])
                break

            # Choose A' from S' using epsilon-greedy
            if random.random() < epsilon:
                next_action = random.choice(ACTIONS)
            else:
                next_action = int(np.argmax(Q[next_state]))

            # On-policy update
            target = reward + gamma * Q[next_state][next_action]
            Q[state][action] += alpha * (target - Q[state][action])

            state = next_state
            action = next_action

        reward_history.append(total_reward)

        if callback is not None:
            stop = callback(ep, total_reward, Q)
            if stop:
                break

    policy = {s: int(np.argmax(q_vals)) for s, q_vals in Q.items()}
    return Q, policy, reward_history


# =====================================================================
# 5. Q-LEARNING (Off-Policy TD Control)
# =====================================================================
def q_learning(env, episodes=2000, alpha=0.1, gamma=0.95, epsilon=0.1, fixed_layout=None, callback=None):
    """
    Q-Learning off-policy temporal difference control:
        Q(S, A) <- Q(S, A) + alpha * [R + gamma * max_a Q(S', a) - Q(S, A)]
    Updates toward the greedy optimal action regardless of exploratory action taken.

    Returns:
        Q: dict mapping state -> np.ndarray of shape (4,)
        policy: dict mapping state -> greedy action
        reward_history: list of cumulative rewards per episode
    """
    Q = defaultdict(lambda: np.zeros(len(ACTIONS), dtype=np.float64))
    reward_history = []

    for ep in range(episodes):
        state = env.reset(layout_idx=fixed_layout)
        done = False
        total_reward = 0.0

        while not done:
            # Epsilon-greedy action selection
            if random.random() < epsilon:
                action = random.choice(ACTIONS)
            else:
                action = int(np.argmax(Q[state]))

            next_state, reward, done, _ = env.step(action)
            total_reward += reward

            if done:
                target = reward
            else:
                target = reward + gamma * float(np.max(Q[next_state]))

            # Q-learning off-policy update
            Q[state][action] += alpha * (target - Q[state][action])
            state = next_state

        reward_history.append(total_reward)

        if callback is not None:
            stop = callback(ep, total_reward, Q)
            if stop:
                break

    policy = {s: int(np.argmax(q_vals)) for s, q_vals in Q.items()}
    return Q, policy, reward_history


# =====================================================================
# 6. LINEAR FUNCTION APPROXIMATION Q-LEARNING (Semi-Gradient TD Control)
# =====================================================================
def linear_fa_q_learning(env, episodes=2000, alpha=0.01, gamma=0.95, epsilon=0.1, fixed_layout=None, callback=None):
    """
    Semi-Gradient Q-Learning with Linear Value Function Approximation:
        Q_hat(s, a, w) = w . features(s, a)
    
    Target:
        target = R                          (if S' is terminal)
        target = R + gamma * max_a' Q_hat(S', a', w) (otherwise)

    Semi-gradient weight update:
        w <- w + alpha * [target - Q_hat(s, a, w)] * features(s, a)

    Because fire layouts change per episode, features include Manhattan distance
    to nearest fire cell, allowing the linear weights to generalize safety boundaries
    across all layouts.

    Returns:
        weights: np.ndarray of shape (32,)
        policy: callable policy function policy(state) -> action
        reward_history: list of cumulative rewards per episode
    """
    feature_dim = 32  # 8 base features * 4 actions
    weights = np.zeros(feature_dim, dtype=np.float64)
    reward_history = []

    def q_hat(s, a):
        x = env.features(s, a)
        return float(np.dot(weights, x))

    def get_action_values(s):
        # Fast evaluation using weight slicing
        vals = np.zeros(len(ACTIONS), dtype=np.float64)
        for a in ACTIONS:
            vals[a] = np.dot(weights, env.features(s, a))
        return vals

    for ep in range(episodes):
        state = env.reset(layout_idx=fixed_layout)
        done = False
        total_reward = 0.0

        while not done:
            q_vals = get_action_values(state)
            if random.random() < epsilon:
                action = random.choice(ACTIONS)
            else:
                action = int(np.argmax(q_vals))

            next_state, reward, done, _ = env.step(action)
            total_reward += reward

            # Compute target
            x = env.features(state, action)
            current_q = float(np.dot(weights, x))

            if done:
                target = reward
            else:
                next_q_vals = get_action_values(next_state)
                target = reward + gamma * float(np.max(next_q_vals))

            # Semi-gradient update
            td_error = target - current_q
            weights += alpha * td_error * x

            state = next_state

        reward_history.append(total_reward)

        if callback is not None:
            stop = callback(ep, total_reward, weights)
            if stop:
                break

    # Define greedy policy function
    def learned_policy(s):
        q_vals = get_action_values(s)
        return int(np.argmax(q_vals))

    return weights, learned_policy, reward_history
