"""
env.py - Wildfire Rescue Grid World Environment

A 6x6 grid world simulation for reinforcement learning with:
- Stochastic transitions (slip probability)
- Dynamic conditions (multiple fire layouts)
- Multi-objective rewards (victim rescue, safe exit, fire avoidance, energy budget)
- Exact transition model for Dynamic Programming (Value & Policy Iteration)
- Linear feature extraction for Function Approximation
- Matplotlib rendering with path tracking
"""

import random
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches


# Action definitions
ACTION_UP = 0
ACTION_DOWN = 1
ACTION_LEFT = 2
ACTION_RIGHT = 3

ACTIONS = [ACTION_UP, ACTION_DOWN, ACTION_LEFT, ACTION_RIGHT]
ACTION_NAMES = {ACTION_UP: "UP", ACTION_DOWN: "DOWN", ACTION_LEFT: "LEFT", ACTION_RIGHT: "RIGHT"}
ACTION_DELTAS = {
    ACTION_UP: (-1, 0),
    ACTION_DOWN: (1, 0),
    ACTION_LEFT: (0, -1),
    ACTION_RIGHT: (0, 1)
}

# Perpendicular slips relative to intended action
# For UP (0): left is LEFT (2), right is RIGHT (3)
# For DOWN (1): left is RIGHT (3), right is LEFT (2)
# For LEFT (2): left is DOWN (1), right is UP (0)
# For RIGHT (3): left is UP (0), right is DOWN (1)
SLIP_LEFT = {ACTION_UP: ACTION_LEFT, ACTION_DOWN: ACTION_RIGHT, ACTION_LEFT: ACTION_DOWN, ACTION_RIGHT: ACTION_UP}
SLIP_RIGHT = {ACTION_UP: ACTION_RIGHT, ACTION_DOWN: ACTION_LEFT, ACTION_LEFT: ACTION_UP, ACTION_RIGHT: ACTION_DOWN}


class WildfireRescueEnv:
    """
    Wildfire Rescue Grid World MDP Environment.

    State: (row, col, victims_rescued_bitmask, energy_left)
        - row, col: 0 to 5
        - victims_rescued_bitmask: integer 0 to 7 (bit i is 1 if victim i rescued)
        - energy_left: integer 0 to 40

    Rewards:
        - -1 per step taken
        - +30 per victim rescued
        - +100 for exiting with all 3 victims rescued
        - +40 for exiting with some victims rescued (1 or 2)
        - 0 for exiting with 0 victims rescued
        - -50 for stepping into a fire cell (terminal)
        - -20 if energy runs out (terminal)
    """

    def __init__(self, slip_prob=0.2, initial_energy=40):
        self.grid_size = 6
        self.slip_prob = slip_prob
        self.initial_energy = initial_energy

        # Grid layout definition
        self.start_pos = (0, 0)
        self.exit_cell = (5, 5)
        self.walls = {(1, 2), (2, 2), (4, 2)}
        self.victims = [(0, 4), (3, 1), (4, 4)]
        self.num_victims = len(self.victims)

        # 3 Predefined Fire Layouts
        # Layout 0 is used for fixed-condition Dynamic Programming (Value & Policy Iteration)
        self.fire_layouts = [
            {(1, 4), (2, 4), (3, 3)},  # Layout 0 (Fixed baseline)
            {(1, 3), (3, 2), (4, 1)},  # Layout 1
            {(2, 3), (3, 4), (5, 2)}   # Layout 2
        ]

        self.layout_idx = 0
        self.current_fire_layout = self.fire_layouts[0]
        self.current_state = None
        self.reset()

    def reset(self, layout_idx=None):
        """
        Reset environment for a new episode.
        If layout_idx is None, randomly pick one of the 3 fire layouts.
        Returns the initial state: (start_row, start_col, 0, initial_energy).
        """
        if layout_idx is None:
            self.layout_idx = random.randint(0, len(self.fire_layouts) - 1)
        else:
            self.layout_idx = layout_idx % len(self.fire_layouts)

        self.current_fire_layout = self.fire_layouts[self.layout_idx]
        self.current_state = (self.start_pos[0], self.start_pos[1], 0, self.initial_energy)
        return self.current_state

    def step(self, action):
        """
        Take a step in the environment with stochastic movement.
        Returns: (next_state, reward, done, info)
        """
        r, c, mask, energy = self.current_state

        # Determine stochastic action outcome
        roll = random.random()
        if roll < 1.0 - self.slip_prob:
            actual_action = action
        elif roll < 1.0 - (self.slip_prob / 2.0):
            actual_action = SLIP_LEFT[action]
        else:
            actual_action = SLIP_RIGHT[action]

        next_state, reward, done = self._transition_logic(r, c, mask, energy, actual_action)
        self.current_state = next_state
        info = {
            "layout_idx": self.layout_idx,
            "actual_action": actual_action,
            "intended_action": action
        }
        return next_state, reward, done, info

    def _transition_logic(self, r, c, mask, energy, actual_action):
        """
        Internal transition deterministic logic given the actual executed direction.
        """
        dr, dc = ACTION_DELTAS[actual_action]
        nr, nc = r + dr, c + dc

        # Check grid bounds and wall collisions (bounce back if invalid)
        if not (0 <= nr < self.grid_size and 0 <= nc < self.grid_size and (nr, nc) not in self.walls):
            nr, nc = r, c

        next_energy = energy - 1
        reward = -1.0  # Base step cost
        done = False
        new_mask = mask

        # Check fire collision
        if (nr, nc) in self.current_fire_layout:
            reward += -50.0
            done = True
        else:
            # Check victim rescue
            for v_idx, v_pos in enumerate(self.victims):
                if (nr, nc) == v_pos and not (mask & (1 << v_idx)):
                    new_mask = mask | (1 << v_idx)
                    reward += 30.0

            # Check safe exit
            if (nr, nc) == self.exit_cell:
                done = True
                if new_mask == (1 << self.num_victims) - 1:  # All victims rescued (7)
                    reward += 100.0
                elif new_mask > 0:  # Some victims rescued
                    reward += 40.0
                else:  # No victims rescued
                    reward += 0.0
            elif next_energy <= 0:
                # Energy budget exhausted
                done = True
                reward += -20.0

        next_state = (nr, nc, new_mask, next_energy)
        return next_state, reward, done

    def get_transitions(self, state, action):
        """
        Full transition model for Dynamic Programming (Value Iteration, Policy Iteration).
        Given a state and an intended action, returns list of:
            (probability, next_state, reward, done)
        Consolidates outcomes that result in identical (next_state, reward, done).
        """
        r, c, mask, energy = state
        if energy <= 0:
            return [(1.0, state, 0.0, True)]

        # Slip distribution
        p_intended = 1.0 - self.slip_prob
        p_slip = self.slip_prob / 2.0

        action_outcomes = [
            (p_intended, action),
            (p_slip, SLIP_LEFT[action]),
            (p_slip, SLIP_RIGHT[action])
        ]

        outcomes_map = {}
        for prob, act in action_outcomes:
            if prob <= 0.0:
                continue
            next_state, reward, done = self._transition_logic(r, c, mask, energy, act)
            key = (next_state, reward, done)
            outcomes_map[key] = outcomes_map.get(key, 0.0) + prob

        return [(p, s_prime, rew, d) for (s_prime, rew, d), p in outcomes_map.items()]

    def features(self, state, action):
        """
        Linear feature representation for function approximation.
        Returns a 32-dimensional numpy vector:
        - 8 base state features:
            1. normalized row (r / 5.0)
            2. normalized col (c / 5.0)
            3. normalized Manhattan distance to nearest remaining victim (or 0 if all rescued)
            4. normalized Manhattan distance to safe exit
            5. normalized Manhattan distance to nearest fire cell in current layout
            6. fraction of victims rescued (count / 3.0)
            7. fraction of energy remaining (energy / 40.0)
            8. bias term (1.0)
        - Action one-hot interaction: places the 8-dim base features into block `action`,
          yielding 8 * 4 = 32 dimensions total.
        """
        r, c, mask, energy = state

        # 1. Normalized row & col
        norm_r = r / (self.grid_size - 1.0)
        norm_c = c / (self.grid_size - 1.0)

        # 2. Distance to nearest remaining victim
        rem_victims = [v for i, v in enumerate(self.victims) if not (mask & (1 << i))]
        if rem_victims:
            min_v_dist = min(abs(r - vr) + abs(c - vc) for vr, vc in rem_victims)
            norm_v_dist = min_v_dist / (2.0 * (self.grid_size - 1.0))
        else:
            norm_v_dist = 0.0

        # 3. Distance to exit
        dist_exit = (abs(r - self.exit_cell[0]) + abs(c - self.exit_cell[1])) / (2.0 * (self.grid_size - 1.0))

        # 4. Distance to nearest fire in current layout
        if self.current_fire_layout:
            min_fire_dist = min(abs(r - fr) + abs(c - fc) for fr, fc in self.current_fire_layout)
            norm_fire_dist = min_fire_dist / (2.0 * (self.grid_size - 1.0))
        else:
            norm_fire_dist = 1.0

        # 5. Victims rescued fraction
        rescued_count = bin(mask).count('1') / float(self.num_victims)

        # 6. Normalized energy remaining
        norm_energy = energy / float(self.initial_energy)

        # 7. Bias term
        bias = 1.0

        base_features = np.array([
            norm_r,
            norm_c,
            norm_v_dist,
            dist_exit,
            norm_fire_dist,
            rescued_count,
            norm_energy,
            bias
        ], dtype=np.float64)

        # Action interaction block (32 dimensions)
        feature_vector = np.zeros(len(base_features) * len(ACTIONS), dtype=np.float64)
        offset = action * len(base_features)
        feature_vector[offset : offset + len(base_features)] = base_features

        return feature_vector

    def get_reachable_states(self):
        """
        BFS to discover all reachable non-terminal states from (0, 0, 0, initial_energy).
        Used by Dynamic Programming algorithms.
        """
        from collections import deque
        start_state = (self.start_pos[0], self.start_pos[1], 0, self.initial_energy)
        reachable = set()
        queue = deque([start_state])
        reachable.add(start_state)

        while queue:
            curr = queue.popleft()
            for a in ACTIONS:
                for prob, next_s, rew, done in self.get_transitions(curr, a):
                    if not done and next_s not in reachable:
                        reachable.add(next_s)
                        queue.append(next_s)

        return reachable

    def render(self, path=None, title="Wildfire Rescue Grid World", save_path=None, show=False):
        """
        Render the grid world using matplotlib.
        Shows walls, fires, victims, exit, agent, and optionally path trajectory.
        """
        fig, ax = plt.subplots(figsize=(7, 7))
        ax.set_xlim(0, self.grid_size)
        ax.set_ylim(self.grid_size, 0)  # Invert y so row 0 is top
        ax.set_xticks(range(self.grid_size + 1))
        ax.set_yticks(range(self.grid_size + 1))
        ax.grid(color='#bdc3c7', linestyle='-', linewidth=1.5)

        # Draw cell backgrounds
        for r in range(self.grid_size):
            for c in range(self.grid_size):
                pos = (r, c)
                if pos in self.walls:
                    rect = patches.Rectangle((c, r), 1, 1, facecolor='#2c3e50', edgecolor='#bdc3c7')
                    ax.add_patch(rect)
                    ax.text(c + 0.5, r + 0.5, "WALL", color='white', weight='bold',
                            fontsize=9, ha='center', va='center')
                elif pos in self.current_fire_layout:
                    rect = patches.Rectangle((c, r), 1, 1, facecolor='#e74c3c', edgecolor='#bdc3c7', alpha=0.85)
                    ax.add_patch(rect)
                    ax.text(c + 0.5, r + 0.5, "FIRE\n(-50)", color='white', weight='bold',
                            fontsize=8, ha='center', va='center')
                elif pos == self.exit_cell:
                    rect = patches.Rectangle((c, r), 1, 1, facecolor='#2ecc71', edgecolor='#bdc3c7', alpha=0.85)
                    ax.add_patch(rect)
                    ax.text(c + 0.5, r + 0.5, "SAFE\nEXIT", color='white', weight='bold',
                            fontsize=8, ha='center', va='center')
                elif pos in self.victims:
                    v_num = self.victims.index(pos) + 1
                    rect = patches.Rectangle((c, r), 1, 1, facecolor='#f39c12', edgecolor='#bdc3c7', alpha=0.85)
                    ax.add_patch(rect)
                    ax.text(c + 0.5, r + 0.5, f"VICTIM {v_num}\n(+30)", color='white', weight='bold',
                            fontsize=8, ha='center', va='center')
                elif pos == self.start_pos:
                    rect = patches.Rectangle((c, r), 1, 1, facecolor='#ecf0f1', edgecolor='#bdc3c7')
                    ax.add_patch(rect)
                    ax.text(c + 0.5, r + 0.2, "START", color='#34495e', weight='bold',
                            fontsize=8, ha='center', va='center')
                else:
                    rect = patches.Rectangle((c, r), 1, 1, facecolor='#fcfcfc', edgecolor='#bdc3c7')
                    ax.add_patch(rect)

        # Plot path if provided
        if path and len(path) > 0:
            coords = [(c + 0.5, r + 0.5) for (r, c) in path]
            xs, ys = zip(*coords)
            ax.plot(xs, ys, color='#2980b9', linewidth=3, marker='o', markersize=6,
                    label='Agent Path', zorder=5)

            # Draw directional arrows along the path
            for i in range(len(coords) - 1):
                dx = coords[i+1][0] - coords[i][0]
                dy = coords[i+1][1] - coords[i][1]
                if abs(dx) > 0 or abs(dy) > 0:
                    ax.annotate('', xy=coords[i+1], xytext=coords[i],
                                arrowprops=dict(arrowstyle="->", color='#1b4f72', lw=2),
                                zorder=6)

            # Highlight start and end
            ax.plot(coords[0][0], coords[0][1], 's', color='#8e44ad', markersize=10, label='Start Point', zorder=7)
            ax.plot(coords[-1][0], coords[-1][1], '*', color='#d35400', markersize=14, label='End Point', zorder=7)

        ax.set_title(f"{title} (Fire Layout {self.layout_idx})", fontsize=12, weight='bold', pad=12)
        ax.set_xlabel("Column", fontsize=10)
        ax.set_ylabel("Row", fontsize=10)
        if path:
            ax.legend(loc='lower left', fontsize=8, framealpha=0.9)

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=200, bbox_inches='tight')
        if show:
            plt.show()
        plt.close(fig)

    def render_policy(self, policy, mask=0, energy=40, title="Learned Policy", save_path=None):
        """
        Draw directional arrows indicating the policy actions for each grid cell
        given a fixed victim rescue bitmask and energy level.
        """
        arrow_symbols = {ACTION_UP: '↑', ACTION_DOWN: '↓', ACTION_LEFT: '←', ACTION_RIGHT: '→'}

        fig, ax = plt.subplots(figsize=(7, 7))
        ax.set_xlim(0, self.grid_size)
        ax.set_ylim(self.grid_size, 0)
        ax.set_xticks(range(self.grid_size + 1))
        ax.set_yticks(range(self.grid_size + 1))
        ax.grid(color='#bdc3c7', linestyle='-', linewidth=1.5)

        for r in range(self.grid_size):
            for c in range(self.grid_size):
                pos = (r, c)
                if pos in self.walls:
                    rect = patches.Rectangle((c, r), 1, 1, facecolor='#2c3e50', edgecolor='#bdc3c7')
                    ax.add_patch(rect)
                    ax.text(c + 0.5, r + 0.5, "WALL", color='white', weight='bold', fontsize=9, ha='center', va='center')
                    continue
                elif pos in self.current_fire_layout:
                    rect = patches.Rectangle((c, r), 1, 1, facecolor='#e74c3c', edgecolor='#bdc3c7', alpha=0.85)
                    ax.add_patch(rect)
                    ax.text(c + 0.5, r + 0.5, "FIRE", color='white', weight='bold', fontsize=8, ha='center', va='center')
                    continue
                elif pos == self.exit_cell:
                    rect = patches.Rectangle((c, r), 1, 1, facecolor='#2ecc71', edgecolor='#bdc3c7', alpha=0.85)
                    ax.add_patch(rect)
                    ax.text(c + 0.5, r + 0.5, "EXIT", color='white', weight='bold', fontsize=8, ha='center', va='center')
                    continue

                # Victim cell background
                if pos in self.victims and not (mask & (1 << self.victims.index(pos))):
                    rect = patches.Rectangle((c, r), 1, 1, facecolor='#fef5e7', edgecolor='#bdc3c7')
                    ax.add_patch(rect)
                    ax.text(c + 0.5, r + 0.2, f"V{self.victims.index(pos)+1}", color='#d35400', weight='bold', fontsize=8, ha='center')
                else:
                    rect = patches.Rectangle((c, r), 1, 1, facecolor='#ffffff', edgecolor='#bdc3c7')
                    ax.add_patch(rect)

                # Determine action from policy
                state = (r, c, mask, energy)
                if callable(policy):
                    a = policy(state)
                elif isinstance(policy, dict):
                    val = policy.get(state, None)
                    if val is None:
                        a = None
                    elif isinstance(val, (int, np.integer)):
                        a = val
                    else:
                        a = np.argmax(val)
                else:
                    a = None

                if a is not None:
                    ax.text(c + 0.5, r + 0.55, arrow_symbols[a], color='#2980b9', weight='bold',
                            fontsize=22, ha='center', va='center')

        rescued_str = f"{bin(mask).count('1')}/3 rescued"
        ax.set_title(f"{title}\n(State: {rescued_str}, Energy: {energy})", fontsize=11, weight='bold', pad=10)
        ax.set_xlabel("Column", fontsize=10)
        ax.set_ylabel("Row", fontsize=10)

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=200, bbox_inches='tight')
        plt.close(fig)
