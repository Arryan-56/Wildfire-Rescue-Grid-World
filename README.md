# Wildfire Rescue Grid World: Reinforcement Learning Benchmark & Graphical App

An interactive university-level Reinforcement Learning simulation, graphical game application, and benchmarking operations center built with Python, Pygame, and classical RL methods (Bellman Optimality, Dynamic Programming, Monte Carlo, Temporal Difference Learning, and Semi-Gradient Linear Function Approximation).

All game graphics, particle systems, charts, and animations are **rendered 100% procedurally in code** using sub-pixel anti-aliasing (`pygame.gfxdraw`), lighting gradients, and particle physics without external downloaded assets.

---

## 🎮 How to Run

### Quick Launch (Windows)
Double-click the bundled launcher batch script:
```bat
run_game.bat
```

### Command Line Launch
Ensure requirements are installed:
```bash
pip install -r requirements.txt
```
Run the graphical game application (1280x768 HD):
```bash
python game.py
```
To run the automated course experiments and generate all PNG plots and `results.csv`:
```bash
python main.py
```
To pre-train and serialize all 6 models to `models/`:
```bash
python train_all.py
```

---

## 🕹️ Controls List

| Key / Input | Action |
|---|---|
| **Arrow Keys / W, A, S, D** | Steer the rescue agent in **PLAY (Human)** mode (UP, DOWN, LEFT, RIGHT) |
| **Left Click** | Click buttons, switch tabs, adjust episode steppers, toggle overlays, and inspect cells in **ANALYSIS** mode |
| **SPACE** | Pause / Resume playback in **WATCH** and **COMPARE** modes |
| **ESC** | Return to the **Main Menu** from any sub-mode (or exit from Menu) |
| **F11** | Toggle **Fullscreen** mode |
| **Record GIF Button** | Records live episode frames and saves an animated GIF to `results/rescue.gif` |

---

## 🧭 The 6 Game Modes & Enhancements

1. **🚀 1. TRAIN**:
   - Choose any of the 6 algorithms from an interactive selector.
   - Adjust training episodes with `[+]` / `[-]` steppers.
   - Speed controls: `1x`, `5x`, `20x`, and `MAX` non-blocking execution.
   - Toggle **Live View: ON/OFF** to observe the agent explore and learn live on the grid.
   - Live **100-Episode Moving Average Reward Line Chart** and progress bar updating in real time.
   - Automatically serializes trained models to `models/<algorithm>.pkl`.

2. **👁️ 2. WATCH (Model Replay & Q-Value Inspector)**:
   - Load any trained model from `models/` (Value Iteration, Policy Iteration, Q-Learning, SARSA, Linear FA, Monte Carlo).
   - Select Fire Layouts (Layout 1, Layout 2, Layout 3, or Random per episode).
   - Smooth agent interpolation between tiles, spinning rotor blades, and fading motion trail.
   - **Live Q-Value Inspector**: Displays 4 horizontal bars showing $Q(s, \text{UP})$, $Q(s, \text{DOWN})$, $Q(s, \text{LEFT})$, and $Q(s, \text{RIGHT})$ with the greedy action highlighted.
   - Slip events trigger an animated `"SLIP!"` badge.
   - Click **Record GIF** to output an animated rescue replay to `results/rescue.gif`.

3. **⚔️ 3. COMPARE (Split-Screen Dual Agent Race)**:
   - Runs two algorithms simultaneously (e.g. SARSA vs Q-Learning) on side-by-side grids with identical fire layouts and synchronized random seeds.
   - Each agent has independent visual tracking on its respective grid.
   - Live comparison scoreboard: real-time rewards, victims saved, remaining energy, and terminal outcomes.

4. **🎮 4. PLAY (Human Playable Mode)**:
   - Fly the rescue drone manually with Arrow keys or W, A, S, D through the stochastic fire grid.
   - Full tactical movement support (Forward, Backward, Left, Right).
   - **Tactile Collision Feedback**: Bumping into grid boundaries or stone walls triggers a visual recoil bump animation and `"WALL BUMP!"` alert.
   - Experience the 20% slip probability, energy decay (-1/step), victim rescues (+30), and fire hazard (-50).
   - End-of-mission card compares human performance against the theoretical best AI score (+131.7 pts).

5. **📈 5. ANALYSIS (Policy Overlays & Value Heatmaps)**:
   - **Interactive Cell Inspector**: Click any cell on the 6x6 grid to inspect its exact value $V(s)$, all 4 action Q-values, best action, and visit count in the side panel.
   - **Policy Arrows [↑ ↓ ← →]**: Renders vector field of optimal actions across the grid.
   - **State-Value Heatmap $V(s)$**: Color-codes expected discounted returns from bright green (safe exit approach) to deep red (fire proximity).
   - **Visit Frequency Heatmap**: Visualizes state discovery density and exploration coverage.
   - **Victim Mask Cycling**: Adjust victim rescue status (0/3, 1/3, 2/3, 3/3) to observe how the optimal policy vector field dynamically shifts towards the EXIT.

6. **📋 6. EXPERIMENT RESULTS**:
   - **Evaluation Table**: Displays `results.csv` inside Pygame with formatted headers, alternating row colors, and performance highlights.
   - **Saved Plots Viewer**: Displays all 8 generated PNG benchmark plots from `results/` with Next / Previous navigation buttons.

---

## 🧠 Mapping Game Elements to Core RL Concepts

| Game Visual Element | Mathematical RL Concept | Explanation |
|---|---|---|
| **Drone Position $(r, c)$, Energy Bar $(e)$, Victim Lights $(m)$** | **State $s \in \mathcal{S}$** | The 4-tuple $s = (r, c, m, e)$. Grid position $(r, c)$, 3-bit victim bitmask $m \in \{0..7\}$, and remaining energy budget $e \in \{0..40\}$ form the Markov state. |
| **Quadcopter Thrust Directions (UP, DOWN, LEFT, RIGHT)** | **Action $a \in \mathcal{A}$** | Discrete action space $\mathcal{A} = \{0, 1, 2, 3\}$. Forward directional chevron indicates the chosen action. |
| **"SLIP!" Indicator & Lateral Drift** | **Transition Probability $\mathcal{P}(s' \mid s, a)$** | Stochastic environment dynamics: $80\%$ intended move, $10\%$ left slip, $10\%$ right slip. Agent bounces if hitting walls or grid boundaries. |
| **Step Penalty (-1), Rescue Sparkles (+30), Exit Glow (+100), Fire Collision (-50)** | **Reward Function $\mathcal{R}(s, a, s')$** | Immediate numerical feedback balancing mission speed (-1), civilian rescue (+30), safe evacuation (+100/+40), and danger avoidance (-50). |
| **Policy Directional Arrows Overlay** | **Policy $\pi(s)$** | Mapping from states to actions $\pi: \mathcal{S} \to \mathcal{A}$. Arrow indicates $\arg\max_a Q(s, a)$. |
| **Green-to-Red Grid Cell Shading** | **State-Value Function $V(s)$** | Expected return starting from state $s$: $V(s) = \max_a Q(s, a)$. Green cells denote high future reward paths. |
| **Horizontal Q-Value Inspector Bars** | **Action-Value Function $Q(s, a)$** | Expected return taking action $a$ from state $s$: $Q(s, a) = \mathbb{E}[R_{t+1} + \gamma V(S_{t+1}) \mid S_t=s, A_t=a]$. |
| **Live Moving-Average Curve** | **Learning Convergence & Stability** | 100-episode moving average tracking value iteration backups and TD error reduction over training time. |
| **SARSA Safe Path vs Q-Learning Fire Cliff Path** | **On-Policy vs Off-Policy Control** | SARSA accounts for exploration slips, taking a wide safe detour (columns 0-1). Q-Learning assumes greedy optimal future actions, skirting adjacent to fire. |
| **Continuous Distance-to-Fire Feature** | **Linear Function Approximation** | Normalized features $\phi(s)$ enable generalization across all 3 changing fire layouts without tabular re-learning. |

---

## 🎨 Visual Styling & Procedural Sprites

All visual elements are generated procedurally with math and alpha blending:
- **Ground Tiles**: Slate concrete `#262b36` with beveled inner border highlights and corner rivets.
- **Wall Tiles**: Heavy stone masonry blocks `#3a404d` with mortar lines and specular edge lighting.
- **Safe Exit**: Glowing emerald zone `#2ecc71` with pulsating outer alpha halo rings and bracket markings.
- **Fire Cells**: Multi-layered procedural flickering flame polygons (crimson, flame orange, golden yellow), heat glow aura, rising spark particles, and smoke puffs.
- **Victims**: Stylized person silhouettes with pulsating blue/cyan circular halo; sparkle bursts and floating `"+30 RESCUE!"` text on rescue.
- **Rescue Agent**: Quadcopter drone chassis `#2980b9`, animated spinning rotor lines, forward direction chevron, and fading motion trail.

---

## 📊 Benchmark Results (500 Test Episodes)

| Algorithm | Average Reward | Reward Std | Rescue Rate (%) | Success Rate (%) | Average Steps |
|---|:---:|:---:|:---:|:---:|:---:|
| **Value Iteration (Layout 0)** | **127.07** | 72.20 | **87.3%** | **82.8%** | 20.7 |
| **Value Iteration (Random Layouts)** | 51.49 | 83.56 | 72.8% | 37.4% | 17.6 |
| **Policy Iteration (Layout 0)** | **124.26** | 74.82 | **86.3%** | **81.0%** | 20.3 |
| **Policy Iteration (Random Layouts)** | 54.55 | 84.72 | 73.5% | 38.8% | 17.8 |
| **Linear FA Q-Learning** | 18.36 | 44.90 | 33.9% | **61.0%** | **21.8** |
| **SARSA** | 23.33 | 49.82 | 67.1% | 33.6% | 32.2 |
| **Q-Learning** | 33.23 | 56.08 | 67.1% | 46.2% | 30.3 |
| **Monte Carlo Control** | -13.82 | 20.47 | 56.3% | 2.0% | 35.5 |

---

## 📦 Requirements
- `python>=3.9`
- `numpy>=1.24.0`
- `matplotlib>=3.7.0`
- `pandas>=2.0.0`
- `pygame>=2.5.0`
- `imageio>=2.30.0`
