"""
game.py - Wildfire Rescue Grid World Graphical Application (Pygame)

Full professional graphical desktop interface for the Wildfire Rescue Grid World
Reinforcement Learning environment.

Resolution: 1280x768 (High-Definition Dark Disaster-Rescue Theme)
Engine: Sub-pixel anti-aliasing (pygame.gfxdraw), particle physics,
smooth interpolation, collision recoil, and procedural vector graphics.

6 Interactive Modes:
1. TRAIN: Live algorithm training with progress bar, updating chart, and live agent toggle.
2. WATCH: High-fidelity model replay with Q-value bar inspector, layout selector, and GIF recorder.
3. COMPARE: Split-screen dual-agent race (e.g. SARSA vs Q-Learning) on synchronized seed.
4. PLAY: Human playable mode with Arrow keys/WASD, recoil bump feedback, score comparison vs best AI.
5. ANALYSIS: Grid overlays (Policy Arrows, Value Heatmap V(s), Visit Count Heatmap, Interactive Cell Inspector).
6. EXPERIMENT RESULTS: results.csv interactive table and PNG plot viewer.

Controls:
- Mouse: Fully clickable UI for all controls
- Arrow keys / W, A, S, D: Navigation in PLAY mode
- SPACE: Pause / Resume in simulation modes
- ESC: Return to Main Menu
- F11: Toggle Fullscreen
"""

import math
import os
import pickle
import random
import time
import pygame
import numpy as np

from env import WildfireRescueEnv, ACTIONS, ACTION_NAMES
import algorithms
from sprites import (
    draw_ground_tile,
    draw_wall_tile,
    draw_exit_tile,
    draw_fire_tile,
    draw_victim,
    draw_agent,
    draw_slip_badge,
    particle_system,
    COLOR_BG_DARK,
    COLOR_GRID_BG
)
from ui import (
    Button,
    LiveChart,
    ProgressBar,
    draw_energy_bar,
    draw_victims_status,
    draw_q_values,
    TableViewer,
    PlotImageViewer,
    ModalDialog,
    COLOR_PANEL_BG,
    COLOR_PANEL_BORDER,
    COLOR_CARD_BG,
    COLOR_BTN_DEFAULT,
    COLOR_TEXT_PRIMARY,
    COLOR_TEXT_SECONDARY,
    COLOR_TEXT_MUTED,
    COLOR_ACCENT_BLUE,
    COLOR_ACCENT_GREEN,
    COLOR_ACCENT_RED,
    COLOR_ACCENT_YELLOW,
    COLOR_ACCENT_ORANGE
)

# Optional imageio for GIF recording
try:
    import imageio
    IMAGEIO_AVAILABLE = True
except ImportError:
    IMAGEIO_AVAILABLE = False


# High-Definition Window Constants
WINDOW_WIDTH = 1280
WINDOW_HEIGHT = 768
GRID_TILE_SIZE = 102
GRID_ORIGIN_X = 35
GRID_ORIGIN_Y = 84

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
CSV_PATH = os.path.join(RESULTS_DIR, "results.csv")

# State Machine Modes
MODE_MENU = "MENU"
MODE_TRAIN = "TRAIN"
MODE_WATCH = "WATCH"
MODE_COMPARE = "COMPARE"
MODE_PLAY = "PLAY"
MODE_ANALYSIS = "ANALYSIS"
MODE_RESULTS = "RESULTS"


class WildfireGameApp:
    def __init__(self):
        # Enable Windows DPI awareness for crisp, unblurred rendering
        try:
            import ctypes
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass

        pygame.init()
        pygame.display.set_caption("Wildfire Rescue Grid World - RL Operations Center")
        try:
            self.screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT), pygame.RESIZABLE | pygame.SCALED)
        except pygame.error:
            self.screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
        self.clock = pygame.time.Clock()
        self.running = True
        self.is_fullscreen = False

        self.mode = MODE_MENU
        self.env = WildfireRescueEnv(slip_prob=0.2)

        # Global fonts
        self.font_title = pygame.font.SysFont("segoeui,arial", 20, bold=True)
        self.font_sub = pygame.font.SysFont("segoeui,arial", 12)
        self.font_hud = pygame.font.SysFont("segoeui,arial", 13, bold=True)
        self.font_banner = pygame.font.SysFont("segoeui,arial", 15, bold=True)

        # Persistent Top HUD Menu Back Button (clickable in all sub-modes)
        self.btn_hud_menu = Button((WINDOW_WIDTH - 130, 16, 110, 32), "Menu (ESC)",
                                   callback=lambda: self.switch_mode(MODE_MENU),
                                   color=(38, 46, 62), hover_color=(56, 70, 96), font_size=12)

        # Condition banner notification ("Conditions changing...")
        self.banner_text = ""
        self.banner_timer = 0.0

        # Global drone rotor rotation angle
        self.rotor_angle = 0.0

        # Setup all 6 sub-modes
        self.init_menu_mode()
        self.init_train_mode()
        self.init_watch_mode()
        self.init_compare_mode()
        self.init_play_mode()
        self.init_analysis_mode()
        self.init_results_mode()

    def show_banner(self, text, duration=1.8):
        self.banner_text = text
        self.banner_timer = duration

    # =========================================================================
    # 1. MENU MODE
    # =========================================================================
    def init_menu_mode(self):
        card_w, card_h = 390, 120
        start_x, start_y = 215, 210
        gap_x, gap_y = 70, 36

        self.menu_cards_meta = [
            ("TRAIN AGENT", "Live Q-Learning, SARSA, MC, Linear FA & DP training", (46, 204, 113), "train"),
            ("WATCH REPLAY", "Step-by-step replay with Q-value bars & GIF export", (52, 152, 219), "watch"),
            ("COMPARE RACE", "Split-screen dual-agent race on synchronized seed", (230, 126, 34), "compare"),
            ("PLAY AS AGENT", "Manual WASD / Arrow flight with exact controls", (241, 196, 15), "play"),
            ("ANALYSIS HEATMAP", "Policy arrows, V(s) heatmap & cell Q-inspector", (155, 89, 182), "analysis"),
            ("EXPERIMENT RESULTS", "500-episode benchmark table & zoomable PNG plots", (26, 188, 156), "results"),
        ]

        callbacks = [
            lambda: self.switch_mode(MODE_TRAIN),
            lambda: self.switch_mode(MODE_WATCH),
            lambda: self.switch_mode(MODE_COMPARE),
            lambda: self.switch_mode(MODE_PLAY),
            lambda: self.switch_mode(MODE_ANALYSIS),
            lambda: self.switch_mode(MODE_RESULTS),
        ]

        self.menu_buttons = []
        for idx, (title, desc, accent, icon_kind) in enumerate(self.menu_cards_meta):
            row = idx // 2
            col = idx % 2
            rect = (start_x + col * (card_w + gap_x), start_y + row * (card_h + gap_y), card_w, card_h)
            btn = Button(rect, title, callback=callbacks[idx],
                         color=(28, 35, 48), hover_color=(38, 48, 66), font_size=16)
            btn.card_desc = desc
            btn.card_accent = accent
            btn.card_icon = icon_kind
            self.menu_buttons.append(btn)

    def _draw_menu_icon(self, surface, cx, cy, kind, color):
        """Draws a crisp procedural vector icon inside a circular badge."""
        pygame.draw.circle(surface, (color[0], color[1], color[2], 35) if surface.get_flags() & pygame.SRCALPHA else (34, 44, 60), (cx, cy), 22)
        pygame.draw.circle(surface, color, (cx, cy), 22, width=2)
        if kind == "train":
            # Upward trend arrow
            pts = [(cx - 10, cy + 7), (cx - 2, cy - 1), (cx + 3, cy + 3), (cx + 10, cy - 7)]
            pygame.draw.lines(surface, color, False, pts, 3)
            pygame.draw.polygon(surface, color, [(cx + 11, cy - 9), (cx + 4, cy - 8), (cx + 10, cy - 2)])
        elif kind == "watch":
            # Play triangle
            pygame.draw.polygon(surface, color, [(cx - 6, cy - 9), (cx - 6, cy + 9), (cx + 10, cy)])
        elif kind == "compare":
            # Dual split bars
            pygame.draw.rect(surface, color, (cx - 10, cy - 8, 7, 16), border_radius=2)
            pygame.draw.rect(surface, (231, 76, 60), (cx + 3, cy - 4, 7, 12), border_radius=2)
        elif kind == "play":
            # Crosshair / D-pad
            pygame.draw.rect(surface, color, (cx - 3, cy - 10, 6, 20), border_radius=2)
            pygame.draw.rect(surface, color, (cx - 10, cy - 3, 20, 6), border_radius=2)
        elif kind == "analysis":
            # 2x2 grid heatmap
            pygame.draw.rect(surface, color, (cx - 9, cy - 9, 8, 8), border_radius=2)
            pygame.draw.rect(surface, (52, 152, 219), (cx + 1, cy - 9, 8, 8), border_radius=2)
            pygame.draw.rect(surface, (52, 152, 219), (cx - 9, cy + 1, 8, 8), border_radius=2)
            pygame.draw.rect(surface, color, (cx + 1, cy + 1, 8, 8), border_radius=2)
        elif kind == "results":
            # Bar chart
            pygame.draw.rect(surface, color, (cx - 10, cy + 1, 5, 8), border_radius=1)
            pygame.draw.rect(surface, color, (cx - 2, cy - 5, 5, 14), border_radius=1)
            pygame.draw.rect(surface, color, (cx + 6, cy - 9, 5, 18), border_radius=1)

    def draw_menu(self):
        self.screen.fill(COLOR_BG_DARK)

        # Subtle command-center background grid
        for gx in range(0, WINDOW_WIDTH, 64):
            pygame.draw.line(self.screen, (20, 24, 34), (gx, 0), (gx, WINDOW_HEIGHT), 1)
        for gy in range(0, WINDOW_HEIGHT, 64):
            pygame.draw.line(self.screen, (20, 24, 34), (0, gy), (WINDOW_WIDTH, gy), 1)

        # Header Banner
        title_surf = pygame.font.SysFont("segoeui,arial", 34, bold=True).render(
            "WILDFIRE RESCUE GRID WORLD", True, (255, 255, 255)
        )
        self.screen.blit(title_surf, title_surf.get_rect(center=(WINDOW_WIDTH // 2, 68)))

        sub_surf = pygame.font.SysFont("segoeui,arial", 15).render(
            "Reinforcement Learning Search-and-Rescue Simulation & Diagnostic Operations Center", True, COLOR_TEXT_SECONDARY
        )
        self.screen.blit(sub_surf, sub_surf.get_rect(center=(WINDOW_WIDTH // 2, 108)))

        # Status Pill
        pill_rect = pygame.Rect(WINDOW_WIDTH // 2 - 260, 134, 520, 30)
        pygame.draw.rect(self.screen, (24, 30, 44), pill_rect, border_radius=15)
        pygame.draw.rect(self.screen, (52, 73, 94), pill_rect, width=1, border_radius=15)
        hint_surf = pygame.font.SysFont("segoeui,arial", 12, bold=True).render(
            "Select a mode below  |  ESC: Main Menu  |  F11: Fullscreen", True, COLOR_ACCENT_YELLOW
        )
        self.screen.blit(hint_surf, hint_surf.get_rect(center=pill_rect.center))

        # Draw rich Menu Cards
        font_card_title = pygame.font.SysFont("segoeui,arial", 17, bold=True)
        font_card_desc = pygame.font.SysFont("segoeui,arial", 12)

        for idx, btn in enumerate(self.menu_buttons):
            accent = btn.card_accent
            bg_col = (38, 48, 68) if btn.is_hovered else (26, 32, 46)
            border_col = accent if btn.is_hovered else COLOR_PANEL_BORDER
            pygame.draw.rect(self.screen, bg_col, btn.rect, border_radius=10)
            pygame.draw.rect(self.screen, border_col, btn.rect, width=2 if btn.is_hovered else 1, border_radius=10)

            # Left accent stripe
            stripe = pygame.Rect(btn.rect.left, btn.rect.top + 10, 5, btn.rect.height - 20)
            pygame.draw.rect(self.screen, accent, stripe, border_radius=3)

            # Vector icon
            self._draw_menu_icon(self.screen, btn.rect.left + 44, btn.rect.centery, btn.card_icon, accent)

            # Title & Description
            num_lbl = f"0{idx + 1}"
            t_surf = font_card_title.render(f"{num_lbl}.  {btn.text}", True, (255, 255, 255))
            d_surf = font_card_desc.render(btn.card_desc, True, COLOR_TEXT_SECONDARY)
            self.screen.blit(t_surf, (btn.rect.left + 84, btn.rect.top + 30))
            self.screen.blit(d_surf, (btn.rect.left + 84, btn.rect.top + 62))

    # =========================================================================
    # 2. MODE 1: TRAIN
    # =========================================================================
    def init_train_mode(self):
        self.train_algorithms = [
            "Q-Learning",
            "SARSA",
            "Linear FA Q-Learning",
            "Monte Carlo Control",
            "Value Iteration",
            "Policy Iteration"
        ]
        self.train_algo_idx = 0
        self.train_target_episodes = 2000
        self.train_cur_episode = 0
        self.train_speed = 5
        self.train_show_agent = False
        self.train_is_running = False
        self.train_is_paused = False

        # Live chart & Progress bar for 1280x768
        px = 675
        self.train_chart = LiveChart((px, 232, 570, 282), title="Real-Time Moving Average Reward (100-MA)")
        self.train_prog_bar = ProgressBar((px, 526, 570, 28), max_val=self.train_target_episodes, label="Training Progress")

        self.train_Q = None
        self.train_weights = None
        self.train_policy = None

        # Live visual agent position in train mode
        self.train_tile_from = (0, 0)
        self.train_tile_to = (0, 0)
        self.train_interp_t = 1.0
        self.train_action = 0
        self.train_trail = []

        # Action Buttons
        self.btn_train_start = Button((px, 575, 175, 40), "Start Training", callback=self.toggle_training, color=COLOR_ACCENT_GREEN, font_size=14)
        self.btn_train_pause = Button((px + 195, 575, 175, 40), "Pause", callback=self.pause_training, color=COLOR_ACCENT_ORANGE, font_size=14)
        self.btn_train_stop = Button((px + 390, 575, 180, 40), "Reset", callback=self.reset_training, color=COLOR_ACCENT_RED, font_size=14)

        # Speed buttons
        self.btn_speed_1 = Button((px + 150, 185, 52, 30), "1x", callback=lambda: self.set_train_speed(1))
        self.btn_speed_5 = Button((px + 210, 185, 52, 30), "5x", callback=lambda: self.set_train_speed(5))
        self.btn_speed_20 = Button((px + 270, 185, 52, 30), "20x", callback=lambda: self.set_train_speed(20))
        self.btn_speed_max = Button((px + 330, 185, 58, 30), "MAX", callback=lambda: self.set_train_speed(100))

        # Show agent live toggle
        self.btn_toggle_agent = Button((px + 410, 185, 150, 30), "Live View: OFF", callback=self.toggle_live_agent)

        # Algorithm cycling buttons
        self.btn_algo_prev = Button((px + 150, 98, 35, 30), "<", callback=self.prev_train_algo)
        self.btn_algo_next = Button((px + 525, 98, 35, 30), ">", callback=self.next_train_algo)

        # Episode +/-
        self.btn_ep_minus = Button((px + 150, 142, 35, 30), "-", callback=lambda: self.adjust_episodes(-500))
        self.btn_ep_plus = Button((px + 325, 142, 35, 30), "+", callback=lambda: self.adjust_episodes(+500))

    def set_train_speed(self, spd):
        self.train_speed = spd

    def toggle_live_agent(self):
        self.train_show_agent = not self.train_show_agent
        self.btn_toggle_agent.text = "Live View: ON" if self.train_show_agent else "Live View: OFF"
        self.btn_toggle_agent.color = COLOR_ACCENT_BLUE if self.train_show_agent else COLOR_BTN_DEFAULT

    def prev_train_algo(self):
        if not self.train_is_running:
            self.train_algo_idx = (self.train_algo_idx - 1) % len(self.train_algorithms)

    def next_train_algo(self):
        if not self.train_is_running:
            self.train_algo_idx = (self.train_algo_idx + 1) % len(self.train_algorithms)

    def adjust_episodes(self, delta):
        if not self.train_is_running:
            self.train_target_episodes = max(100, min(10000, self.train_target_episodes + delta))
            self.train_prog_bar.max_val = self.train_target_episodes

    def toggle_training(self):
        if not self.train_is_running:
            self.train_is_running = True
            self.train_is_paused = False
            self.train_cur_episode = 0
            self.train_chart.clear()
            self.btn_train_start.text = "Training..."
            self.btn_train_start.color = COLOR_ACCENT_BLUE

            algo = self.train_algorithms[self.train_algo_idx]
            if algo == "Linear FA Q-Learning":
                self.train_weights = np.zeros(32, dtype=np.float64)
            else:
                self.train_Q = algorithms.defaultdict(lambda: np.zeros(4, dtype=np.float64))
        else:
            self.train_is_paused = False

    def pause_training(self):
        if self.train_is_running:
            self.train_is_paused = not self.train_is_paused
            self.btn_train_pause.text = "Resume" if self.train_is_paused else "Pause"

    def reset_training(self):
        self.train_is_running = False
        self.train_is_paused = False
        self.train_cur_episode = 0
        self.btn_train_start.text = "Start Training"
        self.btn_train_start.color = COLOR_ACCENT_GREEN
        self.train_chart.clear()
        self.train_prog_bar.set_progress(0)

    def step_training(self):
        if not self.train_is_running or self.train_is_paused:
            return

        algo = self.train_algorithms[self.train_algo_idx]
        episodes_to_run = 1 if self.train_show_agent else self.train_speed

        for _ in range(episodes_to_run):
            if self.train_cur_episode >= self.train_target_episodes:
                self.train_is_running = False
                self.btn_train_start.text = "Completed"
                self.btn_train_start.color = COLOR_ACCENT_GREEN
                self.save_trained_model(algo)
                break

            s = self.env.reset()
            done = False
            ep_r = 0.0

            if self.train_show_agent:
                self.train_tile_from = (s[0], s[1])
                self.train_tile_to = (s[0], s[1])
                self.train_trail = []

            if algo == "Q-Learning":
                while not done:
                    a = random.choice(ACTIONS) if random.random() < 0.1 else int(np.argmax(self.train_Q[s]))
                    self.train_action = a
                    s_next, r, done, _ = self.env.step(a)
                    ep_r += r
                    target = r if done else r + 0.95 * float(np.max(self.train_Q[s_next]))
                    self.train_Q[s][a] += 0.1 * (target - self.train_Q[s][a])
                    if self.train_show_agent:
                        self.train_tile_from = (s[0], s[1])
                        self.train_tile_to = (s_next[0], s_next[1])
                    s = s_next
                self.train_chart.add_point(ep_r)

            elif algo == "SARSA":
                a = random.choice(ACTIONS) if random.random() < 0.1 else int(np.argmax(self.train_Q[s]))
                while not done:
                    self.train_action = a
                    s_next, r, done, _ = self.env.step(a)
                    ep_r += r
                    if done:
                        self.train_Q[s][a] += 0.1 * (r - self.train_Q[s][a])
                        break
                    a_next = random.choice(ACTIONS) if random.random() < 0.1 else int(np.argmax(self.train_Q[s_next]))
                    self.train_Q[s][a] += 0.1 * (r + 0.95 * self.train_Q[s_next][a_next] - self.train_Q[s][a])
                    if self.train_show_agent:
                        self.train_tile_from = (s[0], s[1])
                        self.train_tile_to = (s_next[0], s_next[1])
                    s, a = s_next, a_next
                self.train_chart.add_point(ep_r)

            elif algo == "Linear FA Q-Learning":
                w = self.train_weights
                while not done:
                    q_vals = [float(np.dot(w, self.env.features(s, act))) for act in ACTIONS]
                    a = random.choice(ACTIONS) if random.random() < 0.1 else int(np.argmax(q_vals))
                    self.train_action = a
                    s_next, r, done, _ = self.env.step(a)
                    ep_r += r
                    x = self.env.features(s, a)
                    q_sa = float(np.dot(w, x))
                    if done:
                        target = r
                    else:
                        q_next = max(float(np.dot(w, self.env.features(s_next, act))) for act in ACTIONS)
                        target = r + 0.95 * q_next
                    w += 0.01 * (target - q_sa) * x
                    if self.train_show_agent:
                        self.train_tile_from = (s[0], s[1])
                        self.train_tile_to = (s_next[0], s_next[1])
                    s = s_next
                self.train_chart.add_point(ep_r)

            elif algo == "Monte Carlo Control":
                traj = []
                while not done:
                    a = random.choice(ACTIONS) if random.random() < 0.1 else int(np.argmax(self.train_Q[s]))
                    self.train_action = a
                    s_next, r, done, _ = self.env.step(a)
                    ep_r += r
                    traj.append((s, a, r))
                    if self.train_show_agent:
                        self.train_tile_from = (s[0], s[1])
                        self.train_tile_to = (s_next[0], s_next[1])
                    s = s_next
                G = 0.0
                first_visits = { (s_t, a_t): t for t, (s_t, a_t, _) in enumerate(traj) }
                for t in reversed(range(len(traj))):
                    s_t, a_t, r_t = traj[t]
                    G = 0.95 * G + r_t
                    if first_visits[(s_t, a_t)] == t:
                        self.train_Q[s_t][a_t] += 0.05 * (G - self.train_Q[s_t][a_t])
                self.train_chart.add_point(ep_r)

            elif algo in ["Value Iteration", "Policy Iteration"]:
                if self.train_cur_episode == 0:
                    fn = algorithms.value_iteration if algo == "Value Iteration" else algorithms.policy_iteration
                    self.train_Q, self.train_policy, hist = fn(self.env, fixed_layout=0)
                    self.train_chart.set_data(hist)
                self.train_cur_episode = self.train_target_episodes
                self.train_prog_bar.set_progress(self.train_cur_episode)
                self.train_is_running = False
                self.btn_train_start.text = "Completed"
                self.btn_train_start.color = COLOR_ACCENT_GREEN
                self.save_trained_model(algo)
                break

            self.train_cur_episode += 1
            self.train_prog_bar.set_progress(self.train_cur_episode)

    def save_trained_model(self, algo_name):
        slug_map = {
            "Q-Learning": "q_learning.pkl",
            "SARSA": "sarsa.pkl",
            "Linear FA Q-Learning": "linear_fa.pkl",
            "Monte Carlo Control": "monte_carlo.pkl",
            "Value Iteration": "value_iteration.pkl",
            "Policy Iteration": "policy_iteration.pkl"
        }
        filename = slug_map.get(algo_name, "model.pkl")
        path = os.path.join(MODELS_DIR, filename)

        if algo_name == "Linear FA Q-Learning":
            model_data = {
                "algorithm": algo_name,
                "type": "linear_fa",
                "weights": self.train_weights,
                "reward_history": self.train_chart.rewards
            }
        else:
            pol = {s: int(np.argmax(q)) for s, q in self.train_Q.items()}
            model_data = {
                "algorithm": algo_name,
                "type": "tabular",
                "Q": dict(self.train_Q),
                "policy": pol,
                "reward_history": self.train_chart.rewards
            }

        with open(path, "wb") as f:
            pickle.dump(model_data, f)
        self.show_banner(f"Saved model to models/{filename}")

    def draw_train_mode(self):
        self.draw_top_hud("TRAINING OPERATIONS", f"Ep: {self.train_cur_episode}/{self.train_target_episodes}")

        # Draw Grid (shows live agent if enabled)
        self.draw_grid_view(GRID_ORIGIN_X, GRID_ORIGIN_Y, GRID_TILE_SIZE, self.env,
                            tile_from=self.train_tile_from,
                            tile_to=self.train_tile_to,
                            interp_t=self.train_interp_t,
                            action=self.train_action,
                            trail=self.train_trail,
                            show_agent=self.train_show_agent)

        px = 675
        pygame.draw.rect(self.screen, COLOR_PANEL_BG, (px - 10, GRID_ORIGIN_Y, 590, 655), border_radius=8)
        pygame.draw.rect(self.screen, COLOR_PANEL_BORDER, (px - 10, GRID_ORIGIN_Y, 590, 655), width=1, border_radius=8)

        t_surf = self.font_title.render("Training Configuration & Telemetry", True, COLOR_TEXT_PRIMARY)
        self.screen.blit(t_surf, (px, GRID_ORIGIN_Y + 12))

        # Algorithm Selection Row
        lbl1 = self.font_hud.render("Algorithm:", True, COLOR_TEXT_SECONDARY)
        self.screen.blit(lbl1, (px, 104))
        algo_pill = pygame.Rect(px + 190, 98, 330, 30)
        pygame.draw.rect(self.screen, (18, 22, 32), algo_pill, border_radius=5)
        pygame.draw.rect(self.screen, COLOR_PANEL_BORDER, algo_pill, width=1, border_radius=5)
        algo_name = self.train_algorithms[self.train_algo_idx]
        algo_txt = self.font_hud.render(algo_name, True, (241, 196, 15))
        self.screen.blit(algo_txt, algo_txt.get_rect(center=algo_pill.center))
        self.btn_algo_prev.draw(self.screen)
        self.btn_algo_next.draw(self.screen)

        # Episodes Row
        lbl2 = self.font_hud.render("Target Episodes:", True, COLOR_TEXT_SECONDARY)
        self.screen.blit(lbl2, (px, 148))
        ep_pill = pygame.Rect(px + 190, 142, 130, 30)
        pygame.draw.rect(self.screen, (18, 22, 32), ep_pill, border_radius=5)
        pygame.draw.rect(self.screen, COLOR_PANEL_BORDER, ep_pill, width=1, border_radius=5)
        ep_txt = self.font_hud.render(f"{self.train_target_episodes}", True, (255, 255, 255))
        self.screen.blit(ep_txt, ep_txt.get_rect(center=ep_pill.center))
        self.btn_ep_minus.draw(self.screen)
        self.btn_ep_plus.draw(self.screen)

        # Speed Controls Row
        lbl3 = self.font_hud.render("Execution Speed:", True, COLOR_TEXT_SECONDARY)
        self.screen.blit(lbl3, (px, 190))
        for btn in [self.btn_speed_1, self.btn_speed_5, self.btn_speed_20, self.btn_speed_max]:
            btn.active = (btn.text == f"{self.train_speed}x" or (self.train_speed == 100 and btn.text == "MAX"))
            btn.draw(self.screen)
        self.btn_toggle_agent.draw(self.screen)

        # Chart & Progress bar
        self.train_chart.draw(self.screen)
        self.train_prog_bar.draw(self.screen)

        # Bottom Buttons
        self.btn_train_start.draw(self.screen)
        self.btn_train_pause.draw(self.screen)
        self.btn_train_stop.draw(self.screen)

    # =========================================================================
    # 3. MODE 2: WATCH
    # =========================================================================
    def init_watch_mode(self):
        self.watch_models = [
            ("Value Iteration", "value_iteration.pkl"),
            ("Policy Iteration", "policy_iteration.pkl"),
            ("Q-Learning", "q_learning.pkl"),
            ("SARSA", "sarsa.pkl"),
            ("Linear FA Q-Learning", "linear_fa.pkl"),
            ("Monte Carlo Control", "monte_carlo.pkl")
        ]
        self.watch_model_idx = 0
        self.current_loaded_model = None

        self.watch_is_playing = False
        self.watch_speed_mult = 2
        self.watch_step_timer = 0.0
        self.watch_is_recording = False
        self.recorded_frames = []

        # Smooth Interpolation Animation State
        self.watch_tile_from = (0, 0)
        self.watch_tile_to = (0, 0)
        self.watch_interp_t = 1.0
        self.watch_trail = []
        self.watch_action = 0
        self.show_slip_badge = False
        self.slip_badge_timer = 0.0

        # Current Q-values
        self.current_q_values = [0.0, 0.0, 0.0, 0.0]

        # Modal dialog when episode ends
        self.modal_dialog = None

        px = 675
        self.btn_watch_play = Button((px, 575, 100, 40), "Play", callback=self.toggle_watch_play, color=COLOR_ACCENT_GREEN, font_size=14)
        self.btn_watch_step = Button((px + 110, 575, 100, 40), "Step", callback=self.step_watch_agent, font_size=14)
        self.btn_watch_restart = Button((px + 220, 575, 105, 40), "Restart", callback=self.restart_watch_episode, font_size=14)
        self.btn_watch_speed = Button((px + 335, 575, 105, 40), "Speed: 2x", callback=self.cycle_watch_speed, font_size=14)
        self.btn_watch_gif = Button((px + 450, 575, 120, 40), "Record GIF", callback=self.toggle_gif_recording, color=(142, 68, 173), font_size=14)

        # Model selector
        self.btn_model_prev = Button((px + 150, 98, 35, 30), "<", callback=self.prev_watch_model)
        self.btn_model_next = Button((px + 525, 98, 35, 30), ">", callback=self.next_watch_model)

        # Layout selector
        self.watch_layout_mode = 0  # 0: Layout 1, 1: Layout 2, 2: Layout 3, 3: Random
        self.btn_layout_prev = Button((px + 150, 142, 35, 30), "<", callback=self.prev_watch_layout)
        self.btn_layout_next = Button((px + 525, 142, 35, 30), ">", callback=self.next_watch_layout)

        self.load_watch_model()
        self.restart_watch_episode()

    def load_watch_model(self):
        name, filename = self.watch_models[self.watch_model_idx]
        path = os.path.join(MODELS_DIR, filename)
        if os.path.exists(path):
            with open(path, "rb") as f:
                self.current_loaded_model = pickle.load(f)
            self.show_banner(f"Loaded: {name}")
        else:
            self.current_loaded_model = None

    def prev_watch_model(self):
        self.watch_model_idx = (self.watch_model_idx - 1) % len(self.watch_models)
        self.load_watch_model()
        self.restart_watch_episode()

    def next_watch_model(self):
        self.watch_model_idx = (self.watch_model_idx + 1) % len(self.watch_models)
        self.load_watch_model()
        self.restart_watch_episode()

    def prev_watch_layout(self):
        self.watch_layout_mode = (self.watch_layout_mode - 1) % 4
        self.restart_watch_episode()

    def next_watch_layout(self):
        self.watch_layout_mode = (self.watch_layout_mode + 1) % 4
        self.restart_watch_episode()

    def cycle_watch_speed(self):
        speeds = [1, 2, 5, 10]
        cur = speeds.index(self.watch_speed_mult) if self.watch_speed_mult in speeds else 0
        self.watch_speed_mult = speeds[(cur + 1) % len(speeds)]
        self.btn_watch_speed.text = f"Speed: {self.watch_speed_mult}x"

    def toggle_watch_play(self):
        self.watch_is_playing = not self.watch_is_playing
        self.btn_watch_play.text = "Pause" if self.watch_is_playing else "Play"
        self.btn_watch_play.color = COLOR_ACCENT_ORANGE if self.watch_is_playing else COLOR_ACCENT_GREEN

    def restart_watch_episode(self):
        self.modal_dialog = None
        layout_arg = None if self.watch_layout_mode == 3 else self.watch_layout_mode
        s = self.env.reset(layout_idx=layout_arg)
        self.watch_tile_from = (s[0], s[1])
        self.watch_tile_to = (s[0], s[1])
        self.watch_interp_t = 1.0
        self.watch_trail.clear()
        self.watch_step_timer = 0.0
        self.update_watch_q_values()
        self.show_banner(f"Active Fire Layout: {self.env.layout_idx + 1}")

    def update_watch_q_values(self):
        s = self.env.current_state
        if self.current_loaded_model is None:
            self.current_q_values = [0.0, 0.0, 0.0, 0.0]
            self.watch_action = 0
            return

        m_type = self.current_loaded_model.get("type", "tabular")
        if m_type == "linear_fa":
            w = self.current_loaded_model.get("weights", np.zeros(32))
            self.current_q_values = [float(np.dot(w, self.env.features(s, a))) for a in ACTIONS]
        else:
            Q = self.current_loaded_model.get("Q", {})
            val = Q.get(s, [0.0, 0.0, 0.0, 0.0])
            self.current_q_values = [float(x) for x in val]

        self.watch_action = int(np.argmax(self.current_q_values))

    def step_watch_agent(self):
        if self.modal_dialog is not None:
            return

        s = self.env.current_state
        r_old, c_old, mask_old, energy_old = s
        a = self.watch_action

        next_s, reward, done, info = self.env.step(a)
        r_new, c_new, mask_new, energy_new = next_s

        if info.get("actual_action") != a:
            self.show_slip_badge = True
            self.slip_badge_timer = 1.0

        if mask_new > mask_old:
            for v_idx, v_pos in enumerate(self.env.victims):
                if (1 << v_idx) & mask_new and not ((1 << v_idx) & mask_old):
                    cx = GRID_ORIGIN_X + v_pos[1] * GRID_TILE_SIZE + GRID_TILE_SIZE // 2
                    cy = GRID_ORIGIN_Y + v_pos[0] * GRID_TILE_SIZE + GRID_TILE_SIZE // 2
                    particle_system.add_floating_text("+30 RESCUE!", cx - 35, cy - 25, color=COLOR_ACCENT_YELLOW, font_size=20)
                    particle_system.add_sparkle_burst(cx, cy, count=30)

        self.watch_tile_from = (r_old, c_old)
        self.watch_tile_to = (r_new, c_new)
        self.watch_interp_t = 0.0

        p_x = GRID_ORIGIN_X + c_new * GRID_TILE_SIZE + GRID_TILE_SIZE // 2
        p_y = GRID_ORIGIN_Y + r_new * GRID_TILE_SIZE + GRID_TILE_SIZE // 2
        self.watch_trail.append((p_x, p_y))
        if len(self.watch_trail) > 15:
            self.watch_trail.pop(0)

        if self.watch_is_recording:
            sub = self.screen.subsurface((GRID_ORIGIN_X, GRID_ORIGIN_Y, 6 * GRID_TILE_SIZE, 6 * GRID_TILE_SIZE))
            raw = pygame.surfarray.array3d(sub)
            frame = np.transpose(raw, (1, 0, 2))
            self.recorded_frames.append(frame)

        self.update_watch_q_values()

        if done:
            self.watch_is_playing = False
            self.btn_watch_play.text = "Play"
            self.btn_watch_play.color = COLOR_ACCENT_GREEN

            if self.watch_is_recording:
                self.save_recorded_gif()

            is_win = (r_new == self.env.exit_cell[0] and c_new == self.env.exit_cell[1])
            rescued_cnt = bin(mask_new).count('1')
            fail_reason = ""
            if (r_new, c_new) in self.env.current_fire_layout:
                fail_reason = "Burned in Fire (-50)"
            elif energy_new <= 0:
                fail_reason = "Energy Depleted (-20)"

            self.modal_dialog = ModalDialog(
                (WINDOW_WIDTH // 2 - 210, WINDOW_HEIGHT // 2 - 150, 420, 300),
                is_win=is_win,
                score=reward,
                victims_rescued=rescued_cnt,
                steps=40 - energy_new,
                reason=fail_reason,
                on_restart=self.restart_watch_episode,
                on_menu=lambda: self.switch_mode(MODE_MENU)
            )

    def toggle_gif_recording(self):
        if not IMAGEIO_AVAILABLE:
            self.show_banner("imageio not installed!")
            return

        if not self.watch_is_recording:
            self.watch_is_recording = True
            self.recorded_frames.clear()
            self.btn_watch_gif.text = "Recording..."
            self.btn_watch_gif.color = COLOR_ACCENT_RED
            self.show_banner("Recording episode frames...")
        else:
            self.save_recorded_gif()

    def save_recorded_gif(self):
        self.watch_is_recording = False
        self.btn_watch_gif.text = "Record GIF"
        self.btn_watch_gif.color = (142, 68, 173)

        if len(self.recorded_frames) > 2 and IMAGEIO_AVAILABLE:
            gif_path = os.path.join(RESULTS_DIR, "rescue.gif")
            try:
                imageio.mimsave(gif_path, self.recorded_frames, fps=max(2, self.watch_speed_mult * 2), loop=0)
                self.show_banner("Saved GIF to results/rescue.gif")
            except Exception as e:
                self.show_banner(f"GIF save error: {e}")
        self.recorded_frames.clear()

    def update_watch_mode(self, dt):
        if self.watch_interp_t < 1.0:
            self.watch_interp_t = min(1.0, self.watch_interp_t + dt * 4.5 * self.watch_speed_mult)

        if self.show_slip_badge:
            self.slip_badge_timer -= dt
            if self.slip_badge_timer <= 0:
                self.show_slip_badge = False

        if self.watch_is_playing and self.modal_dialog is None:
            self.watch_step_timer += dt * self.watch_speed_mult
            if self.watch_step_timer >= 0.5:
                self.watch_step_timer = 0.0
                self.step_watch_agent()

    def draw_watch_mode(self):
        r, c, mask, energy = self.env.current_state
        name, _ = self.watch_models[self.watch_model_idx]
        self.draw_top_hud(f"REPLAY INSPECTOR: {name}", f"Layout {self.env.layout_idx + 1}")

        self.draw_grid_view(GRID_ORIGIN_X, GRID_ORIGIN_Y, GRID_TILE_SIZE, self.env,
                            tile_from=self.watch_tile_from,
                            tile_to=self.watch_tile_to,
                            interp_t=self.watch_interp_t,
                            action=self.watch_action,
                            trail=self.watch_trail)

        px = 675
        pygame.draw.rect(self.screen, COLOR_PANEL_BG, (px - 10, GRID_ORIGIN_Y, 590, 655), border_radius=8)
        pygame.draw.rect(self.screen, COLOR_PANEL_BORDER, (px - 10, GRID_ORIGIN_Y, 590, 655), width=1, border_radius=8)

        t_surf = self.font_title.render("Replay Telemetry & Q-Value Diagnostics", True, COLOR_TEXT_PRIMARY)
        self.screen.blit(t_surf, (px, GRID_ORIGIN_Y + 12))

        # Model row
        lbl1 = self.font_hud.render("Active Model:", True, COLOR_TEXT_SECONDARY)
        self.screen.blit(lbl1, (px, 104))
        m_pill = pygame.Rect(px + 190, 98, 330, 30)
        pygame.draw.rect(self.screen, (18, 22, 32), m_pill, border_radius=5)
        pygame.draw.rect(self.screen, COLOR_PANEL_BORDER, m_pill, width=1, border_radius=5)
        m_txt = self.font_hud.render(name, True, (241, 196, 15))
        self.screen.blit(m_txt, m_txt.get_rect(center=m_pill.center))
        self.btn_model_prev.draw(self.screen)
        self.btn_model_next.draw(self.screen)

        # Layout row
        layout_names = ["Fixed Layout 1", "Fixed Layout 2", "Fixed Layout 3", "Random Layout per Ep"]
        lbl2 = self.font_hud.render("Fire Layout:", True, COLOR_TEXT_SECONDARY)
        self.screen.blit(lbl2, (px, 148))
        l_pill = pygame.Rect(px + 190, 142, 330, 30)
        pygame.draw.rect(self.screen, (18, 22, 32), l_pill, border_radius=5)
        pygame.draw.rect(self.screen, COLOR_PANEL_BORDER, l_pill, width=1, border_radius=5)
        l_txt = self.font_hud.render(layout_names[self.watch_layout_mode], True, (255, 255, 255))
        self.screen.blit(l_txt, l_txt.get_rect(center=l_pill.center))
        self.btn_layout_prev.draw(self.screen)
        self.btn_layout_next.draw(self.screen)

        # State Telemetry Card
        card_r = pygame.Rect(px, 185, 570, 95)
        pygame.draw.rect(self.screen, COLOR_CARD_BG, card_r, border_radius=6)
        pygame.draw.rect(self.screen, COLOR_PANEL_BORDER, card_r, width=1, border_radius=6)

        s_txt = self.font_hud.render(f"Coordinates: Row {r}, Col {c}  |  Energy Remaining: {energy}/40 steps", True, (255, 255, 255))
        v_cnt = bin(mask).count('1')
        v_txt = self.font_hud.render(f"Victims Secured: {v_cnt}/3 (Bitmask: {bin(mask)})", True, (241, 196, 15))
        a_txt = self.font_hud.render(f"Greedy Policy Selected Action: {ACTION_NAMES.get(self.watch_action)} ({self.watch_action})", True, (46, 204, 113))

        self.screen.blit(s_txt, (px + 12, 197))
        self.screen.blit(v_txt, (px + 12, 222))
        self.screen.blit(a_txt, (px + 12, 247))

        # Horizontal Q-Values Bar Breakdown
        q_rect = pygame.Rect(px, 295, 570, 145)
        draw_q_values(self.screen, q_rect, self.current_q_values, selected_action=self.watch_action)

        # Theoretical Info Card
        tips_r = pygame.Rect(px, 455, 570, 105)
        pygame.draw.rect(self.screen, COLOR_CARD_BG, tips_r, border_radius=6)
        pygame.draw.rect(self.screen, COLOR_PANEL_BORDER, tips_r, width=1, border_radius=6)

        font_tip = pygame.font.SysFont("segoeui,arial", 11)
        t1 = font_tip.render("• Green bars indicate positive expected discounted returns Q(s, a).", True, COLOR_TEXT_SECONDARY)
        t2 = font_tip.render("• Stochastic lateral slips occur with 10% left / 10% right probability.", True, COLOR_TEXT_SECONDARY)
        t3 = font_tip.render("• Press SPACE to pause/resume. Click Record GIF to export animated replay.", True, (241, 196, 15))
        self.screen.blit(t1, (px + 12, 467))
        self.screen.blit(t2, (px + 12, 492))
        self.screen.blit(t3, (px + 12, 517))

        # Action Buttons
        self.btn_watch_play.draw(self.screen)
        self.btn_watch_step.draw(self.screen)
        self.btn_watch_restart.draw(self.screen)
        self.btn_watch_speed.draw(self.screen)
        self.btn_watch_gif.draw(self.screen)

        if self.modal_dialog:
            self.modal_dialog.draw(self.screen)

    # =========================================================================
    # 4. MODE 3: COMPARE (Split-Screen Dual Agent Race)
    # =========================================================================
    def init_compare_mode(self):
        self.env_a = WildfireRescueEnv(slip_prob=0.2)
        self.env_b = WildfireRescueEnv(slip_prob=0.2)

        self.compare_algos = [
            ("SARSA", "sarsa.pkl"),
            ("Q-Learning", "q_learning.pkl"),
            ("Linear FA Q-Learning", "linear_fa.pkl"),
            ("Value Iteration", "value_iteration.pkl")
        ]
        self.comp_idx_a = 0
        self.comp_idx_b = 1

        self.model_a = None
        self.model_b = None
        self.load_compare_models()

        self.comp_is_running = False
        self.comp_step_timer = 0.0

        # Dedicated animation positions for agent A and B
        self.comp_tile_a = (0, 0)
        self.comp_tile_b = (0, 0)
        self.comp_act_a = 0
        self.comp_act_b = 0

        # Buttons
        self.btn_comp_run = Button((WINDOW_WIDTH // 2 - 130, 680, 120, 38), "Run Race", callback=self.toggle_compare, color=COLOR_ACCENT_GREEN, font_size=14)
        self.btn_comp_reset = Button((WINDOW_WIDTH // 2 + 10, 680, 120, 38), "Restart", callback=self.reset_compare, color=COLOR_ACCENT_RED, font_size=14)

        self.btn_cycle_a = Button((180, 680, 180, 35), "Agent A: SARSA", callback=self.cycle_agent_a)
        self.btn_cycle_b = Button((WINDOW_WIDTH - 360, 680, 180, 35), "Agent B: Q-Learning", callback=self.cycle_agent_b)

        self.reset_compare()

    def load_compare_models(self):
        name_a, f_a = self.compare_algos[self.comp_idx_a]
        name_b, f_b = self.compare_algos[self.comp_idx_b]
        p_a, p_b = os.path.join(MODELS_DIR, f_a), os.path.join(MODELS_DIR, f_b)

        if os.path.exists(p_a):
            with open(p_a, "rb") as f:
                self.model_a = pickle.load(f)
        if os.path.exists(p_b):
            with open(p_b, "rb") as f:
                self.model_b = pickle.load(f)

    def cycle_agent_a(self):
        self.comp_idx_a = (self.comp_idx_a + 1) % len(self.compare_algos)
        self.load_compare_models()
        self.btn_cycle_a.text = f"Agent A: {self.compare_algos[self.comp_idx_a][0]}"
        self.reset_compare()

    def cycle_agent_b(self):
        self.comp_idx_b = (self.comp_idx_b + 1) % len(self.compare_algos)
        self.load_compare_models()
        self.btn_cycle_b.text = f"Agent B: {self.compare_algos[self.comp_idx_b][0]}"
        self.reset_compare()

    def toggle_compare(self):
        self.comp_is_running = not self.comp_is_running
        self.btn_comp_run.text = "Pause" if self.comp_is_running else "Resume"
        self.btn_comp_run.color = COLOR_ACCENT_ORANGE if self.comp_is_running else COLOR_ACCENT_GREEN

    def reset_compare(self):
        seed = random.randint(0, 100000)
        random.seed(seed)
        layout = random.randint(0, 2)

        s_a = self.env_a.reset(layout_idx=layout)
        s_b = self.env_b.reset(layout_idx=layout)

        self.comp_tile_a = (s_a[0], s_a[1])
        self.comp_tile_b = (s_b[0], s_b[1])

        self.comp_done_a = False
        self.comp_done_b = False
        self.comp_score_a = 0.0
        self.comp_score_b = 0.0
        self.comp_status_a = "RUNNING"
        self.comp_status_b = "RUNNING"
        self.comp_is_running = False
        self.btn_comp_run.text = "Run Race"
        self.btn_comp_run.color = COLOR_ACCENT_GREEN

    def get_model_action(self, model, env, state):
        if model is None:
            return random.choice(ACTIONS)
        m_type = model.get("type", "tabular")
        if m_type == "linear_fa":
            w = model.get("weights", np.zeros(32))
            q_vals = [float(np.dot(w, env.features(state, a))) for a in ACTIONS]
            return int(np.argmax(q_vals))
        else:
            Q = model.get("Q", {})
            val = Q.get(state, None)
            if val is not None:
                return int(np.argmax(val))
            return random.choice(ACTIONS)

    def update_compare_mode(self, dt):
        if not self.comp_is_running:
            return

        self.comp_step_timer += dt
        if self.comp_step_timer >= 0.25:
            self.comp_step_timer = 0.0

            if not self.comp_done_a:
                act_a = self.get_model_action(self.model_a, self.env_a, self.env_a.current_state)
                self.comp_act_a = act_a
                next_s, r, done, _ = self.env_a.step(act_a)
                self.comp_tile_a = (next_s[0], next_s[1])
                self.comp_score_a += r
                if done:
                    self.comp_done_a = True
                    if (next_s[0], next_s[1]) in self.env_a.current_fire_layout:
                        self.comp_status_a = "BURNED (-50)"
                    elif next_s[0] == self.env_a.exit_cell[0] and next_s[1] == self.env_a.exit_cell[1]:
                        self.comp_status_a = "SAFE EXIT"
                    else:
                        self.comp_status_a = "DEPLETED"

            if not self.comp_done_b:
                act_b = self.get_model_action(self.model_b, self.env_b, self.env_b.current_state)
                self.comp_act_b = act_b
                next_s, r, done, _ = self.env_b.step(act_b)
                self.comp_tile_b = (next_s[0], next_s[1])
                self.comp_score_b += r
                if done:
                    self.comp_done_b = True
                    if (next_s[0], next_s[1]) in self.env_b.current_fire_layout:
                        self.comp_status_b = "BURNED (-50)"
                    elif next_s[0] == self.env_b.exit_cell[0] and next_s[1] == self.env_b.exit_cell[1]:
                        self.comp_status_b = "SAFE EXIT"
                    else:
                        self.comp_status_b = "DEPLETED"

            if self.comp_done_a and self.comp_done_b:
                self.comp_is_running = False
                self.btn_comp_run.text = "Finished"

    def draw_compare_mode(self):
        name_a = self.compare_algos[self.comp_idx_a][0]
        name_b = self.compare_algos[self.comp_idx_b][0]
        self.draw_top_hud(f"SPLIT-SCREEN BENCHMARK: {name_a} vs {name_b}", f"Synchronized Fire Layout {self.env_a.layout_idx + 1}", env=self.env_a, show_single_stats=False)

        tile_size = 54
        # Left Grid (Agent A)
        gx_a, gy = 70, 110
        self.draw_grid_view(gx_a, gy, tile_size, self.env_a,
                            tile_from=self.comp_tile_a,
                            tile_to=self.comp_tile_a,
                            interp_t=1.0,
                            action=self.comp_act_a)

        # Right Grid (Agent B)
        gx_b = WINDOW_WIDTH - 70 - 6 * tile_size
        self.draw_grid_view(gx_b, gy, tile_size, self.env_b,
                            tile_from=self.comp_tile_b,
                            tile_to=self.comp_tile_b,
                            interp_t=1.0,
                            action=self.comp_act_b)

        # Agent Labels above grids
        lbl_a = self.font_hud.render(f"[A] {name_a}", True, (52, 152, 219))
        lbl_b = self.font_hud.render(f"[B] {name_b}", True, (231, 76, 60))
        self.screen.blit(lbl_a, lbl_a.get_rect(center=(gx_a + 3 * tile_size, gy - 20)))
        self.screen.blit(lbl_b, lbl_b.get_rect(center=(gx_b + 3 * tile_size, gy - 20)))

        # Center Live Scoreboard
        sb_w, sb_h = 420, 430
        sb_x = (WINDOW_WIDTH - sb_w) // 2
        pygame.draw.rect(self.screen, COLOR_CARD_BG, (sb_x, gy, sb_w, sb_h), border_radius=8)
        pygame.draw.rect(self.screen, COLOR_PANEL_BORDER, (sb_x, gy, sb_w, sb_h), width=1, border_radius=8)

        t_surf = self.font_title.render("SYNCHRONIZED RACE SCOREBOARD", True, (241, 196, 15))
        self.screen.blit(t_surf, t_surf.get_rect(center=(WINDOW_WIDTH // 2, gy + 28)))

        col_y = gy + 64
        h_a = self.font_hud.render(f"[A] {name_a}", True, (52, 152, 219))
        h_b = self.font_hud.render(f"[B] {name_b}", True, (231, 76, 60))
        self.screen.blit(h_a, (sb_x + 24, col_y))
        self.screen.blit(h_b, (sb_x + sb_w - h_b.get_width() - 24, col_y))

        rows = [
            ("SCORE", f"{self.comp_score_a:+.0f} pts", f"{self.comp_score_b:+.0f} pts"),
            ("VICTIMS EVACUATED", f"{bin(self.env_a.current_state[2]).count('1')}/3", f"{bin(self.env_b.current_state[2]).count('1')}/3"),
            ("REMAINING ENERGY", f"{self.env_a.current_state[3]}/40", f"{self.env_b.current_state[3]}/40"),
            ("MISSION STATUS", self.comp_status_a, self.comp_status_b)
        ]

        cur_y = col_y + 38
        for lbl, v_a, v_b in rows:
            lbl_surf = self.font_sub.render(lbl, True, COLOR_TEXT_MUTED)
            self.screen.blit(lbl_surf, lbl_surf.get_rect(center=(WINDOW_WIDTH // 2, cur_y)))

            va_surf = self.font_hud.render(v_a, True, (255, 255, 255))
            self.screen.blit(va_surf, (sb_x + 24, cur_y + 16))

            vb_surf = self.font_hud.render(v_b, True, (255, 255, 255))
            self.screen.blit(vb_surf, (sb_x + sb_w - vb_surf.get_width() - 24, cur_y + 16))

            pygame.draw.line(self.screen, (45, 50, 65), (sb_x + 20, cur_y + 42), (sb_x + sb_w - 20, cur_y + 42), 1)
            cur_y += 58

        if self.comp_done_a and self.comp_done_b:
            if self.comp_score_a > self.comp_score_b:
                win_txt = f"WINNER: [A] {name_a}!"
                win_col = (52, 152, 219)
            elif self.comp_score_b > self.comp_score_a:
                win_txt = f"WINNER: [B] {name_b}!"
                win_col = (231, 76, 60)
            else:
                win_txt = "TIE MATCH!"
                win_col = (241, 196, 15)
            w_surf = self.font_title.render(win_txt, True, win_col)
            self.screen.blit(w_surf, w_surf.get_rect(center=(WINDOW_WIDTH // 2, gy + sb_h - 36)))

        self.btn_comp_run.draw(self.screen)
        self.btn_comp_reset.draw(self.screen)
        self.btn_cycle_a.draw(self.screen)
        self.btn_cycle_b.draw(self.screen)

    # =========================================================================
    # 5. MODE 4: PLAY (Human Playable Mode)
    # =========================================================================
    def init_play_mode(self):
        # Dedicated deterministic environment for crisp, accurate WASD/Arrow manual flight
        self.play_slip_enabled = False
        self.play_env = WildfireRescueEnv(slip_prob=0.0)
        self.play_score = 0.0
        self.play_steps = 0
        self.play_modal = None
        self.best_ai_score = 127.1

        # Dedicated animation position for player
        self.play_tile_from = (0, 0)
        self.play_tile_to = (0, 0)
        self.play_interp_t = 1.0
        self.play_action = 0
        self.play_trail = []

        # Wall bump recoil state
        self.play_is_bumping = False
        self.play_bump_timer = 0.0
        self.play_bump_dir = (0, 0)

        px = 675
        self.btn_play_restart = Button((px, 575, 190, 42), "Restart Mission (R)", callback=self.reset_play_game, color=COLOR_ACCENT_GREEN, font_size=14)
        self.btn_play_slip = Button((px + 205, 575, 220, 42), "Stochastic Slip: OFF", callback=self.toggle_play_slip, color=COLOR_BTN_DEFAULT, font_size=13)
        self.reset_play_game()

    def toggle_play_slip(self):
        self.play_slip_enabled = not self.play_slip_enabled
        self.play_env.slip_prob = 0.2 if self.play_slip_enabled else 0.0
        self.btn_play_slip.text = "Stochastic Slip: ON (20%)" if self.play_slip_enabled else "Stochastic Slip: OFF"
        self.btn_play_slip.active = self.play_slip_enabled
        mode_msg = "Stochastic Slip ON (20% lateral drift)" if self.play_slip_enabled else "Exact Manual Controls (Zero Slip)"
        self.show_banner(mode_msg)

    def reset_play_game(self):
        self.play_modal = None
        self.play_env.slip_prob = 0.2 if self.play_slip_enabled else 0.0
        s = self.play_env.reset()
        self.play_score = 0.0
        self.play_steps = 0
        self.play_tile_from = (s[0], s[1])
        self.play_tile_to = (s[0], s[1])
        self.play_interp_t = 1.0
        self.play_action = 0
        self.play_trail.clear()
        self.play_is_bumping = False
        self.show_slip_badge = False
        self.show_banner(f"Mission Start! Active Fire Layout {self.play_env.layout_idx + 1}")

    def handle_play_keydown(self, key):
        if key == pygame.K_r:
            self.reset_play_game()
            return
        if self.play_modal is not None:
            return

        action_map = {
            pygame.K_UP: 0, pygame.K_w: 0,
            pygame.K_DOWN: 1, pygame.K_s: 1,
            pygame.K_LEFT: 2, pygame.K_a: 2,
            pygame.K_RIGHT: 3, pygame.K_d: 3
        }

        if key in action_map:
            act = action_map[key]
            r_old, c_old, mask_old, energy_old = self.play_env.current_state

            next_s, r, done, info = self.play_env.step(act)
            r_new, c_new, mask_new, energy_new = next_s
            actual_act = info.get("actual_action", act)
            self.play_action = actual_act

            self.play_score += r
            self.play_steps += 1

            # Update smooth interpolation
            self.play_tile_from = (r_old, c_old)
            self.play_tile_to = (r_new, c_new)
            self.play_interp_t = 0.0

            # Motion trail
            cx = GRID_ORIGIN_X + c_new * GRID_TILE_SIZE + GRID_TILE_SIZE // 2
            cy = GRID_ORIGIN_Y + r_new * GRID_TILE_SIZE + GRID_TILE_SIZE // 2
            self.play_trail.append((cx, cy))
            if len(self.play_trail) > 15:
                self.play_trail.pop(0)

            # Slip Detection (only when Stochastic Slip is enabled)
            if actual_act != act:
                self.show_slip_badge = True
                self.slip_badge_timer = 1.2
                particle_system.add_floating_text("SLIP! (Lateral Drift)", cx - 45, cy - 35, color=COLOR_ACCENT_ORANGE, font_size=15)

            # Accurate Wall / Boundary Bump Detection in the actual executed direction
            dr, dc = [(-1, 0), (1, 0), (0, -1), (0, 1)][actual_act]
            target_r, target_c = r_old + dr, c_old + dc
            hit_obstacle = not (0 <= target_r < self.play_env.grid_size and
                                0 <= target_c < self.play_env.grid_size and
                                (target_r, target_c) not in self.play_env.walls)
            if hit_obstacle and (r_new, c_new) == (r_old, c_old) and not done:
                self.play_is_bumping = True
                self.play_bump_timer = 0.18
                self.play_bump_dir = (dr, dc)
                particle_system.add_floating_text("WALL BUMP!", cx - 35, cy - 25, color=(210, 220, 235), font_size=15)

            # Victim Rescue Event
            if mask_new > mask_old:
                for v_idx, v_pos in enumerate(self.play_env.victims):
                    if (1 << v_idx) & mask_new and not ((1 << v_idx) & mask_old):
                        vx = GRID_ORIGIN_X + v_pos[1] * GRID_TILE_SIZE + GRID_TILE_SIZE // 2
                        vy = GRID_ORIGIN_Y + v_pos[0] * GRID_TILE_SIZE + GRID_TILE_SIZE // 2
                        particle_system.add_floating_text("+30 RESCUED!", vx - 45, vy - 25, color=COLOR_ACCENT_YELLOW, font_size=22)
                        particle_system.add_sparkle_burst(vx, vy, count=35)

            if done:
                is_win = (r_new == self.play_env.exit_cell[0] and c_new == self.play_env.exit_cell[1])
                resc_cnt = bin(mask_new).count('1')
                fail_r = "Burned in Fire (-50)" if (r_new, c_new) in self.play_env.current_fire_layout else "Energy Exhausted (-20)"
                self.play_modal = ModalDialog(
                    (WINDOW_WIDTH // 2 - 210, WINDOW_HEIGHT // 2 - 150, 420, 300),
                    is_win=is_win,
                    score=self.play_score,
                    victims_rescued=resc_cnt,
                    steps=self.play_steps,
                    reason=fail_r,
                    on_restart=self.reset_play_game,
                    on_menu=lambda: self.switch_mode(MODE_MENU)
                )

    def update_play_mode(self, dt):
        if self.play_interp_t < 1.0:
            self.play_interp_t = min(1.0, self.play_interp_t + dt * 5.0)

        if self.play_is_bumping:
            self.play_bump_timer -= dt
            if self.play_bump_timer <= 0:
                self.play_is_bumping = False

        if self.show_slip_badge:
            self.slip_badge_timer -= dt
            if self.slip_badge_timer <= 0:
                self.show_slip_badge = False

    def draw_play_mode(self):
        self.draw_top_hud("HUMAN RESCUE FLIGHT", f"Score: {self.play_score:+.0f}", env=self.play_env)

        # Compute bump recoil offset
        bump_offset = (0, 0)
        if self.play_is_bumping:
            prog = self.play_bump_timer / 0.18
            dr, dc = self.play_bump_dir
            bump_offset = (dc * 10 * math.sin(prog * math.pi), dr * 10 * math.sin(prog * math.pi))

        self.draw_grid_view(GRID_ORIGIN_X, GRID_ORIGIN_Y, GRID_TILE_SIZE, self.play_env,
                            tile_from=self.play_tile_from,
                            tile_to=self.play_tile_to,
                            interp_t=self.play_interp_t,
                            action=self.play_action,
                            trail=self.play_trail,
                            bump_offset=bump_offset)

        px = 675
        pygame.draw.rect(self.screen, COLOR_PANEL_BG, (px - 10, GRID_ORIGIN_Y, 590, 655), border_radius=8)
        pygame.draw.rect(self.screen, COLOR_PANEL_BORDER, (px - 10, GRID_ORIGIN_Y, 590, 655), width=1, border_radius=8)

        t_surf = self.font_title.render("Manual Rescue Flight Controls", True, COLOR_TEXT_PRIMARY)
        self.screen.blit(t_surf, (px, GRID_ORIGIN_Y + 12))

        # Instructions Card
        c1 = pygame.Rect(px, 122, 570, 205)
        pygame.draw.rect(self.screen, COLOR_CARD_BG, c1, border_radius=6)
        pygame.draw.rect(self.screen, COLOR_PANEL_BORDER, c1, width=1, border_radius=6)

        insts = [
            ("CONTROLS:", "Press W / A / S / D or Arrow Keys to fly (R to Restart)"),
            ("OBJECTIVE:", "Rescue 3 victims (+30 each) then reach SAFE EXIT (+100)"),
            ("FIRE CELLS:", "Active fire tiles are lethal (-50) and end the mission"),
            ("ENERGY:", "40-step budget (-1 per move, -20 penalty if depleted)"),
            ("FLIGHT MODE:", "Exact manual control by default (toggle Slip below)"),
            ("COLLISIONS:", "Hitting a stone wall or perimeter bounces back (BUMP!)")
        ]
        iy = 136
        for title, desc in insts:
            t1 = self.font_hud.render(title, True, (241, 196, 15))
            t2 = self.font_sub.render(desc, True, (236, 240, 241))
            self.screen.blit(t1, (px + 14, iy))
            self.screen.blit(t2, (px + 130, iy + 1))
            iy += 31

        # Live Flight Telemetry & AI Comparison Card
        c2 = pygame.Rect(px, 342, 570, 200)
        pygame.draw.rect(self.screen, COLOR_CARD_BG, c2, border_radius=6)
        pygame.draw.rect(self.screen, COLOR_PANEL_BORDER, c2, width=1, border_radius=6)

        s1 = self.font_title.render("HUMAN VS BENCHMARK AI SCORES", True, (52, 152, 219))
        self.screen.blit(s1, (px + 14, 354))

        slip_status = "ON (20% drift)" if self.play_slip_enabled else "OFF (Exact WASD)"
        slip_col = COLOR_ACCENT_ORANGE if self.play_slip_enabled else COLOR_ACCENT_GREEN
        u_str = f"Your Flight Score: {self.play_score:+.0f} pts   |   Steps: {self.play_steps}/40"
        m_str = f"Control Precision: {slip_status}"
        ai_str = "Optimal AI (Value Iteration): +127.1 pts (20.7 steps avg)"
        ql_str = "Q-Learning Benchmark: +33.2 pts (30.3 steps avg)"

        u_surf = self.font_hud.render(u_str, True, (255, 255, 255))
        m_surf = self.font_hud.render(m_str, True, slip_col)
        ai_surf = self.font_hud.render(ai_str, True, COLOR_ACCENT_GREEN)
        ql_surf = self.font_hud.render(ql_str, True, (241, 196, 15))

        self.screen.blit(u_surf, (px + 14, 396))
        self.screen.blit(m_surf, (px + 14, 428))
        self.screen.blit(ai_surf, (px + 14, 464))
        self.screen.blit(ql_surf, (px + 14, 496))

        self.btn_play_restart.draw(self.screen)
        self.btn_play_slip.draw(self.screen)

        if self.play_modal:
            self.play_modal.draw(self.screen)

    # =========================================================================
    # 6. MODE 5: ANALYSIS (Heatmaps, Policy Arrows & Cell Inspector)
    # =========================================================================
    def init_analysis_mode(self):
        self.overlay_arrows = True
        self.overlay_values = False
        self.overlay_visits = False

        self.analysis_mask = 0
        self.analysis_selected_cell = (0, 0)
        self.analysis_model = None
        self.load_analysis_vi_model()

        px = 675
        self.btn_toggle_arrows = Button((px, 110, 175, 34), "Arrows: ON", callback=self.toggle_arrows, active=True)
        self.btn_toggle_values = Button((px + 195, 110, 175, 34), "Value V(s): OFF", callback=self.toggle_values)
        self.btn_toggle_visits = Button((px + 390, 110, 180, 34), "Visits: OFF", callback=self.toggle_visits)

        self.btn_load_vi = Button((px, 575, 275, 40), "Load VI Solution", callback=self.load_analysis_vi_model, color=COLOR_ACCENT_BLUE, font_size=14)
        self.btn_mask_cycle = Button((px + 295, 575, 275, 40), "Victims: 0/3 Rescued", callback=self.cycle_analysis_mask, font_size=14)

    def load_analysis_vi_model(self):
        path = os.path.join(MODELS_DIR, "value_iteration.pkl")
        if os.path.exists(path):
            with open(path, "rb") as f:
                self.analysis_model = pickle.load(f)
            self.show_banner("Loaded Value Iteration Optimal Solution")

    def toggle_arrows(self):
        self.overlay_arrows = not self.overlay_arrows
        self.btn_toggle_arrows.text = "Arrows: ON" if self.overlay_arrows else "Arrows: OFF"
        self.btn_toggle_arrows.active = self.overlay_arrows

    def toggle_values(self):
        self.overlay_values = not self.overlay_values
        self.btn_toggle_values.text = "Value V(s): ON" if self.overlay_values else "Value V(s): OFF"
        self.btn_toggle_values.active = self.overlay_values

    def toggle_visits(self):
        self.overlay_visits = not self.overlay_visits
        self.btn_toggle_visits.text = "Visits: ON" if self.overlay_visits else "Visits: OFF"
        self.btn_toggle_visits.active = self.overlay_visits

    def cycle_analysis_mask(self):
        masks = [0, 1, 3, 7]
        cur = masks.index(self.analysis_mask) if self.analysis_mask in masks else 0
        self.analysis_mask = masks[(cur + 1) % len(masks)]
        cnt = bin(self.analysis_mask).count('1')
        self.btn_mask_cycle.text = f"Victims: {cnt}/3 Rescued"

    def handle_analysis_click(self, pos):
        # Check if clicked on grid
        gx = pos[0] - GRID_ORIGIN_X
        gy = pos[1] - GRID_ORIGIN_Y
        if 0 <= gx < 6 * GRID_TILE_SIZE and 0 <= gy < 6 * GRID_TILE_SIZE:
            c = gx // GRID_TILE_SIZE
            r = gy // GRID_TILE_SIZE
            self.analysis_selected_cell = (r, c)

    def draw_analysis_mode(self):
        self.draw_top_hud("MDP VALUE FUNCTION & POLICY ANALYSIS", f"Active Victim Mask: {bin(self.analysis_mask)}")

        self.draw_grid_view(GRID_ORIGIN_X, GRID_ORIGIN_Y, GRID_TILE_SIZE, self.env,
                            overlay_arrows=self.overlay_arrows,
                            overlay_values=self.overlay_values,
                            overlay_visits=self.overlay_visits,
                            analysis_mask=self.analysis_mask,
                            analysis_model=self.analysis_model,
                            selected_cell=self.analysis_selected_cell,
                            show_agent=False)

        px = 675
        pygame.draw.rect(self.screen, COLOR_PANEL_BG, (px - 10, GRID_ORIGIN_Y, 590, 655), border_radius=8)
        pygame.draw.rect(self.screen, COLOR_PANEL_BORDER, (px - 10, GRID_ORIGIN_Y, 590, 655), width=1, border_radius=8)

        t_surf = self.font_title.render("Interactive State Diagnostic Inspector", True, COLOR_TEXT_PRIMARY)
        self.screen.blit(t_surf, (px, GRID_ORIGIN_Y + 12))

        self.btn_toggle_arrows.draw(self.screen)
        self.btn_toggle_values.draw(self.screen)
        self.btn_toggle_visits.draw(self.screen)

        # Selected Cell Inspector Card
        sel_r, sel_c = self.analysis_selected_cell
        c_insp = pygame.Rect(px, 160, 570, 165)
        pygame.draw.rect(self.screen, COLOR_CARD_BG, c_insp, border_radius=6)
        pygame.draw.rect(self.screen, COLOR_PANEL_BORDER, c_insp, width=1, border_radius=6)

        hdr = self.font_hud.render(f"INSPECTED CELL: Row {sel_r}, Col {sel_c}", True, (241, 196, 15))
        self.screen.blit(hdr, (px + 12, 172))

        # Retrieve values for inspected cell
        q_vals = [0.0, 0.0, 0.0, 0.0]
        v_val = 0.0
        best_a = 0
        if self.analysis_model:
            Q = self.analysis_model.get("Q", {})
            s_query = (sel_r, sel_c, self.analysis_mask, self.env.initial_energy)
            if s_query in Q:
                q_vals = [float(x) for x in Q[s_query]]
                v_val = max(q_vals)
                best_a = int(np.argmax(q_vals))

        draw_q_values(self.screen, pygame.Rect(px + 12, 200, 546, 115), q_vals, selected_action=best_a)

        # Theoretical Explanations Card
        c1 = pygame.Rect(px, 340, 570, 215)
        pygame.draw.rect(self.screen, COLOR_CARD_BG, c1, border_radius=6)
        pygame.draw.rect(self.screen, COLOR_PANEL_BORDER, c1, width=1, border_radius=6)

        title = self.font_hud.render("THEORETICAL BELLMAN OPTIMALITY PROPERTIES", True, (52, 152, 219))
        self.screen.blit(title, (px + 12, 350))

        f_txt = pygame.font.SysFont("segoeui,arial", 12)
        exps = [
            "• Click any cell on the 6x6 grid to inspect its exact Q-values.",
            "• Policy Arrows: argmax_a Q(s, a) carves safe paths around fires.",
            "• Value Heatmap V(s): Green = high return; Red = fire hazard.",
            "• Visit Count Heatmap: Displays state visitation density.",
            "• Victim Mask Cycling: Watch policy arrows pivot toward the",
            "  EXIT once all 3 victims are rescued in the state bitmask!"
        ]
        cy = 380
        for line in exps:
            s = f_txt.render(line, True, COLOR_TEXT_SECONDARY if line.startswith("  ") else (255, 255, 255))
            self.screen.blit(s, (px + 12, cy))
            cy += 24

        self.btn_load_vi.draw(self.screen)
        self.btn_mask_cycle.draw(self.screen)

    # =========================================================================
    # 7. MODE 6: EXPERIMENT RESULTS (results.csv & PNG Plots)
    # =========================================================================
    def init_results_mode(self):
        self.table_viewer = TableViewer((GRID_ORIGIN_X, 130, 620, 520), CSV_PATH)
        self.plot_viewer = PlotImageViewer((GRID_ORIGIN_X + 640, 130, 570, 520), RESULTS_DIR)

        self.btn_prev_plot = Button((GRID_ORIGIN_X + 640, 665, 130, 36), "< Previous", callback=self.plot_viewer.prev_plot)
        self.btn_zoom_plot = Button((GRID_ORIGIN_X + 640 + 215, 665, 140, 36), "Zoom Graph", callback=self.plot_viewer.toggle_zoom, color=COLOR_ACCENT_BLUE)
        self.btn_next_plot = Button((GRID_ORIGIN_X + 640 + 440, 665, 130, 36), "Next >", callback=self.plot_viewer.next_plot)
        self.btn_refresh = Button((GRID_ORIGIN_X, 665, 160, 36), "Reload Data", callback=self.refresh_results)

    def refresh_results(self):
        self.table_viewer.load_data()
        self.plot_viewer.refresh_list()
        self.show_banner("Reloaded benchmark metrics & plots")

    def draw_results_mode(self):
        self.draw_top_hud("EXPERIMENT BENCHMARKS & REPORT", "results.csv & Saved PNGs", show_single_stats=False)

        ov_r = pygame.Rect(GRID_ORIGIN_X, 75, WINDOW_WIDTH - 2 * GRID_ORIGIN_X, 45)
        pygame.draw.rect(self.screen, COLOR_CARD_BG, ov_r, border_radius=6)
        pygame.draw.rect(self.screen, COLOR_PANEL_BORDER, ov_r, width=1, border_radius=6)

        info_txt = self.font_hud.render("Left: 500 Test Episode Evaluation Table (results.csv)   |   Right: Benchmark Plots (Click image or Zoom Graph)", True, (241, 196, 15))
        self.screen.blit(info_txt, info_txt.get_rect(center=ov_r.center))

        self.table_viewer.draw(self.screen)
        self.plot_viewer.draw(self.screen)

        self.btn_prev_plot.draw(self.screen)
        self.btn_zoom_plot.draw(self.screen)
        self.btn_next_plot.draw(self.screen)
        self.btn_refresh.draw(self.screen)

        if self.plot_viewer.is_zoomed:
            self.plot_viewer.draw_zoomed(self.screen)

    # =========================================================================
    # UNIVERSAL GRID DRAWING ROUTINE
    # =========================================================================
    def draw_grid_view(self, ox, oy, tile_size, env, draw_hud=True,
                       overlay_arrows=False, overlay_values=False,
                       overlay_visits=False, analysis_mask=0, analysis_model=None,
                       tile_from=(0, 0), tile_to=(0, 0), interp_t=1.0, action=0,
                       trail=None, bump_offset=(0, 0), selected_cell=None, show_agent=True):
        cur_time = time.time()
        g_size = env.grid_size

        # Grid Card Background
        g_w = g_size * tile_size
        pygame.draw.rect(self.screen, COLOR_GRID_BG, (ox - 4, oy - 4, g_w + 8, g_w + 8), border_radius=8)
        pygame.draw.rect(self.screen, COLOR_PANEL_BORDER, (ox - 4, oy - 4, g_w + 8, g_w + 8), width=2, border_radius=8)

        r_act, c_act, mask_act, energy_act = env.current_state

        for r in range(g_size):
            for c in range(g_size):
                rect = pygame.Rect(ox + c * tile_size, oy + r * tile_size, tile_size, tile_size)
                pos = (r, c)

                draw_ground_tile(self.screen, rect)

                # State Value Heatmap Overlay
                if overlay_values and analysis_model:
                    val_grid = analysis_model.get("cell_values", None)
                    if val_grid is not None:
                        v = val_grid[r, c]
                        ratio = min(1.0, max(0.0, (v + 50.0) / 180.0))
                        col = (int(231 * (1 - ratio) + 46 * ratio), int(76 * (1 - ratio) + 204 * ratio), 60, 115)
                        h_surf = pygame.Surface((tile_size, tile_size), pygame.SRCALPHA)
                        h_surf.fill(col)
                        self.screen.blit(h_surf, rect.topleft)

                # Visit Count Heatmap Overlay
                if overlay_visits and analysis_model:
                    visits = analysis_model.get("visit_counts", None)
                    if visits is not None and visits.max() > 0:
                        v_ratio = min(1.0, visits[r, c] / float(visits.max()))
                        col = (52, 152, 219, int(150 * v_ratio))
                        v_surf = pygame.Surface((tile_size, tile_size), pygame.SRCALPHA)
                        v_surf.fill(col)
                        self.screen.blit(v_surf, rect.topleft)

                # Tile Contents
                if pos in env.walls:
                    draw_wall_tile(self.screen, rect)
                elif pos in env.current_fire_layout:
                    draw_fire_tile(self.screen, rect, cur_time, particle_system)
                elif pos == env.exit_cell:
                    draw_exit_tile(self.screen, rect, cur_time)
                elif pos in env.victims:
                    v_idx = env.victims.index(pos)
                    rescued = bool(mask_act & (1 << v_idx))
                    draw_victim(self.screen, rect, cur_time, victim_id=v_idx + 1, rescued=rescued)

                # Selected Cell Highlight in Analysis mode
                if selected_cell and selected_cell == (r, c):
                    pygame.draw.rect(self.screen, (46, 204, 113), rect, width=3, border_radius=4)

                # Policy Arrows Overlay
                if overlay_arrows and analysis_model:
                    pol = analysis_model.get("policy", None)
                    arrow_syms = {0: "↑", 1: "↓", 2: "←", 3: "→"}
                    if pol and pos not in env.walls and pos not in env.current_fire_layout and pos != env.exit_cell:
                        s_query = (r, c, analysis_mask, env.initial_energy)
                        a_dir = pol.get(s_query, None)
                        if a_dir is not None and a_dir in arrow_syms:
                            font_ar = pygame.font.SysFont("segoeui,arial", int(tile_size * 0.35), bold=True)
                            ar_surf = font_ar.render(arrow_syms[a_dir], True, (52, 152, 219))
                            self.screen.blit(ar_surf, ar_surf.get_rect(center=rect.center))

        # Agent Smooth Interpolation Position
        if show_agent:
            t = interp_t
            r_draw = (1.0 - t) * tile_from[0] + t * tile_to[0]
            c_draw = (1.0 - t) * tile_from[1] + t * tile_to[1]

            agent_cx = ox + c_draw * tile_size + tile_size // 2
            agent_cy = oy + r_draw * tile_size + tile_size // 2

            draw_agent(self.screen, agent_cx, agent_cy, tile_size,
                       direction=action,
                       rotor_angle=self.rotor_angle,
                       trail=trail,
                       bump_offset=bump_offset)

            if self.show_slip_badge:
                draw_slip_badge(self.screen, agent_cx, agent_cy)

    # =========================================================================
    # UNIVERSAL TOP HUD BAR
    # =========================================================================
    def draw_top_hud(self, title_text, extra_info="", env=None, show_single_stats=True):
        active_env = env if env is not None else self.env
        hud_rect = pygame.Rect(0, 0, WINDOW_WIDTH, 64)
        pygame.draw.rect(self.screen, (20, 24, 34), hud_rect)
        pygame.draw.line(self.screen, COLOR_PANEL_BORDER, (0, 64), (WINDOW_WIDTH, 64), 1)

        t_surf = self.font_hud.render(title_text, True, (255, 255, 255))
        self.screen.blit(t_surf, (24, 14))

        sub_surf = self.font_sub.render(extra_info, True, COLOR_TEXT_SECONDARY)
        self.screen.blit(sub_surf, (24, 36))

        if show_single_stats:
            # Energy bar & Victims status
            _, _, mask, energy = active_env.current_state
            draw_energy_bar(self.screen, (420, 18, 180, 26), energy, max_energy=40)
            draw_victims_status(self.screen, 630, 22, mask, num_victims=3)

            # Fire Layout badge with vector diamond icon
            fl_rect = pygame.Rect(840, 18, 150, 26)
            pygame.draw.rect(self.screen, (45, 25, 25), fl_rect, border_radius=4)
            pygame.draw.rect(self.screen, COLOR_ACCENT_RED, fl_rect, width=1, border_radius=4)
            fx, fy = fl_rect.left + 14, fl_rect.centery
            pygame.draw.polygon(self.screen, COLOR_ACCENT_ORANGE, [(fx, fy - 6), (fx + 5, fy), (fx, fy + 6), (fx - 5, fy)])
            fl_txt = self.font_hud.render(f"Fire Layout {active_env.layout_idx + 1}", True, (241, 196, 15))
            self.screen.blit(fl_txt, (fx + 12, fl_rect.top + 4))

        # Clickable Menu Back button in HUD
        self.btn_hud_menu.draw(self.screen)

    # =========================================================================
    # SWITCH MODE & STATE MACHINE
    # =========================================================================
    def switch_mode(self, new_mode):
        self.mode = new_mode
        self.show_banner(f"Switched to: {new_mode} MODE")
        if new_mode == MODE_WATCH:
            self.restart_watch_episode()
        elif new_mode == MODE_PLAY:
            self.reset_play_game()
        elif new_mode == MODE_COMPARE:
            self.reset_compare()

    # =========================================================================
    # MAIN EVENT LOOP
    # =========================================================================
    def run(self):
        while self.running:
            dt = self.clock.tick(60) / 1000.0
            self.rotor_angle += dt * 25.0

            if self.banner_timer > 0:
                self.banner_timer -= dt

            particle_system.update(dt)

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.running = False
                    break

                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        if self.mode == MODE_RESULTS and self.plot_viewer.is_zoomed:
                            self.plot_viewer.is_zoomed = False
                        elif self.mode != MODE_MENU:
                            self.switch_mode(MODE_MENU)
                        else:
                            self.running = False
                    elif event.key == pygame.K_F11:
                        self.is_fullscreen = not self.is_fullscreen
                        if self.is_fullscreen:
                            self.screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT), pygame.FULLSCREEN | pygame.SCALED)
                        else:
                            try:
                                self.screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT), pygame.RESIZABLE | pygame.SCALED)
                            except pygame.error:
                                self.screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
                    elif event.key == pygame.K_SPACE:
                        if self.mode == MODE_WATCH:
                            self.toggle_watch_play()
                        elif self.mode == MODE_COMPARE:
                            self.toggle_compare()

                    # Play Mode Arrow Keys / WASD
                    if self.mode == MODE_PLAY:
                        self.handle_play_keydown(event.key)

                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    if self.mode == MODE_ANALYSIS:
                        self.handle_analysis_click(event.pos)
                    elif self.mode == MODE_RESULTS:
                        if self.plot_viewer.is_zoomed:
                            self.plot_viewer.is_zoomed = False
                            continue
                        elif self.plot_viewer.rect.collidepoint(event.pos):
                            self.plot_viewer.toggle_zoom()

                # Top HUD Menu button active in all sub-modes
                if self.mode != MODE_MENU:
                    self.btn_hud_menu.handle_event(event)

                # UI Button events depending on active mode
                if self.mode == MODE_MENU:
                    for btn in self.menu_buttons:
                        btn.handle_event(event)
                elif self.mode == MODE_TRAIN:
                    for btn in [self.btn_train_start, self.btn_train_pause, self.btn_train_stop,
                                self.btn_speed_1, self.btn_speed_5, self.btn_speed_20, self.btn_speed_max,
                                self.btn_toggle_agent, self.btn_algo_prev, self.btn_algo_next,
                                self.btn_ep_minus, self.btn_ep_plus]:
                        btn.handle_event(event)
                elif self.mode == MODE_WATCH:
                    if self.modal_dialog:
                        self.modal_dialog.handle_event(event)
                    else:
                        for btn in [self.btn_watch_play, self.btn_watch_step, self.btn_watch_restart,
                                    self.btn_watch_speed, self.btn_watch_gif, self.btn_model_prev,
                                    self.btn_model_next, self.btn_layout_prev, self.btn_layout_next]:
                            btn.handle_event(event)
                elif self.mode == MODE_COMPARE:
                    for btn in [self.btn_comp_run, self.btn_comp_reset, self.btn_cycle_a, self.btn_cycle_b]:
                        btn.handle_event(event)
                elif self.mode == MODE_PLAY:
                    if self.play_modal:
                        self.play_modal.handle_event(event)
                    else:
                        self.btn_play_restart.handle_event(event)
                        self.btn_play_slip.handle_event(event)
                elif self.mode == MODE_ANALYSIS:
                    for btn in [self.btn_toggle_arrows, self.btn_toggle_values, self.btn_toggle_visits,
                                self.btn_load_vi, self.btn_mask_cycle]:
                        btn.handle_event(event)
                elif self.mode == MODE_RESULTS:
                    if not self.plot_viewer.is_zoomed:
                        for btn in [self.btn_prev_plot, self.btn_zoom_plot, self.btn_next_plot, self.btn_refresh]:
                            btn.handle_event(event)

            # Mode Updates
            if self.mode == MODE_TRAIN:
                self.step_training()
            elif self.mode == MODE_WATCH:
                self.update_watch_mode(dt)
            elif self.mode == MODE_COMPARE:
                self.update_compare_mode(dt)
            elif self.mode == MODE_PLAY:
                self.update_play_mode(dt)

            # Screen Drawing
            self.screen.fill(COLOR_BG_DARK)

            if self.mode == MODE_MENU:
                self.draw_menu()
            elif self.mode == MODE_TRAIN:
                self.draw_train_mode()
            elif self.mode == MODE_WATCH:
                self.draw_watch_mode()
            elif self.mode == MODE_COMPARE:
                self.draw_compare_mode()
            elif self.mode == MODE_PLAY:
                self.draw_play_mode()
            elif self.mode == MODE_ANALYSIS:
                self.draw_analysis_mode()
            elif self.mode == MODE_RESULTS:
                self.draw_results_mode()

            particle_system.draw(self.screen)

            # Animated Conditions Changing Banner
            if self.banner_timer > 0:
                alpha = min(255, int(255 * (self.banner_timer / 0.5))) if self.banner_timer < 0.5 else 255
                b_surf = pygame.Surface((440, 40), pygame.SRCALPHA)
                pygame.draw.rect(b_surf, (22, 26, 36, int(alpha * 0.9)), b_surf.get_rect(), border_radius=8)
                pygame.draw.rect(b_surf, (241, 196, 15, alpha), b_surf.get_rect(), width=1, border_radius=8)
                txt = self.font_banner.render(self.banner_text, True, (255, 255, 255))
                txt.set_alpha(alpha)
                b_surf.blit(txt, txt.get_rect(center=b_surf.get_rect().center))
                self.screen.blit(b_surf, (WINDOW_WIDTH // 2 - 220, 72))

            pygame.display.flip()

        pygame.quit()


def main():
    app = WildfireGameApp()
    app.run()


if __name__ == "__main__":
    main()
