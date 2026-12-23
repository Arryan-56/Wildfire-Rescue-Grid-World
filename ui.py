"""
ui.py - UI Components, Panels, Charts, and Modals for Pygame

Enhanced for 1280x768 resolution:
- Button (rounded, hover effects, icons, tooltips, active states)
- LiveChart (real-time moving-average line chart rendered with pygame)
- ProgressBar (smooth gradient bar with percentage label)
- EnergyBar (color-shifting energy meter green -> yellow -> red)
- VictimsStatus (3 victim rescue indicators)
- QValuesBarChart (horizontal Q-value breakdown for the 4 actions)
- TableViewer (renders results.csv in-game with alternating row colors)
- PlotImageViewer (displays saved PNG plots with next/previous controls)
- ModalDialog (Win/Loss overlays with stars, scores, and reasons)
"""

import math
import os
import pygame
import pandas as pd

# UI Color Palette
COLOR_PANEL_BG = (22, 26, 36)
COLOR_PANEL_BORDER = (46, 56, 76)
COLOR_CARD_BG = (28, 34, 48)
COLOR_TEXT_PRIMARY = (236, 240, 241)
COLOR_TEXT_SECONDARY = (165, 178, 195)
COLOR_TEXT_MUTED = (105, 115, 132)

COLOR_BTN_DEFAULT = (42, 50, 68)
COLOR_BTN_HOVER = (58, 70, 94)
COLOR_BTN_ACTIVE = (41, 128, 185)
COLOR_BTN_DISABLED = (28, 32, 42)

COLOR_ACCENT_BLUE = (41, 128, 185)
COLOR_ACCENT_GREEN = (46, 204, 113)
COLOR_ACCENT_RED = (231, 76, 60)
COLOR_ACCENT_YELLOW = (241, 196, 15)
COLOR_ACCENT_ORANGE = (230, 126, 34)


class Button:
    """Modern rounded clickable button with hover animations and optional tooltip."""
    def __init__(self, rect, text, callback=None, color=COLOR_BTN_DEFAULT,
                 hover_color=COLOR_BTN_HOVER, active_color=COLOR_BTN_ACTIVE,
                 text_color=COLOR_TEXT_PRIMARY, font_size=13, active=False,
                 disabled=False, tooltip=None, icon=None):
        self.rect = pygame.Rect(rect)
        self.text = text
        self.callback = callback
        self.color = color
        self.hover_color = hover_color
        self.active_color = active_color
        self.text_color = text_color
        self.font = pygame.font.SysFont("segoeui,arial", font_size, bold=True)
        self.active = active
        self.disabled = disabled
        self.tooltip = tooltip
        self.icon = icon
        self.is_hovered = False

    def handle_event(self, event):
        if self.disabled:
            return False
        if event.type == pygame.MOUSEMOTION:
            self.is_hovered = self.rect.collidepoint(event.pos)
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.rect.collidepoint(event.pos):
                if self.callback:
                    self.callback()
                return True
        return False

    def draw(self, surface):
        if self.disabled:
            bg_col = COLOR_BTN_DISABLED
            border_col = (38, 44, 56)
            txt_col = COLOR_TEXT_MUTED
        elif self.active:
            bg_col = self.active_color
            border_col = (110, 190, 245)
            txt_col = (255, 255, 255)
        elif self.is_hovered:
            bg_col = self.hover_color
            border_col = (85, 102, 130)
            txt_col = (255, 255, 255)
        else:
            bg_col = self.color
            border_col = COLOR_PANEL_BORDER
            txt_col = self.text_color

        pygame.draw.rect(surface, bg_col, self.rect, border_radius=6)
        pygame.draw.rect(surface, border_col, self.rect, width=1, border_radius=6)

        label = f"{self.icon} {self.text}" if self.icon else self.text
        text_surf = self.font.render(label, True, txt_col)
        surface.blit(text_surf, text_surf.get_rect(center=self.rect.center))


class LiveChart:
    """Real-time 100-episode moving average reward line chart with clear gridlines and axes."""
    def __init__(self, rect, title="Reward per Episode (100-MA)"):
        self.rect = pygame.Rect(rect)
        self.title = title
        self.rewards = []
        self.moving_avg = []
        self.window_size = 100
        self.font_title = pygame.font.SysFont("segoeui,arial", 13, bold=True)
        self.font_axis = pygame.font.SysFont("segoeui,arial", 11)
        self.font_stat = pygame.font.SysFont("segoeui,arial", 11, bold=True)

    def add_point(self, val):
        self.rewards.append(float(val))
        n = len(self.rewards)
        if n < self.window_size:
            ma = sum(self.rewards) / n
        else:
            ma = sum(self.rewards[-self.window_size:]) / float(self.window_size)
        self.moving_avg.append(ma)

    def clear(self):
        self.rewards.clear()
        self.moving_avg.clear()

    def set_data(self, history):
        self.clear()
        for r in history:
            self.add_point(r)

    def draw(self, surface):
        # Card Background
        pygame.draw.rect(surface, COLOR_CARD_BG, self.rect, border_radius=8)
        pygame.draw.rect(surface, COLOR_PANEL_BORDER, self.rect, width=1, border_radius=8)

        # Title
        title_surf = self.font_title.render(self.title, True, COLOR_TEXT_PRIMARY)
        surface.blit(title_surf, (self.rect.left + 12, self.rect.top + 8))

        # Chart plotting area with room for Y-axis ticks on left and X-axis ticks on bottom
        pad_left = 44
        pad_right = 14
        pad_top = 32
        pad_bottom = 24
        chart_w = self.rect.width - pad_left - pad_right
        chart_h = self.rect.height - pad_top - pad_bottom
        cx, cy = self.rect.left + pad_left, self.rect.top + pad_top

        plot_rect = pygame.Rect(cx, cy, chart_w, chart_h)
        pygame.draw.rect(surface, (16, 20, 28), plot_rect, border_radius=4)
        pygame.draw.rect(surface, (46, 56, 74), plot_rect, width=1, border_radius=4)

        if len(self.moving_avg) < 2:
            no_data = self.font_axis.render("Waiting for training data... Press Start Training", True, COLOR_TEXT_MUTED)
            surface.blit(no_data, no_data.get_rect(center=plot_rect.center))
            return

        # Determine nice y-scale bounds
        raw_min = min(-60.0, min(self.moving_avg) - 10.0)
        raw_max = max(140.0, max(self.moving_avg) + 15.0)
        min_y = math.floor(raw_min / 25.0) * 25.0
        max_y = math.ceil(raw_max / 25.0) * 25.0
        y_range = max(1.0, max_y - min_y)

        # Horizontal gridlines & Y-axis labels
        num_ticks = 4
        for t_i in range(num_ticks + 1):
            frac = t_i / float(num_ticks)
            val = min_y + frac * y_range
            gy = cy + chart_h - int(frac * chart_h)
            line_col = (70, 82, 105) if abs(val) < 1e-6 else (32, 38, 52)
            pygame.draw.line(surface, line_col, (cx + 1, gy), (cx + chart_w - 1, gy), 1)
            lbl = self.font_axis.render(f"{val:+.0f}" if val != 0 else "0", True, COLOR_TEXT_SECONDARY)
            surface.blit(lbl, (cx - lbl.get_width() - 6, gy - lbl.get_height() // 2))

        # Zero reference line if not already on a tick
        zero_ratio = (0.0 - min_y) / y_range
        zero_y = cy + chart_h - int(zero_ratio * chart_h)
        if cy <= zero_y <= cy + chart_h:
            pygame.draw.line(surface, (75, 88, 112), (cx + 1, zero_y), (cx + chart_w - 1, zero_y), 1)

        # Downsample points for smooth 60 FPS rendering
        n_pts = len(self.moving_avg)
        step_x = chart_w / float(max(1, n_pts - 1))
        stride = max(1, n_pts // 300)

        # Raw reward faint trace
        raw_pts = []
        pts = []
        for i in range(0, n_pts, stride):
            x = cx + int(i * step_x)
            val = self.moving_avg[i]
            y = cy + chart_h - int(((val - min_y) / y_range) * chart_h)
            pts.append((x, max(cy + 2, min(cy + chart_h - 2, y))))

            r_val = self.rewards[i]
            ry = cy + chart_h - int(((r_val - min_y) / y_range) * chart_h)
            raw_pts.append((x, max(cy + 2, min(cy + chart_h - 2, ry))))

        if pts and pts[-1][0] < cx + chart_w - 2:
            val = self.moving_avg[-1]
            y = cy + chart_h - int(((val - min_y) / y_range) * chart_h)
            pts.append((cx + chart_w, max(cy + 2, min(cy + chart_h - 2, y))))

        if len(raw_pts) >= 2:
            pygame.draw.lines(surface, (52, 152, 219, 80) if surface.get_flags() & pygame.SRCALPHA else (38, 66, 94), False, raw_pts, 1)

        if len(pts) >= 2:
            # Gradient fill under MA curve
            poly_pts = [(cx, cy + chart_h)] + pts + [(pts[-1][0], cy + chart_h)]
            poly_surf = pygame.Surface((self.rect.width, self.rect.height), pygame.SRCALPHA)
            poly_local = [(p[0] - self.rect.left, p[1] - self.rect.top) for p in poly_pts]
            pygame.draw.polygon(poly_surf, (46, 204, 113, 45), poly_local)
            surface.blit(poly_surf, self.rect.topleft)

            # Main MA line
            pygame.draw.lines(surface, COLOR_ACCENT_GREEN, False, pts, 2)

        # X-axis labels
        ep_start = self.font_axis.render("Ep 1", True, COLOR_TEXT_MUTED)
        ep_mid = self.font_axis.render(f"Ep {n_pts // 2}", True, COLOR_TEXT_MUTED)
        ep_end = self.font_axis.render(f"Ep {n_pts}", True, COLOR_TEXT_MUTED)
        surface.blit(ep_start, (cx, cy + chart_h + 4))
        surface.blit(ep_mid, (cx + chart_w // 2 - ep_mid.get_width() // 2, cy + chart_h + 4))
        surface.blit(ep_end, (cx + chart_w - ep_end.get_width(), cy + chart_h + 4))

        # Current & Best MA value badges
        cur_val = self.moving_avg[-1]
        best_val = max(self.moving_avg)
        cur_txt = self.font_stat.render(f"100-MA: {cur_val:+.1f}  |  Peak: {best_val:+.1f}", True, COLOR_ACCENT_YELLOW)
        surface.blit(cur_txt, (self.rect.right - cur_txt.get_width() - 12, self.rect.top + 9))


class ProgressBar:
    """Smooth horizontal progress bar."""
    def __init__(self, rect, max_val=2000, label="Training"):
        self.rect = pygame.Rect(rect)
        self.max_val = max_val
        self.current = 0
        self.label = label
        self.font = pygame.font.SysFont("segoeui,arial", 12, bold=True)

    def set_progress(self, current, max_val=None):
        self.current = current
        if max_val:
            self.max_val = max_val

    def draw(self, surface):
        pygame.draw.rect(surface, (20, 24, 32), self.rect, border_radius=6)
        pygame.draw.rect(surface, COLOR_PANEL_BORDER, self.rect, width=1, border_radius=6)

        ratio = min(1.0, max(0.0, self.current / float(max(1, self.max_val))))
        fill_w = int(self.rect.width * ratio)
        if fill_w > 0:
            fill_rect = pygame.Rect(self.rect.left, self.rect.top, fill_w, self.rect.height)
            pygame.draw.rect(surface, COLOR_ACCENT_BLUE, fill_rect, border_radius=6)

        pct_txt = f"{self.label}: {self.current}/{self.max_val} ({ratio * 100:.1f}%)"
        txt_surf = self.font.render(pct_txt, True, (255, 255, 255))
        surface.blit(txt_surf, txt_surf.get_rect(center=self.rect.center))


def draw_energy_bar(surface, rect, energy, max_energy=40):
    """Draws an energy budget bar shifting from green to yellow to red."""
    r = pygame.Rect(rect)
    pygame.draw.rect(surface, (18, 22, 28), r, border_radius=5)
    pygame.draw.rect(surface, COLOR_PANEL_BORDER, r, width=1, border_radius=5)

    ratio = min(1.0, max(0.0, energy / float(max_energy)))
    if ratio > 0.6:
        bar_col = COLOR_ACCENT_GREEN
    elif ratio > 0.3:
        bar_col = COLOR_ACCENT_ORANGE
    else:
        bar_col = COLOR_ACCENT_RED

    fill_w = int(r.width * ratio)
    if fill_w > 0:
        fill_r = pygame.Rect(r.left, r.top, fill_w, r.height)
        pygame.draw.rect(surface, bar_col, fill_r, border_radius=5)

    font = pygame.font.SysFont("segoeui,arial", 11, bold=True)
    txt = font.render(f"ENERGY: {energy}/{max_energy}", True, (255, 255, 255))
    surface.blit(txt, txt.get_rect(center=r.center))


def draw_victims_status(surface, x, y, mask, num_victims=3):
    """Draws 3 victim rescue status indicators."""
    font = pygame.font.SysFont("segoeui,arial", 12, bold=True)
    lbl = font.render("VICTIMS:", True, COLOR_TEXT_SECONDARY)
    surface.blit(lbl, (x, y + 2))
    cur_x = x + lbl.get_width() + 10

    for i in range(num_victims):
        rescued = bool(mask & (1 << i))
        col = COLOR_ACCENT_YELLOW if rescued else (60, 68, 80)
        border_col = (255, 255, 255) if rescued else (85, 95, 110)

        pygame.draw.circle(surface, col, (cur_x + 9, y + 5), 4)
        pygame.draw.rect(surface, col, (cur_x + 4, y + 10, 10, 9), border_radius=3)
        pygame.draw.rect(surface, border_col, (cur_x + 2, y + 2, 14, 18), width=1, border_radius=3)

        cur_x += 22


def draw_q_values(surface, rect, q_values, selected_action=0):
    """Draws 4 horizontal bars showing Q-values for UP, DOWN, LEFT, RIGHT."""
    r = pygame.Rect(rect)
    pygame.draw.rect(surface, COLOR_CARD_BG, r, border_radius=8)
    pygame.draw.rect(surface, COLOR_PANEL_BORDER, r, width=1, border_radius=8)

    font_title = pygame.font.SysFont("segoeui,arial", 12, bold=True)
    title = font_title.render("ACTION Q-VALUES (Current State)", True, COLOR_TEXT_PRIMARY)
    surface.blit(title, (r.left + 12, r.top + 8))

    action_names = ["UP (0)", "DOWN (1)", "LEFT (2)", "RIGHT (3)"]
    font_act = pygame.font.SysFont("segoeui,arial", 11, bold=True)

    if q_values is None or len(q_values) < 4:
        q_values = [0.0, 0.0, 0.0, 0.0]

    max_abs = max(1.0, max(abs(q) for q in q_values))
    bar_y = r.top + 34
    bar_h = 18
    spacing = 25

    for a in range(4):
        val = q_values[a]
        is_best = (a == selected_action)

        label_col = COLOR_ACCENT_YELLOW if is_best else COLOR_TEXT_SECONDARY
        lbl = font_act.render(action_names[a], True, label_col)
        surface.blit(lbl, (r.left + 12, bar_y + 1))

        bar_x = r.left + 90
        bar_w = r.width - 180
        pygame.draw.rect(surface, (20, 24, 32), (bar_x, bar_y, bar_w, bar_h), border_radius=4)

        mid_x = bar_x + bar_w // 2
        pygame.draw.line(surface, (55, 65, 80), (mid_x, bar_y), (mid_x, bar_y + bar_h), 1)

        val_ratio = val / max_abs
        fill_pixels = int((bar_w // 2) * abs(val_ratio))
        fill_col = COLOR_ACCENT_GREEN if val >= 0 else COLOR_ACCENT_RED
        if is_best:
            fill_col = (52, 152, 219)

        if val >= 0:
            fill_rect = pygame.Rect(mid_x, bar_y + 2, fill_pixels, bar_h - 4)
        else:
            fill_rect = pygame.Rect(mid_x - fill_pixels, bar_y + 2, fill_pixels, bar_h - 4)
        pygame.draw.rect(surface, fill_col, fill_rect, border_radius=3)

        val_str = f"{val:+.1f}"
        val_txt = font_act.render(val_str, True, (255, 255, 255) if is_best else COLOR_TEXT_MUTED)
        surface.blit(val_txt, (bar_x + bar_w + 10, bar_y + 1))

        bar_y += spacing


class TableViewer:
    """Renders results.csv inside Pygame with clean styled columns and rows that fit cleanly."""
    def __init__(self, rect, csv_path):
        self.rect = pygame.Rect(rect)
        self.csv_path = csv_path
        self.df = None
        self.font_header = pygame.font.SysFont("segoeui,arial", 11, bold=True)
        self.font_cell = pygame.font.SysFont("segoeui,arial", 11)
        self.load_data()

    def load_data(self):
        if os.path.exists(self.csv_path):
            try:
                self.df = pd.read_csv(self.csv_path)
            except Exception:
                self.df = None

    def draw(self, surface):
        pygame.draw.rect(surface, COLOR_CARD_BG, self.rect, border_radius=8)
        pygame.draw.rect(surface, COLOR_PANEL_BORDER, self.rect, width=1, border_radius=8)

        if self.df is None or len(self.df) == 0:
            font = pygame.font.SysFont("segoeui,arial", 13)
            txt = font.render("No benchmark results found. Run train_all.py or main.py.", True, COLOR_TEXT_MUTED)
            surface.blit(txt, txt.get_rect(center=self.rect.center))
            return

        # Clean short header labels that never overlap
        short_headers = {
            "Algorithm": "Algorithm",
            "Average Reward": "Avg Rew",
            "Reward Std": "Std Dev",
            "Rescue Rate (%)": "Rescue %",
            "Success Rate (%)": "Success %",
            "Average Steps": "Avg Steps"
        }

        cols = list(self.df.columns)
        inner_w = self.rect.width - 24
        # Proportional column widths summing to inner_w (e.g. 34% for Algorithm, ~13.2% for each metric)
        ratios = [0.35, 0.13, 0.12, 0.13, 0.14, 0.13]
        col_widths = [int(inner_w * r) for r in ratios]
        cur_y = self.rect.top + 12

        # Header Row
        pygame.draw.rect(surface, (40, 49, 66), (self.rect.left + 8, cur_y, self.rect.width - 16, 30), border_radius=5)
        cur_x = self.rect.left + 14
        for i, col in enumerate(cols):
            w = col_widths[i] if i < len(col_widths) else 70
            hdr_label = short_headers.get(str(col), str(col))
            hdr = self.font_header.render(hdr_label, True, (241, 196, 15))
            if i == 0:
                surface.blit(hdr, (cur_x, cur_y + 7))
            else:
                surface.blit(hdr, (cur_x + w - hdr.get_width() - 6, cur_y + 7))
            cur_x += w

        cur_y += 36

        # Data Rows
        for r_idx, row in self.df.iterrows():
            if cur_y + 28 > self.rect.bottom - 8:
                break
            row_bg = (33, 40, 54) if r_idx % 2 == 0 else (26, 32, 44)
            row_rect = pygame.Rect(self.rect.left + 8, cur_y, self.rect.width - 16, 28)
            pygame.draw.rect(surface, row_bg, row_rect, border_radius=4)

            cur_x = self.rect.left + 14
            for c_idx, val in enumerate(row):
                w = col_widths[c_idx] if c_idx < len(col_widths) else 70
                val_str = str(val)
                val_col = COLOR_TEXT_PRIMARY
                if c_idx == 1:
                    try:
                        v = float(val)
                        val_col = COLOR_ACCENT_GREEN if v > 0 else COLOR_ACCENT_RED
                        val_str = f"{v:+.2f}"
                    except ValueError:
                        pass
                elif c_idx in (3, 4):
                    try:
                        v = float(val)
                        if c_idx == 4:
                            val_col = COLOR_ACCENT_GREEN if v >= 50 else COLOR_ACCENT_YELLOW
                        val_str = f"{v:.1f}%"
                    except ValueError:
                        pass

                txt = self.font_cell.render(val_str, True, val_col)
                if c_idx == 0:
                    # Truncate algorithm name if needed to fit column
                    if txt.get_width() > w - 8:
                        while len(val_str) > 3 and self.font_cell.size(val_str + "..")[0] > w - 8:
                            val_str = val_str[:-1]
                        txt = self.font_cell.render(val_str + "..", True, val_col)
                    surface.blit(txt, (cur_x, cur_y + 6))
                else:
                    surface.blit(txt, (cur_x + w - txt.get_width() - 6, cur_y + 6))
                cur_x += w

            cur_y += 32


class PlotImageViewer:
    """Displays saved PNG plots from results/ with Next / Prev controls and click-to-zoom."""
    def __init__(self, rect, results_dir):
        self.rect = pygame.Rect(rect)
        self.results_dir = results_dir
        self.image_files = []
        self.cur_idx = 0
        self.raw_surface = None
        self.loaded_surface = None
        self.zoomed_surface = None
        self.is_zoomed = False
        self.font = pygame.font.SysFont("segoeui,arial", 12, bold=True)
        self.font_hint = pygame.font.SysFont("segoeui,arial", 11)
        self.refresh_list()

    def refresh_list(self):
        if os.path.exists(self.results_dir):
            files = sorted([f for f in os.listdir(self.results_dir) if f.endswith('.png')])
            self.image_files = files
        self.load_current_image()

    def load_current_image(self):
        if not self.image_files:
            self.raw_surface = None
            self.loaded_surface = None
            self.zoomed_surface = None
            return
        path = os.path.join(self.results_dir, self.image_files[self.cur_idx])
        try:
            raw = pygame.image.load(path).convert_alpha()
            self.raw_surface = raw
            max_w = self.rect.width - 20
            max_h = self.rect.height - 52
            w, h = raw.get_size()
            scale = min(max_w / w, max_h / h)
            new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
            self.loaded_surface = pygame.transform.smoothscale(raw, (new_w, new_h))

            # Precompute zoomed surface for 1280x768 lightbox
            z_max_w, z_max_h = 1180, 640
            z_scale = min(z_max_w / w, z_max_h / h)
            zw, zh = max(1, int(w * z_scale)), max(1, int(h * z_scale))
            self.zoomed_surface = pygame.transform.smoothscale(raw, (zw, zh))
        except Exception:
            self.raw_surface = None
            self.loaded_surface = None
            self.zoomed_surface = None

    def next_plot(self):
        if self.image_files:
            self.cur_idx = (self.cur_idx + 1) % len(self.image_files)
            self.load_current_image()

    def prev_plot(self):
        if self.image_files:
            self.cur_idx = (self.cur_idx - 1) % len(self.image_files)
            self.load_current_image()

    def toggle_zoom(self):
        if self.zoomed_surface is not None:
            self.is_zoomed = not self.is_zoomed

    def draw(self, surface):
        pygame.draw.rect(surface, COLOR_CARD_BG, self.rect, border_radius=8)
        pygame.draw.rect(surface, COLOR_PANEL_BORDER, self.rect, width=1, border_radius=8)

        if not self.image_files:
            font = pygame.font.SysFont("segoeui,arial", 13)
            txt = font.render("No plots generated yet. Run main.py first.", True, COLOR_TEXT_MUTED)
            surface.blit(txt, txt.get_rect(center=self.rect.center))
            return

        pretty_name = self.image_files[self.cur_idx].replace("_", " ").replace(".png", "").title()
        title_txt = f"[{self.cur_idx + 1}/{len(self.image_files)}] {pretty_name}"
        t_surf = self.font.render(title_txt, True, (255, 255, 255))
        surface.blit(t_surf, (self.rect.left + 14, self.rect.top + 10))

        hint = self.font_hint.render("Click image to Zoom", True, COLOR_ACCENT_YELLOW)
        surface.blit(hint, (self.rect.right - hint.get_width() - 14, self.rect.top + 11))

        if self.loaded_surface:
            plot_rect = self.loaded_surface.get_rect(center=(self.rect.centerx, self.rect.centery + 14))
            frame = plot_rect.inflate(8, 8)
            pygame.draw.rect(surface, (245, 247, 250), frame, border_radius=6)
            surface.blit(self.loaded_surface, plot_rect)

    def draw_zoomed(self, surface):
        if not self.is_zoomed or self.zoomed_surface is None:
            return
        overlay = pygame.Surface(surface.get_size(), pygame.SRCALPHA)
        overlay.fill((10, 12, 18, 220))
        surface.blit(overlay, (0, 0))

        sw, sh = surface.get_size()
        plot_rect = self.zoomed_surface.get_rect(center=(sw // 2, sh // 2 + 12))
        frame = plot_rect.inflate(16, 16)
        pygame.draw.rect(surface, (250, 250, 252), frame, border_radius=8)
        pygame.draw.rect(surface, COLOR_ACCENT_BLUE, frame, width=2, border_radius=8)
        surface.blit(self.zoomed_surface, plot_rect)

        pretty_name = self.image_files[self.cur_idx].replace("_", " ").replace(".png", "").title()
        hdr = self.font.render(f"[{self.cur_idx + 1}/{len(self.image_files)}] {pretty_name}  (Click anywhere or press ESC to close)", True, (255, 255, 255))
        surface.blit(hdr, hdr.get_rect(center=(sw // 2, 26)))


class ModalDialog:
    """Win / Loss game over modal overlay with stars, score summary, and buttons."""
    def __init__(self, rect, is_win, score, victims_rescued, steps, reason="", on_restart=None, on_menu=None):
        self.rect = pygame.Rect(rect)
        self.is_win = is_win
        self.score = score
        self.victims = victims_rescued
        self.steps = steps
        self.reason = reason
        self.on_restart = on_restart
        self.on_menu = on_menu

        btn_w, btn_h = 120, 38
        cx = self.rect.centerx
        bottom_y = self.rect.bottom - 54
        self.btn_restart = Button((cx - btn_w - 12, bottom_y, btn_w, btn_h), "Play Again", callback=on_restart, color=COLOR_ACCENT_GREEN)
        self.btn_menu = Button((cx + 12, bottom_y, btn_w, btn_h), "Main Menu", callback=on_menu, color=COLOR_ACCENT_BLUE)

    def handle_event(self, event):
        if self.btn_restart.handle_event(event):
            return True
        if self.btn_menu.handle_event(event):
            return True
        return False

    def draw(self, surface):
        overlay = pygame.Surface(surface.get_size(), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 175))
        surface.blit(overlay, (0, 0))

        pygame.draw.rect(surface, (26, 30, 42), self.rect, border_radius=12)
        border_col = COLOR_ACCENT_GREEN if self.is_win else COLOR_ACCENT_RED
        pygame.draw.rect(surface, border_col, self.rect, width=2, border_radius=12)

        cx = self.rect.centerx
        top = self.rect.top

        font_title = pygame.font.SysFont("segoeui,arial", 22, bold=True)
        title_str = "MISSION ACCOMPLISHED!" if self.is_win else "MISSION FAILED"
        title_col = COLOR_ACCENT_GREEN if self.is_win else COLOR_ACCENT_RED
        t_surf = font_title.render(title_str, True, title_col)
        surface.blit(t_surf, t_surf.get_rect(center=(cx, top + 36)))

        if self.is_win:
            stars = 3 if self.victims == 3 else (2 if self.victims == 2 else 1)
            star_y = top + 78
            for i in range(3):
                col = COLOR_ACCENT_YELLOW if i < stars else (65, 72, 85)
                sx = cx - 45 + i * 45
                self._draw_star(surface, sx, star_y, 16, col)
        else:
            font_reason = pygame.font.SysFont("segoeui,arial", 14, bold=True)
            r_surf = font_reason.render(f"Reason: {self.reason}", True, (241, 196, 15))
            surface.blit(r_surf, r_surf.get_rect(center=(cx, top + 78)))

        font_stat = pygame.font.SysFont("segoeui,arial", 14)
        stat1 = font_stat.render(f"Final Reward Score: {self.score:+.0f}", True, (255, 255, 255))
        stat2 = font_stat.render(f"Victims Rescued: {self.victims}/3", True, (255, 255, 255))
        stat3 = font_stat.render(f"Steps Taken: {self.steps}/40", True, (255, 255, 255))

        surface.blit(stat1, stat1.get_rect(center=(cx, top + 125)))
        surface.blit(stat2, stat2.get_rect(center=(cx, top + 152)))
        surface.blit(stat3, stat3.get_rect(center=(cx, top + 179)))

        self.btn_restart.draw(surface)
        self.btn_menu.draw(surface)

    def _draw_star(self, surface, cx, cy, radius, color):
        points = []
        for i in range(10):
            r = radius if i % 2 == 0 else radius * 0.45
            angle = i * (math.pi / 5.0) - (math.pi / 2.0)
            points.append((cx + int(math.cos(angle) * r), cy + int(math.sin(angle) * r)))
        pygame.draw.polygon(surface, color, points)
