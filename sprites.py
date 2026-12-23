"""
sprites.py - Professional Procedural Graphic Engine & Particle System

Draws all visual assets procedurally in code using sub-pixel anti-aliasing
(pygame.gfxdraw), radial gradient lighting, soft particle physics,
and smooth interpolation animations.

Aesthetic:
- High-tech disaster search-and-rescue command theme
- Anti-aliased quadcopter drone with rotating rotors, navigation LEDs, heading cone
- Procedural multi-layered flame physics with radial heat glow & sparks
- Pulsating emergency beacons for victims and safe exit landing pad
- Stone masonry blast barriers
- Collision recoil and slip alerts
"""

import math
import random
import time
import pygame
import pygame.gfxdraw

# Professional High-Contrast Dark Theme Palette
COLOR_BG_DARK = (16, 18, 24)
COLOR_GRID_BG = (24, 28, 38)
COLOR_PANEL_BG = (22, 26, 36)
COLOR_CARD_BG = (28, 34, 48)
COLOR_PANEL_BORDER = (46, 56, 76)

COLOR_TILE_BASE = (32, 38, 52)
COLOR_TILE_INNER = (26, 31, 42)
COLOR_TILE_BORDER = (48, 58, 78)

COLOR_WALL_BASE = (52, 60, 75)
COLOR_WALL_LIGHT = (75, 88, 108)
COLOR_WALL_DARK = (30, 36, 46)
COLOR_WALL_STRIPE = (241, 196, 15, 70)

COLOR_EXIT = (46, 204, 113)
COLOR_EXIT_LIGHT = (88, 214, 141)
COLOR_EXIT_DARK = (20, 90, 50)

COLOR_FIRE_RED = (231, 76, 60)
COLOR_FIRE_ORANGE = (230, 126, 34)
COLOR_FIRE_YELLOW = (241, 196, 15)
COLOR_FIRE_CORE = (255, 255, 220)

COLOR_VICTIM = (243, 156, 18)
COLOR_HALO = (52, 152, 219)
COLOR_AGENT_BODY = (41, 128, 185)
COLOR_AGENT_LIGHT = (52, 152, 219)
COLOR_AGENT_DARK = (21, 67, 96)
COLOR_TRAIL = (52, 152, 219)


def draw_aa_circle(surface, x, y, radius, color):
    """Draws an anti-aliased filled circle using pygame.gfxdraw."""
    ix, iy, ir = int(x), int(y), int(radius)
    if ir <= 0:
        return
    if len(color) == 4 and color[3] < 255:
        # Transparent surface needed for proper alpha gfxdraw blending
        s = pygame.Surface((ir * 2 + 4, ir * 2 + 4), pygame.SRCALPHA)
        pygame.gfxdraw.filled_circle(s, ir + 2, ir + 2, ir, color)
        pygame.gfxdraw.aacircle(s, ir + 2, ir + 2, ir, color)
        surface.blit(s, (ix - ir - 2, iy - ir - 2))
    else:
        rgb = (color[0], color[1], color[2])
        pygame.gfxdraw.filled_circle(surface, ix, iy, ir, rgb)
        pygame.gfxdraw.aacircle(surface, ix, iy, ir, rgb)


def draw_aa_polygon(surface, points, color):
    """Draws an anti-aliased filled polygon."""
    if len(points) < 3:
        return
    int_pts = [(int(p[0]), int(p[1])) for p in points]
    if len(color) == 4 and color[3] < 255:
        min_x = min(p[0] for p in int_pts)
        max_x = max(p[0] for p in int_pts)
        min_y = min(p[1] for p in int_pts)
        max_y = max(p[1] for p in int_pts)
        w = max(1, max_x - min_x + 4)
        h = max(1, max_y - min_y + 4)
        s = pygame.Surface((w, h), pygame.SRCALPHA)
        local_pts = [(p[0] - min_x + 2, p[1] - min_y + 2) for p in int_pts]
        pygame.gfxdraw.filled_polygon(s, local_pts, color)
        pygame.gfxdraw.aapolygon(s, local_pts, color)
        surface.blit(s, (min_x - 2, min_y - 2))
    else:
        rgb = (color[0], color[1], color[2])
        pygame.gfxdraw.filled_polygon(surface, int_pts, rgb)
        pygame.gfxdraw.aapolygon(surface, int_pts, rgb)


class Particle:
    """Individual animated particle for sparks, smoke, and confetti sparkles."""
    def __init__(self, x, y, vx, vy, color, size, lifetime, gravity=0.0, fade=True):
        self.x = x
        self.y = y
        self.vx = vx
        self.vy = vy
        self.color = color
        self.size = size
        self.initial_size = size
        self.lifetime = lifetime
        self.max_lifetime = lifetime
        self.gravity = gravity
        self.fade = fade
        self.alive = True

    def update(self, dt):
        self.lifetime -= dt
        if self.lifetime <= 0:
            self.alive = False
            return
        self.vy += self.gravity * dt
        self.x += self.vx * dt
        self.y += self.vy * dt
        if self.fade:
            progress = max(0.0, self.lifetime / self.max_lifetime)
            self.size = max(1.0, self.initial_size * progress)

    def draw(self, surface):
        if not self.alive:
            return
        progress = max(0.0, self.lifetime / self.max_lifetime)
        alpha = int(255 * progress) if self.fade else 255
        col = (self.color[0], self.color[1], self.color[2], min(255, max(0, alpha)))
        draw_aa_circle(surface, self.x, self.y, self.size, col)


class FloatingText:
    """Floating reward or alert indicator (+30, BUMP!, SLIP!)."""
    def __init__(self, text, x, y, color=(241, 196, 15), font_size=20, lifetime=1.2, vy=-40.0):
        self.text = text
        self.x = x
        self.y = y
        self.color = color
        self.lifetime = lifetime
        self.max_lifetime = lifetime
        self.vy = vy
        self.font = pygame.font.SysFont("segoeui,arial", font_size, bold=True)
        self.alive = True

    def update(self, dt):
        self.lifetime -= dt
        if self.lifetime <= 0:
            self.alive = False
            return
        self.y += self.vy * dt

    def draw(self, surface):
        if not self.alive:
            return
        progress = max(0.0, self.lifetime / self.max_lifetime)
        alpha = int(255 * min(1.0, progress * 1.5))
        # Drop shadow
        shadow_surf = self.font.render(self.text, True, (0, 0, 0))
        shadow_surf.set_alpha(alpha // 2)
        surface.blit(shadow_surf, (int(self.x + 2), int(self.y + 2)))
        # Text
        text_surf = self.font.render(self.text, True, self.color)
        text_surf.set_alpha(alpha)
        surface.blit(text_surf, (int(self.x), int(self.y)))


class ParticleManager:
    """Manages all particle effects, spark showers, smoke puffs, and floating text."""
    def __init__(self):
        self.particles = []
        self.floating_texts = []

    def add_spark(self, x, y):
        vx = random.uniform(-18, 18)
        vy = random.uniform(-55, -20)
        color = random.choice([COLOR_FIRE_YELLOW, COLOR_FIRE_ORANGE, COLOR_FIRE_CORE])
        size = random.uniform(1.8, 3.5)
        life = random.uniform(0.5, 1.1)
        self.particles.append(Particle(x, y, vx, vy, color, size, life, gravity=-12))

    def add_smoke(self, x, y):
        vx = random.uniform(-10, 10)
        vy = random.uniform(-30, -14)
        color = (130, 138, 150)
        size = random.uniform(3.5, 7.0)
        life = random.uniform(0.8, 1.5)
        self.particles.append(Particle(x, y, vx, vy, color, size, life, gravity=-6))

    def add_sparkle_burst(self, x, y, count=25):
        for _ in range(count):
            angle = random.uniform(0, 2 * math.pi)
            speed = random.uniform(30, 110)
            vx = math.cos(angle) * speed
            vy = math.sin(angle) * speed
            color = random.choice([COLOR_FIRE_YELLOW, (52, 152, 219), (46, 204, 113), (255, 255, 255)])
            size = random.uniform(2.0, 4.5)
            life = random.uniform(0.4, 1.0)
            self.particles.append(Particle(x, y, vx, vy, color, size, life, gravity=60))

    def add_floating_text(self, text, x, y, color=(241, 196, 15), font_size=20):
        self.floating_texts.append(FloatingText(text, x, y, color=color, font_size=font_size))

    def update(self, dt):
        for p in self.particles:
            p.update(dt)
        self.particles = [p for p in self.particles if p.alive]

        for ft in self.floating_texts:
            ft.update(dt)
        self.floating_texts = [ft for ft in self.floating_texts if ft.alive]

    def draw(self, surface):
        for p in self.particles:
            p.draw(surface)
        for ft in self.floating_texts:
            ft.draw(surface)


particle_system = ParticleManager()


def draw_ground_tile(surface, rect):
    """Draws a high-resolution dark slate concrete ground tile with beveled inner border."""
    # Outer plate
    pygame.draw.rect(surface, COLOR_TILE_BASE, rect)
    # Inner inset plate
    inner_rect = rect.inflate(-4, -4)
    pygame.draw.rect(surface, COLOR_TILE_INNER, inner_rect, border_radius=4)
    # Bevel lines
    pygame.draw.line(surface, COLOR_TILE_BORDER, (rect.left, rect.top), (rect.right - 1, rect.top), 1)
    pygame.draw.line(surface, COLOR_TILE_BORDER, (rect.left, rect.top), (rect.left, rect.bottom - 1), 1)
    # Subtle corner crosshair rivets
    for cx, cy in [(rect.left + 5, rect.top + 5), (rect.right - 6, rect.top + 5),
                   (rect.left + 5, rect.bottom - 6), (rect.right - 6, rect.bottom - 6)]:
        pygame.draw.circle(surface, (50, 60, 80), (cx, cy), 1)


def draw_wall_tile(surface, rect):
    """Draws a heavy reinforced blast-barrier stone block with beveled masonry pattern."""
    pygame.draw.rect(surface, COLOR_WALL_BASE, rect, border_radius=4)
    # Highlights
    pygame.draw.line(surface, COLOR_WALL_LIGHT, (rect.left + 1, rect.top + 1), (rect.right - 2, rect.top + 1), 2)
    pygame.draw.line(surface, COLOR_WALL_LIGHT, (rect.left + 1, rect.top + 1), (rect.left + 1, rect.bottom - 2), 2)
    pygame.draw.line(surface, COLOR_WALL_DARK, (rect.left + 1, rect.bottom - 2), (rect.right - 2, rect.bottom - 2), 2)
    pygame.draw.line(surface, COLOR_WALL_DARK, (rect.right - 2, rect.top + 1), (rect.right - 2, rect.bottom - 2), 2)

    # Masonry mortar grid
    mid_y = rect.top + rect.height // 2
    pygame.draw.line(surface, COLOR_WALL_DARK, (rect.left + 6, mid_y), (rect.right - 6, mid_y), 2)
    q1_x = rect.left + rect.width // 4
    q3_x = rect.left + (3 * rect.width) // 4
    pygame.draw.line(surface, COLOR_WALL_DARK, (q1_x, rect.top + 4), (q1_x, mid_y), 2)
    pygame.draw.line(surface, COLOR_WALL_DARK, (q3_x, mid_y), (q3_x, rect.bottom - 4), 2)

    # Steel rebar rivets
    for rx, ry in [(rect.left + 7, mid_y - 8), (rect.right - 8, mid_y - 8),
                   (rect.left + 7, mid_y + 8), (rect.right - 8, mid_y + 8)]:
        pygame.draw.circle(surface, (70, 80, 95), (rx, ry), 2)


def draw_exit_tile(surface, rect, cur_time):
    """Draws an emerald safe-zone helipad with animated pulsing beacon rings."""
    # Base dark landing zone
    pygame.draw.rect(surface, (18, 52, 34), rect, border_radius=4)

    cx, cy = rect.centerx, rect.centery
    w, h = rect.width, rect.height

    # Concentric pulsing beacon rings
    pulse = (math.sin(cur_time * 3.5) + 1.0) / 2.0
    r_outer = int(w * 0.44 + pulse * 6)
    r_inner = int(w * 0.32)

    draw_aa_circle(surface, cx, cy, r_outer, (46, 204, 113, int(35 + pulse * 45)))
    draw_aa_circle(surface, cx, cy, r_inner, (46, 204, 113, int(85 + pulse * 65)))

    # Perimeter runway target brackets
    col = COLOR_EXIT_LIGHT
    bl = int(w * 0.22)
    # Top-Left
    pygame.draw.line(surface, col, (rect.left + 6, rect.top + 6), (rect.left + 6 + bl, rect.top + 6), 2)
    pygame.draw.line(surface, col, (rect.left + 6, rect.top + 6), (rect.left + 6, rect.top + 6 + bl), 2)
    # Bottom-Right
    pygame.draw.line(surface, col, (rect.right - 6, rect.bottom - 6), (rect.right - 6 - bl, rect.bottom - 6), 2)
    pygame.draw.line(surface, col, (rect.right - 6, rect.bottom - 6), (rect.right - 6, rect.bottom - 6 - bl), 2)

    # EXIT Badge & Chevrons
    font = pygame.font.SysFont("segoeui,arial", 13, bold=True)
    text = font.render("EXIT", True, (255, 255, 255))
    surface.blit(text, text.get_rect(center=(cx, cy)))


def draw_fire_tile(surface, rect, cur_time, p_mgr=None):
    """Draws an animated fire cell with multi-layered flickering flames and spark showers."""
    # Burned ground
    pygame.draw.rect(surface, (42, 20, 20), rect, border_radius=4)

    cx, cy = rect.centerx, rect.centery
    w, h = rect.width, rect.height

    # Spawn sparks and smoke occasionally
    if p_mgr and random.random() < 0.45:
        p_mgr.add_spark(cx + random.uniform(-w * 0.35, w * 0.35), cy + random.uniform(-h * 0.1, h * 0.35))
    if p_mgr and random.random() < 0.25:
        p_mgr.add_smoke(cx + random.uniform(-w * 0.25, w * 0.25), cy + random.uniform(-h * 0.2, h * 0.2))

    # Soft radial heat glow aura
    glow_pulse = 0.5 + 0.5 * math.sin(cur_time * 6.5)
    r_glow = int(w * 0.46)
    draw_aa_circle(surface, cx, cy, r_glow, (231, 76, 60, int(55 + glow_pulse * 45)))

    # Procedural multi-tongue flame geometry
    t = cur_time * 9.0
    f1 = math.sin(t) * (w * 0.08)
    f2 = math.cos(t * 1.3) * (w * 0.08)
    f3 = math.sin(t * 1.8) * (w * 0.06)

    # 1. Outer Crimson Flame
    pts_red = [
        (cx - w * 0.38, cy + h * 0.38),
        (cx - w * 0.28 + f1, cy - h * 0.12),
        (cx - w * 0.12, cy + h * 0.1),
        (cx + f2, cy - h * 0.44),
        (cx + w * 0.16, cy + h * 0.06),
        (cx + w * 0.32 + f1, cy - h * 0.16),
        (cx + w * 0.38, cy + h * 0.38)
    ]
    draw_aa_polygon(surface, pts_red, COLOR_FIRE_RED)

    # 2. Middle Orange Flame
    pts_orange = [
        (cx - w * 0.28, cy + h * 0.38),
        (cx - w * 0.18 + f3, cy - h * 0.06),
        (cx + f3, cy - h * 0.32),
        (cx + w * 0.20 + f2, cy - h * 0.06),
        (cx + w * 0.28, cy + h * 0.38)
    ]
    draw_aa_polygon(surface, pts_orange, COLOR_FIRE_ORANGE)

    # 3. Core Yellow Heat Tongue
    pts_yellow = [
        (cx - w * 0.16, cy + h * 0.38),
        (cx, cy - h * 0.20 + math.sin(t * 2.3) * (w * 0.05)),
        (cx + w * 0.16, cy + h * 0.38)
    ]
    draw_aa_polygon(surface, pts_yellow, COLOR_FIRE_YELLOW)


def draw_victim(surface, rect, cur_time, victim_id=1, rescued=False):
    """Draws an emergency civilian victim with an anti-aliased pulsating rescue beacon."""
    cx, cy = rect.centerx, rect.centery
    w, h = rect.width, rect.height

    if rescued:
        # Subtle cleared beacon ring
        draw_aa_circle(surface, cx, cy, int(w * 0.22), (46, 204, 113, 60))
        font = pygame.font.SysFont("segoeui,arial", 11, bold=True)
        txt = font.render(f"V{victim_id}", True, (46, 204, 113))
        surface.blit(txt, txt.get_rect(center=(cx, cy)))
        return

    # Pulsing Emergency Beacon (Cyan/Blue Rings)
    pulse = (math.sin(cur_time * 4.2 + victim_id) + 1.0) / 2.0
    r_halo = int(w * 0.34 + pulse * 7)
    draw_aa_circle(surface, cx, cy, r_halo, (52, 152, 219, int(45 + pulse * 55)))
    draw_aa_circle(surface, cx, cy, int(w * 0.27), (52, 152, 219, int(110 + pulse * 70)))

    # Civilian Silhouette (Head + Shoulders)
    body_col = COLOR_VICTIM
    head_y = cy - int(h * 0.12)
    head_r = int(w * 0.11)
    draw_aa_circle(surface, cx, head_y, head_r, body_col)

    # Torso
    torso_rect = pygame.Rect(cx - int(w * 0.15), cy - int(h * 0.01), int(w * 0.30), int(h * 0.26))
    pygame.draw.rect(surface, body_col, torso_rect, border_radius=int(w * 0.08))

    # Badge Label
    font = pygame.font.SysFont("segoeui,arial", 11, bold=True)
    label = font.render(f"V{victim_id}", True, (255, 255, 255))
    surface.blit(label, label.get_rect(center=(cx, cy + int(h * 0.33))))


def draw_agent(surface, center_x, center_y, tile_size, direction=0, rotor_angle=0.0,
               trail=None, is_bumping=False, bump_offset=(0, 0)):
    """
    Draws the high-resolution rescue robot/helicopter drone:
    - Glowing forward navigation heading cone
    - Quadcopter chassis arms with spinning anti-aliased rotor blades
    - Metallic cockpit dome with specular reflections
    - Fading motion trail
    - Wall bump collision recoil
    """
    cx = int(center_x + bump_offset[0])
    cy = int(center_y + bump_offset[1])
    r = int(tile_size * 0.32)

    # 1. Fading Path Motion Trail
    if trail and len(trail) > 1:
        n = len(trail)
        for i in range(n - 1):
            alpha = int(160 * ((i + 1) / n))
            width = max(1, int(4 * ((i + 1) / n)))
            col = (COLOR_TRAIL[0], COLOR_TRAIL[1], COLOR_TRAIL[2], alpha)
            p1 = (int(trail[i][0]), int(trail[i][1]))
            p2 = (int(trail[i + 1][0]), int(trail[i + 1][1]))
            pygame.draw.line(surface, col, p1, p2, width)

    # 2. Glowing Forward Heading Cone
    heading_vectors = {
        0: (0, -r * 1.45),  # UP
        1: (0, r * 1.45),   # DOWN
        2: (-r * 1.45, 0),  # LEFT
        3: (r * 1.45, 0)    # RIGHT
    }
    dx, dy = heading_vectors.get(direction, (0, -r * 1.45))
    tip = (cx + int(dx), cy + int(dy))
    ortho_x, ortho_y = -dy * 0.38, dx * 0.38
    p_left = (cx + int(dx * 0.55 + ortho_x), cy + int(dy * 0.55 + ortho_y))
    p_right = (cx + int(dx * 0.55 - ortho_x), cy + int(dy * 0.55 - ortho_y))
    draw_aa_polygon(surface, [tip, p_left, (cx, cy), p_right], (241, 196, 15))

    # 3. Quadcopter Structural Arms & Spinning Rotors
    arm_len = int(r * 1.10)
    for angle_deg in [45, 135, 225, 315]:
        rad = math.radians(angle_deg)
        ax = cx + int(math.cos(rad) * arm_len)
        ay = cy + int(math.sin(rad) * arm_len)
        pygame.draw.line(surface, (60, 68, 80), (cx, cy), (ax, ay), 3)

        # Motor nacelle pod
        draw_aa_circle(surface, ax, ay, 4, (45, 52, 65))

        # Spinning rotor disc lines
        b_len = int(r * 0.38)
        b_rad = rotor_angle + rad
        rx1 = ax + int(math.cos(b_rad) * b_len)
        ry1 = ay + int(math.sin(b_rad) * b_len)
        rx2 = ax - int(math.cos(b_rad) * b_len)
        ry2 = ay - int(math.sin(b_rad) * b_len)
        pygame.draw.line(surface, (220, 230, 245), (rx1, ry1), (rx2, ry2), 2)

    # 4. Main Metallic Drone Body
    draw_aa_circle(surface, cx, cy, r, COLOR_AGENT_BODY)
    draw_aa_circle(surface, cx, cy, int(r * 0.85), COLOR_AGENT_LIGHT)

    # 5. Cockpit Glass Dome
    cockpit_r = int(r * 0.52)
    draw_aa_circle(surface, cx, cy - 1, cockpit_r, (180, 225, 250))
    draw_aa_circle(surface, cx - int(cockpit_r * 0.3), cy - int(cockpit_r * 0.3), int(cockpit_r * 0.25), (255, 255, 255))


def draw_slip_badge(surface, x, y, alpha=255):
    """Draws a bright animated 'SLIP!' warning badge above the agent during stochastic slip."""
    s = pygame.Surface((84, 26), pygame.SRCALPHA)
    rect = s.get_rect()
    pygame.draw.rect(s, (230, 126, 34, min(255, alpha)), rect, border_radius=6)
    pygame.draw.rect(s, (255, 255, 255, min(255, alpha)), rect, width=1, border_radius=6)

    font = pygame.font.SysFont("segoeui,arial", 12, bold=True)
    txt = font.render("SLIP!", True, (255, 255, 255))
    txt.set_alpha(alpha)
    s.blit(txt, txt.get_rect(center=rect.center))

    surface.blit(s, (int(x - 42), int(y - 42)))
