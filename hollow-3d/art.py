"""
HOLLOW - procedural art.

Every texture, sprite and the jump-scare face are painted at start-up
with pygame primitives and numpy noise.  No image files are used.
"""

import math
import random

import numpy as np
import pygame

from config import (TEX, N_WALLS, W_CONCRETE, W_TILES, W_METAL, W_BRICK,
                    W_LOCKER, W_ELEV_OFF, W_ELEV_ON, W_BLOOD, W_WRITING,
                    W_PIPES, WALL_WORDS)


# ==================================================================
# helpers
# ==================================================================

def new_surface(w, h, alpha=False):
    return pygame.Surface((w, h), pygame.SRCALPHA if alpha else 0, 32)


def surf_to_rgb(surface):
    return pygame.surfarray.array3d(surface).astype(np.float32)


def rgb_to_surf(arr):
    s = new_surface(arr.shape[0], arr.shape[1])
    pygame.surfarray.blit_array(s, np.clip(arr, 0, 255).astype(np.uint8))
    return s


def value_noise(w, h, cells, rng):
    """Smooth, tileable value noise in [0, 1], shape (w, h)."""
    grid = rng.integers(0, 256, (cells, cells))
    tiled = np.tile(grid, (3, 3))
    small = new_surface(cells * 3, cells * 3)
    pygame.surfarray.blit_array(
        small, np.stack([tiled, tiled, tiled], -1).astype(np.uint8))
    big = pygame.transform.smoothscale(small, (w * 3, h * 3))
    arr = pygame.surfarray.array3d(big)[w:2 * w, h:2 * h, 0]
    return arr.astype(np.float32) / 255.0


def fbm(w, h, rng, octaves=((4, 0.5), (8, 0.25), (16, 0.15), (32, 0.1))):
    total = np.zeros((w, h), np.float32)
    weight = 0.0
    for cells, amp in octaves:
        total += value_noise(w, h, cells, rng) * amp
        weight += amp
    total /= weight
    total -= total.min()
    total /= max(1e-6, total.max())
    return total


def gray(base, tint=(1.0, 1.0, 1.0)):
    return np.stack([base * tint[0], base * tint[1], base * tint[2]], -1)


def grime(rgb, start=0.6, strength=0.35):
    h = rgb.shape[1]
    ramp = np.clip((np.arange(h) / h - start) / (1 - start), 0, 1)
    rgb *= (1 - ramp * strength)[None, :, None]
    return rgb


def streaks(rgb, rng, count, color=(0.75, 0.72, 0.68)):
    w, h = rgb.shape[:2]
    for _ in range(count):
        x0 = rng.integers(0, w)
        width = rng.integers(2, 7)
        length = rng.integers(h // 3, h)
        fade = np.linspace(1.0, 0.0, length)
        for dx in range(width):
            x = (x0 + dx) % w
            k = 1 - (1 - np.array(color)[None, :]) * fade[:, None] * \
                (1 - abs(dx - width / 2) / width)
            rgb[x, :length] *= k
    return rgb


def cracks(surface, rng, count, color=(30, 28, 26)):
    w, h = surface.get_size()
    for _ in range(count):
        x, y = rng.integers(0, w), rng.integers(0, h)
        for _ in range(rng.integers(6, 16)):
            nx = x + rng.integers(-4, 5)
            ny = y + rng.integers(-1, 5)
            pygame.draw.line(surface, color, (x, y), (nx, ny), 1)
            x, y = nx, ny


# ==================================================================
# wall textures
# ==================================================================

def tex_concrete(rng):
    n = fbm(TEX, TEX, rng)
    fine = value_noise(TEX, TEX, 32, rng)
    rgb = gray(62 + n * 60 + fine * 18, (1.0, 0.98, 0.92))
    rgb = streaks(rgb, rng, 4)
    rgb = grime(rgb, 0.55, 0.4)
    s = rgb_to_surf(rgb)
    cracks(s, rng, 3)
    return surf_to_rgb(s)


def tex_tiles(rng):
    n = fbm(TEX, TEX, rng)
    rgb = gray(150 + n * 40, (1.0, 1.0, 0.9))
    for tx in range(4):
        for ty in range(4):
            k = rng.uniform(0.75, 1.05)
            rgb[tx * 16:(tx + 1) * 16, ty * 16:(ty + 1) * 16] *= k
    for i in range(0, TEX, 16):
        rgb[i:i + 1, :] = (64, 64, 56)
        rgb[:, i:i + 1] = (64, 64, 56)
    rgb = streaks(rgb, rng, 3, (0.8, 0.6, 0.45))
    rgb = grime(rgb, 0.45, 0.55)
    s = rgb_to_surf(rgb)
    cracks(s, rng, 4, (55, 50, 45))
    return surf_to_rgb(s)


def tex_metal(rng):
    n = fbm(TEX, TEX, rng)
    rgb = gray(66 + n * 40, (0.95, 1.0, 1.05))
    rust = fbm(TEX, TEX, rng)
    mask = np.clip((rust - 0.55) * 4, 0, 1)[..., None]
    rust_col = np.stack([110 + n * 40, 55 + n * 20, 28 + n * 10], -1)
    rgb = rgb * (1 - mask) + rust_col * mask
    for i in (0, 32):
        rgb[i:i + 2, :] *= 0.45
        rgb[:, i:i + 2] *= 0.45
        rgb[i + 2:i + 3, :] *= 1.35
        rgb[:, i + 2:i + 3] *= 1.35
    s = rgb_to_surf(rgb)
    for cx in (5, 27, 37, 59):
        for cy in (5, 27, 37, 59):
            pygame.draw.circle(s, (130, 130, 135), (cx, cy), 1)
    return grime(surf_to_rgb(s), 0.6, 0.3)


def tex_brick(rng):
    n = fbm(TEX, TEX, rng)
    rgb = np.zeros((TEX, TEX, 3), np.float32)
    rgb[:] = (52, 48, 44)
    for row in range(8):
        offset = 8 if row % 2 else 0
        for col in range(-1, 4):
            x0 = col * 16 + offset
            r = rng.uniform(70, 105)
            color = np.array([r, r * 0.45, r * 0.36])
            xa, xb = max(0, x0 + 1), min(TEX, x0 + 15)
            if xa < xb:
                rgb[xa:xb, row * 8 + 1:row * 8 + 7] = color
    rgb *= (0.75 + 0.4 * n)[..., None]
    return grime(rgb, 0.5, 0.45)


def tex_locker(rng):
    n = fbm(TEX, TEX, rng)
    rgb = gray(80 + n * 22, (0.8, 1.0, 0.9))
    s = rgb_to_surf(rgb)
    for x0 in (2, 34):
        pygame.draw.rect(s, (40, 52, 46), (x0, 2, 28, 60), 1)
        for y in range(8, 22, 3):
            pygame.draw.line(s, (20, 26, 24), (x0 + 6, y), (x0 + 22, y), 1)
        pygame.draw.rect(s, (150, 155, 150), (x0 + 22, 34, 3, 8))
        pygame.draw.rect(s, (190, 185, 160), (x0 + 9, 26, 10, 5))
        pygame.draw.line(s, (40, 40, 40), (x0 + 11, 28), (x0 + 17, 28), 1)
        dent = (x0 + rng.integers(4, 24), rng.integers(30, 58))
        pygame.draw.circle(s, (52, 66, 58), dent, rng.integers(2, 5))
    pygame.draw.line(s, (20, 24, 22), (32, 0), (32, 63), 2)
    return grime(surf_to_rgb(s), 0.65, 0.3)


def tex_elevator(rng, on):
    rgb = np.zeros((TEX, TEX, 3), np.float32)
    streak = value_noise(TEX, TEX, 32, rng)
    base = 105 + 30 * np.linspace(0, 1, TEX)[None, :] * 0 + streak * 25
    rgb[:] = gray(base, (0.95, 0.98, 1.0))
    s = rgb_to_surf(rgb)
    pygame.draw.rect(s, (40, 42, 46), (0, 0, TEX, TEX), 4)
    pygame.draw.line(s, (25, 25, 28), (31, 6), (31, 63), 2)
    pygame.draw.rect(s, (30, 30, 34), (22, 6, 20, 8))
    light = (60, 230, 90) if on else (220, 30, 30)
    pygame.draw.rect(s, light, (28, 8, 8, 4))
    if on:
        pygame.draw.polygon(s, (60, 230, 90), [(26, 18), (38, 18), (32, 24)])
    rgb = surf_to_rgb(s)
    em = np.zeros((TEX, TEX), np.float32)
    em[28:36, 8:12] = 3.0
    if on:
        em[26:39, 18:25] = 2.0
    return rgb, em


def tex_blood(rng):
    base = rgb_to_surf(tex_concrete(rng))
    over = new_surface(TEX, TEX, True)
    for _ in range(rng.integers(2, 4)):
        x, y = rng.integers(4, 60), rng.integers(10, 50)
        pygame.draw.ellipse(over, (95, 8, 8, 200),
                            (x - 10, y - 4, rng.integers(12, 26),
                             rng.integers(6, 12)))
        for _ in range(rng.integers(2, 5)):
            dx = x + rng.integers(-8, 8)
            pygame.draw.line(over, (80, 5, 5, 220), (dx, y),
                             (dx, y + rng.integers(8, 30)), 1)
    # hand print
    hx, hy = rng.integers(12, 50), rng.integers(10, 30)
    pygame.draw.ellipse(over, (110, 10, 10, 230), (hx - 5, hy, 10, 11))
    for i in range(5):
        a = -2.4 + i * 0.4
        pygame.draw.line(over, (110, 10, 10, 230), (hx, hy + 2),
                         (hx + math.cos(a) * 11, hy + 2 + math.sin(a) * 11), 2)
    base.blit(over, (0, 0))
    return surf_to_rgb(base)


def tex_writing(rng, font):
    base = rgb_to_surf(tex_concrete(rng))
    word = WALL_WORDS[rng.integers(0, len(WALL_WORDS))]
    img = font.render(word, True, (120, 12, 10))
    scale = min(58 / img.get_width(), 26 / img.get_height(), 2.0)
    img = pygame.transform.smoothscale(
        img, (max(1, int(img.get_width() * scale)),
              max(1, int(img.get_height() * scale))))
    img = pygame.transform.rotate(img, float(rng.uniform(-12, 12)))
    base.blit(img, img.get_rect(center=(32, rng.integers(22, 40))))
    for _ in range(4):
        x = rng.integers(10, 54)
        pygame.draw.line(base, (90, 10, 8), (x, 34), (x, 34 + rng.integers(6, 22)))
    return surf_to_rgb(base)


def tex_pipes(rng):
    base = rgb_to_surf(tex_concrete(rng) * 0.85)
    for x0, w in ((10, 10), (36, 7), (50, 9)):
        for dx in range(w):
            k = math.cos((dx / (w - 1) - 0.5) * math.pi) * 0.75 + 0.25
            col = (int(110 * k), int(78 * k), int(56 * k))
            pygame.draw.line(base, col, (x0 + dx, 0), (x0 + dx, 63))
        for y in (12, 46):
            pygame.draw.rect(base, (40, 36, 34), (x0 - 1, y, w + 2, 4))
    return grime(surf_to_rgb(base), 0.6, 0.35)


# ==================================================================
# floors & ceilings
# ==================================================================

def tex_floor_concrete(rng):
    n = fbm(TEX, TEX, rng)
    stains = fbm(TEX, TEX, rng)
    rgb = gray(48 + n * 38, (1.0, 0.97, 0.9))
    rgb *= (1 - np.clip((stains - 0.6) * 2, 0, 0.6))[..., None]
    s = rgb_to_surf(rgb)
    cracks(s, rng, 3, (22, 20, 18))
    return surf_to_rgb(s)


def tex_floor_tiles(rng):
    n = fbm(TEX, TEX, rng)
    rgb = np.zeros((TEX, TEX, 3), np.float32)
    for tx in range(4):
        for ty in range(4):
            c = (92, 98, 88) if (tx + ty) % 2 == 0 else (52, 56, 50)
            rgb[tx * 16:(tx + 1) * 16, ty * 16:(ty + 1) * 16] = c
    rgb *= (0.7 + 0.5 * n)[..., None]
    rgb[::16, :] *= 0.5
    rgb[:, ::16] *= 0.5
    return rgb


def tex_floor_grate(rng):
    n = fbm(TEX, TEX, rng)
    rgb = np.zeros((TEX, TEX, 3), np.float32)
    rgb[:] = (8, 8, 9)
    bars = np.zeros((TEX, TEX), bool)
    for i in range(0, TEX, 8):
        bars[i:i + 3, :] = True
        bars[:, i:i + 3] = True
    metal = gray(58 + n * 40, (0.95, 0.95, 1.0))
    rgb[bars] = metal[bars]
    return rgb


def tex_ceil_panels(rng):
    n = fbm(TEX, TEX, rng)
    speck = value_noise(TEX, TEX, 32, rng)
    rgb = gray(88 + n * 20 + speck * 14, (1.0, 0.98, 0.9))
    stain = fbm(TEX, TEX, rng)
    m = np.clip((stain - 0.6) * 3, 0, 0.7)[..., None]
    rgb = rgb * (1 - m) + np.array([70, 52, 30]) * m
    rgb[::32, :] = (40, 40, 38)
    rgb[:, ::32] = (40, 40, 38)
    if rng.random() < 0.4:
        rgb[33:63, 33:63] = (6, 6, 6)
    return rgb


def tex_ceil_concrete(rng):
    return tex_floor_concrete(rng) * 0.8


# ==================================================================
# sprites
# ==================================================================

class SpriteArt:
    """RGBA sprite converted to numpy arrays for the renderer."""

    def __init__(self, surface, height, emissive=None, lift=0.0):
        self.tw, self.th = surface.get_size()
        self.rgb = pygame.surfarray.array3d(surface).astype(np.float32)
        self.alpha = pygame.surfarray.array_alpha(surface) > 110
        self.em = emissive
        self.height = height
        self.aspect = self.tw / self.th
        self.lift = lift


def emissive_from_color(surface, color, strength, tol=12):
    rgb = pygame.surfarray.array3d(surface).astype(np.int32)
    diff = np.abs(rgb - np.array(color)[None, None, :]).sum(-1)
    em = np.where(diff <= tol, strength, 0.0).astype(np.float32)
    return em


def draw_hollow(frame):
    w, h = 48, 112
    s = new_surface(w, h, True)
    skin = (176, 170, 162)
    dark = (96, 90, 86)
    swing = [-1, 1, 0][frame]
    # legs
    for side in (-1, 1):
        hip = (24 + side * 4, 62)
        knee = (24 + side * 6 + swing * side * 4, 86)
        foot = (24 + side * 5 + swing * side * 7, 109)
        pygame.draw.line(s, dark, hip, knee, 5)
        pygame.draw.line(s, dark, knee, foot, 4)
        pygame.draw.line(s, skin, hip, knee, 3)
        pygame.draw.line(s, skin, knee, foot, 2)
    # torso
    pygame.draw.ellipse(s, dark, (14, 26, 20, 42))
    pygame.draw.ellipse(s, skin, (16, 27, 16, 39))
    for y in range(34, 56, 5):
        pygame.draw.line(s, dark, (18, y), (30, y + 1), 1)
    # arms (long, hanging past the knees)
    reach = frame == 2
    for side in (-1, 1):
        sh = (24 + side * 9, 32)
        if reach:
            el = (24 + side * 14, 44)
            hand = (24 + side * 8, 30)
        else:
            el = (24 + side * 13 - swing * side * 2, 62)
            hand = (24 + side * 12 + swing * side * 3, 96)
        pygame.draw.line(s, dark, sh, el, 4)
        pygame.draw.line(s, dark, el, hand, 4)
        pygame.draw.line(s, skin, sh, el, 2)
        pygame.draw.line(s, skin, el, hand, 2)
        for f in (-2, 0, 2):
            pygame.draw.line(s, (60, 56, 52), hand,
                             (hand[0] + f + side, hand[1] + 7), 1)
    # head (tilted forward)
    pygame.draw.ellipse(s, dark, (15, 3, 18, 26))
    pygame.draw.ellipse(s, skin, (16, 4, 16, 23))
    pygame.draw.ellipse(s, (0, 0, 0), (17, 10, 6, 8))
    pygame.draw.ellipse(s, (0, 0, 0), (25, 10, 6, 8))
    pygame.draw.rect(s, (255, 255, 255), (19, 13, 2, 2))
    pygame.draw.rect(s, (255, 255, 255), (27, 13, 2, 2))
    pygame.draw.ellipse(s, (8, 0, 0), (20, 18, 8, 9 if frame != 2 else 11))
    for x in range(21, 28, 2):
        pygame.draw.line(s, (200, 190, 150), (x, 19), (x, 21), 1)
    em = emissive_from_color(s, (255, 255, 255), 3.0, 0)
    return s, em


def draw_crawler(frame):
    w, h = 72, 34
    s = new_surface(w, h, True)
    flesh = (104, 80, 78)
    dark = (44, 30, 30)
    for i in range(4):
        for side in (-1, 1):
            base = (36 + side * 8, 20)
            phase = (i + frame) % 2
            knee = (36 + side * (16 + i * 4), 6 + phase * 4)
            foot = (36 + side * (24 + i * 3), 32)
            pygame.draw.line(s, dark, base, knee, 2)
            pygame.draw.line(s, dark, knee, foot, 2)
    pygame.draw.ellipse(s, dark, (18, 14, 36, 16))
    pygame.draw.ellipse(s, flesh, (20, 15, 32, 13))
    pygame.draw.circle(s, (20, 5, 5), (36, 23), 6)
    for a in range(0, 360, 45):
        r = math.radians(a)
        pygame.draw.line(s, (210, 200, 170), (36 + math.cos(r) * 6,
                                               23 + math.sin(r) * 6),
                         (36 + math.cos(r) * 3, 23 + math.sin(r) * 3), 1)
    return s, None


def draw_watcher(pose):
    w, h = 40, 98
    s = new_surface(w, h, True)
    body = (178, 174, 164)
    seam = (100, 96, 90)
    pygame.draw.ellipse(s, body, (13, 2, 14, 18))
    pygame.draw.ellipse(s, (0, 0, 0), (15, 8, 4, 4))
    pygame.draw.ellipse(s, (0, 0, 0), (21, 8, 4, 4))
    pygame.draw.line(s, seam, (20, 3), (17, 14), 1)
    pygame.draw.rect(s, body, (17, 19, 6, 4))
    pygame.draw.polygon(s, body, [(10, 23), (30, 23), (27, 54), (13, 54)])
    pygame.draw.line(s, seam, (20, 24), (20, 52), 1)
    if pose == 0:
        arms = [((10, 25), (6, 52)), ((30, 25), (34, 52))]
    else:
        arms = [((10, 25), (2, 12)), ((30, 25), (37, 40))]
    for a, b in arms:
        pygame.draw.line(s, body, a, b, 4)
        pygame.draw.circle(s, seam, b, 2)
    pygame.draw.rect(s, body, (13, 54, 6, 42))
    pygame.draw.rect(s, body, (21, 54, 6, 42))
    pygame.draw.line(s, seam, (13, 75), (19, 75), 1)
    pygame.draw.line(s, seam, (21, 75), (27, 75), 1)
    # shade the right half and add grime so it reads as a solid figure
    arr = pygame.surfarray.pixels3d(s)
    alpha = pygame.surfarray.pixels_alpha(s)
    for x in range(w):
        k = 0.95 - 0.35 * max(0.0, (x - 18) / 22)
        arr[x, :, :] = (arr[x, :, :] * k).astype(np.uint8)
    rng = np.random.default_rng(11 + pose)
    grime_mask = (rng.random((w, h)) < 0.08) & (alpha > 0)
    arr[grime_mask] = (arr[grime_mask] * 0.7).astype(np.uint8)
    del arr, alpha
    return s, None


def draw_shadow():
    w, h = 40, 98
    s = new_surface(w, h, True)
    col = (6, 6, 8, 235)
    pygame.draw.ellipse(s, col, (12, 2, 16, 20))
    pygame.draw.polygon(s, col, [(6, 22), (34, 22), (38, 96), (2, 96)])
    pygame.draw.rect(s, (255, 30, 30, 255), (15, 10, 3, 2))
    pygame.draw.rect(s, (255, 30, 30, 255), (22, 10, 3, 2))
    em = emissive_from_color(s, (255, 30, 30), 3.0, 0)
    return s, em


def draw_items():
    items = {}

    s = new_surface(16, 28, True)
    pygame.draw.rect(s, (150, 150, 155), (3, 0, 10, 5))
    pygame.draw.rect(s, (150, 150, 155), (3, 23, 10, 5))
    pygame.draw.rect(s, (255, 140, 40), (4, 5, 8, 18))
    pygame.draw.rect(s, (255, 230, 150), (7, 6, 2, 16))
    em = emissive_from_color(s, (255, 140, 40), 1.6, 0) + \
        emissive_from_color(s, (255, 230, 150), 2.5, 0)
    items["fuse"] = SpriteArt(s, 0.20, em, lift=0.12)

    s = new_surface(20, 12, True)
    pygame.draw.rect(s, (30, 30, 34), (0, 2, 17, 9))
    pygame.draw.rect(s, (190, 120, 40), (6, 2, 4, 9))
    pygame.draw.rect(s, (160, 160, 160), (17, 4, 3, 5))
    items["battery"] = SpriteArt(s, 0.09)

    s = new_surface(20, 14, True)
    pygame.draw.rect(s, (215, 208, 180), (0, 0, 20, 14))
    for y in range(3, 13, 3):
        pygame.draw.line(s, (90, 80, 70), (2, y), (17, y))
    items["note"] = SpriteArt(s, 0.07)

    s = new_surface(24, 8, True)
    pygame.draw.rect(s, (200, 30, 30), (0, 1, 20, 6))
    pygame.draw.rect(s, (60, 60, 60), (20, 1, 4, 6))
    items["flare"] = SpriteArt(s, 0.07)

    s = new_surface(14, 18, True)
    pygame.draw.rect(s, (235, 235, 235), (2, 0, 10, 5))
    pygame.draw.rect(s, (230, 120, 30), (1, 5, 12, 13))
    pygame.draw.rect(s, (245, 240, 220), (3, 9, 8, 5))
    items["pills"] = SpriteArt(s, 0.12)

    s = new_surface(18, 22, True)
    pygame.draw.circle(s, (120, 80, 45), (9, 13), 8)
    pygame.draw.circle(s, (190, 120, 255), (9, 13), 4, 1)
    pygame.draw.line(s, (190, 120, 255), (9, 7), (9, 19), 1)
    pygame.draw.line(s, (80, 60, 40), (9, 0), (9, 5), 1)
    em = emissive_from_color(s, (190, 120, 255), 1.5, 0)
    items["talisman"] = SpriteArt(s, 0.16, em, lift=0.12)

    s = new_surface(10, 10, True)
    pygame.draw.circle(s, (255, 60, 40), (5, 5), 5)
    pygame.draw.circle(s, (255, 220, 180), (5, 5), 2)
    em = np.full((10, 10), 3.0, np.float32)
    items["flare_lit"] = SpriteArt(s, 0.09, em)

    s = new_surface(28, 36, True)
    pygame.draw.rect(s, (90, 52, 30), (2, 2, 24, 33))
    for y in (6, 18, 30):
        pygame.draw.rect(s, (60, 36, 22), (2, y, 24, 3))
    pygame.draw.ellipse(s, (70, 44, 28), (2, 0, 24, 6))
    items["barrel"] = SpriteArt(s, 0.48)

    s = new_surface(28, 32, True)
    pygame.draw.rect(s, (70, 72, 78), (4, 14, 20, 4))
    pygame.draw.rect(s, (70, 72, 78), (4, 0, 3, 18))
    for x in (4, 21):
        pygame.draw.line(s, (60, 60, 66), (x + 1, 18), (x + 1, 31), 2)
    items["chair"] = SpriteArt(s, 0.45)

    s = new_surface(48, 18, True)
    pygame.draw.ellipse(s, (16, 16, 18), (0, 4, 48, 14))
    pygame.draw.line(s, (90, 90, 90), (6, 9), (42, 9), 1)
    items["bodybag"] = SpriteArt(s, 0.16)
    return items


def jagged(cx, cy, rx, ry, points, rough, rng):
    pts = []
    for i in range(points):
        a = i / points * math.tau
        k = 1 + rng.uniform(-rough, rough)
        pts.append((cx + math.cos(a) * rx * k, cy + math.sin(a) * ry * k))
    return pts


def draw_jumpscare_face(variant):
    rng = random.Random(77 + variant)
    w, h = 600, 760
    s = new_surface(w, h, True)

    # gaunt skull-like head, shaded from a dark rim to a sickly centre
    steps = 26
    for i in range(steps):
        k = i / steps
        col = lerp3((28, 30, 26), (178, 180, 162), k ** 0.7)
        rx = 280 * (1 - k * 0.55)
        ry = 370 * (1 - k * 0.5)
        pygame.draw.ellipse(s, col, (300 - rx, 370 - ry - k * 30, rx * 2,
                                     ry * 2))
    # sunken cheeks
    for cx in (150, 450):
        pygame.draw.ellipse(s, (82, 84, 72), (cx - 70, 360, 140, 200))

    # veins
    for _ in range(26):
        x, y = rng.randint(90, 510), rng.randint(60, 700)
        for _ in range(rng.randint(5, 12)):
            nx = x + rng.randint(-16, 16)
            ny = y + rng.randint(-14, 16)
            pygame.draw.line(s, (60, 70, 80), (x, y), (nx, ny), 2)
            x, y = nx, ny

    # uneven hollow eye sockets
    eyes = [(185, 255, 95, 120), (420, 240 + (25 if variant else 0), 80, 105)]
    for cx, cy, rx, ry in eyes:
        pygame.draw.polygon(s, (40, 36, 34), jagged(cx, cy, rx + 22, ry + 22,
                                                    28, 0.12, rng))
        pygame.draw.polygon(s, (0, 0, 0), jagged(cx, cy, rx, ry, 28, 0.15,
                                                 rng))
        pygame.draw.circle(s, (120, 0, 0), (cx + 4, cy + 6), 16)
        pygame.draw.circle(s, (255, 250, 240), (cx + 4, cy + 6), 6)
        # black tears
        for _ in range(3):
            tx = cx + rng.randint(-rx // 2, rx // 2)
            ty = cy + ry - 10
            length = rng.randint(80, 260)
            pygame.draw.line(s, (8, 6, 6), (tx, ty), (tx + rng.randint(-8, 8),
                                                      ty + length), 7)
            pygame.draw.circle(s, (8, 6, 6), (tx, ty + length), 6)

    # torn, stretched mouth
    mh = 290 if variant else 230
    mouth = jagged(300, 545, 150, mh / 2, 40, 0.18, rng)
    pygame.draw.polygon(s, (70, 8, 8), [(x, y) for x, y in
                                        jagged(300, 545, 170, mh / 2 + 22, 40,
                                               0.12, rng)])
    pygame.draw.polygon(s, (0, 0, 0), mouth)
    # needle teeth, uneven and broken
    for i in range(30):
        a = i / 30 * math.tau + rng.uniform(-0.05, 0.05)
        rx, ry = 150, mh / 2
        bx = 300 + math.cos(a) * rx * 0.97
        by = 545 + math.sin(a) * ry * 0.97
        length = rng.uniform(0.25, 0.55)
        tx = 300 + math.cos(a) * rx * (1 - length)
        ty = 545 + math.sin(a) * ry * (1 - length)
        width = rng.uniform(4, 9)
        side = (-math.sin(a) * width, math.cos(a) * width)
        col = rng.choice([(205, 195, 150), (170, 160, 120), (225, 215, 180)])
        pygame.draw.polygon(s, col, [(bx + side[0], by + side[1]),
                                     (bx - side[0], by - side[1]), (tx, ty)])
    for _ in range(5):
        x = rng.randint(200, 400)
        y = 545 + mh / 2 - 10
        pygame.draw.line(s, (110, 0, 0), (x, y), (x, y + rng.randint(40, 140)),
                         6)

    # skin grain
    for _ in range(1800):
        x, y = rng.randint(40, 560), rng.randint(20, 740)
        if s.get_at((x, y))[3] > 0:
            v = rng.randint(-40, 30)
            c = s.get_at((x, y))
            s.set_at((x, y), (max(0, min(255, c[0] + v)),
                              max(0, min(255, c[1] + v)),
                              max(0, min(255, c[2] + v)), c[3]))
    return s


def lerp3(a, b, t):
    return (int(a[0] + (b[0] - a[0]) * t), int(a[1] + (b[1] - a[1]) * t),
            int(a[2] + (b[2] - a[2]) * t))


# ==================================================================
# bundle
# ==================================================================

class Art:

    def __init__(self, seed=99):
        rng = np.random.default_rng(seed)
        random.seed(seed)
        font = pygame.font.SysFont("impact,arial black,arial", 22, bold=True)

        self.walls = np.zeros((N_WALLS, TEX, TEX, 3), np.float32)
        self.wall_em = np.zeros((N_WALLS, TEX, TEX), np.float32)
        self.walls[W_CONCRETE] = tex_concrete(rng)
        self.walls[W_TILES] = tex_tiles(rng)
        self.walls[W_METAL] = tex_metal(rng)
        self.walls[W_BRICK] = tex_brick(rng)
        self.walls[W_LOCKER] = tex_locker(rng)
        rgb, em = tex_elevator(rng, False)
        self.walls[W_ELEV_OFF] = rgb
        self.wall_em[W_ELEV_OFF] = em
        rgb, em = tex_elevator(rng, True)
        self.walls[W_ELEV_ON] = rgb
        self.wall_em[W_ELEV_ON] = em
        self.walls[W_BLOOD] = tex_blood(rng)
        self.walls[W_WRITING] = tex_writing(rng, font)
        self.walls[W_PIPES] = tex_pipes(rng)

        self.floors = np.stack([tex_floor_concrete(rng), tex_floor_tiles(rng),
                                tex_floor_grate(rng)])
        self.ceils = np.stack([tex_ceil_panels(rng), tex_ceil_concrete(rng)])

        self.hollow = []
        for f in range(3):
            s, em = draw_hollow(f)
            self.hollow.append(SpriteArt(s, 0.96, em))
        self.crawler = [SpriteArt(draw_crawler(f)[0], 0.30) for f in range(2)]
        self.watcher = [SpriteArt(draw_watcher(p)[0], 0.86) for p in range(2)]
        s, em = draw_shadow()
        self.shadow = SpriteArt(s, 0.86, em)
        self.items = draw_items()
        self.faces = [draw_jumpscare_face(v) for v in range(2)]
