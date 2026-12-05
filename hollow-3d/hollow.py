"""
HOLLOW
======
A first-person 3D survival horror game that never ends.

You are the night-shift technician of a facility that keeps going down.
On every sublevel, find the fuses, power the freight elevator and
descend - while something listens for your footsteps in the dark.

    Python 3.8+ | pygame 2 | numpy | keyboard only | fully offline
    Run:  python hollow.py        (best with headphones, lights off)
"""

import os
import sys
import math
import random
import json

try:
    import numpy as np  # noqa: F401
except ImportError:
    print("HOLLOW needs numpy:   pip install numpy")
    sys.exit(1)

import pygame

if sys.platform == "win32":
    # without this, Windows display scaling stretches (and blurs) the game
    import ctypes
    ctypes.windll.user32.SetProcessDPIAware()

pygame.mixer.pre_init(44100, -16, 2, 1024)
pygame.init()

from config import (WIDTH, HEIGHT, RW, RH, FPS, TITLE, PLANE, WALK_SPEED,
                    SPRINT_SPEED, CROUCH_SPEED, TURN_SPEED, PLAYER_R,
                    CAM_STAND, CAM_CROUCH, NOISE_WALK, NOISE_RUN, NOISE_TORCH,
                    NOISE_PICKUP, NOISE_LOCKER, NOISE_GASP, NOISE_FLARE,
                    NOISE_ELEVATOR, W_LOCKER, W_ELEV_OFF, W_ELEV_ON,
                    UI, FULLSCREEN)

# SCALED letterboxes the 1920x1200 picture on screens of any other size
screen = pygame.display.set_mode(
    (WIDTH, HEIGHT),
    pygame.SCALED | (pygame.FULLSCREEN if FULLSCREEN else 0))
pygame.mouse.set_visible(False)
pygame.display.set_caption(TITLE)
clock = pygame.time.Clock()

from art import Art                                     # noqa: E402
from render import Renderer, View, SpriteInstance       # noqa: E402
from audio import AudioEngine                           # noqa: E402
from world import Level, Flare                          # noqa: E402
from monsters import Hollow, Crawler, Watcher           # noqa: E402

SAVE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "hollow_save.json")


def font(names, size, bold=False):
    return pygame.font.SysFont(names, size * UI, bold=bold)


F_TITLE = font("impact,arial black,arial", 110)
F_BIG = font("impact,arial black,arial", 52)
F_MED = font("consolas,courier new", 26, True)
F_TXT = font("consolas,courier new", 18)
F_TXT_B = font("consolas,courier new", 18, True)
F_SMALL = font("consolas,courier new", 14)
F_NOTE = font("courier new,consolas", 19, True)

WHITE = (235, 232, 222)
GREY = (140, 140, 135)
DIM = (80, 80, 78)
RED = (200, 30, 25)
BLOOD = (140, 10, 10)
AMBER = (255, 160, 50)
GREEN = (90, 220, 110)
CYAN = (110, 210, 230)
PURPLE = (180, 120, 255)

LEVEL_TINTS = [(0.70, 0.85, 0.80), (0.75, 0.80, 0.95), (0.95, 0.85, 0.70),
               (0.85, 0.70, 0.70), (0.70, 0.90, 0.70)]

INTRO = [
    "NIGHT SHIFT. FACILITY MAINTENANCE.",
    "The freight elevator jammed between floors.",
    "When the doors opened, the stairs were gone.",
    "There is only down.",
    "Find the fuses. Power the elevator. Do not let it hear you.",
]


def S(v):
    """Layout units (960 x 600) to screen pixels."""
    return int(v * UI)


def draw_text(surface, text, fnt, color, x, y, center=False, alpha=255,
              shadow=True, right=False):
    img = fnt.render(str(text), True, color)
    rect = img.get_rect()
    if center:
        rect.center = (int(x), int(y))
    elif right:
        rect.topright = (int(x), int(y))
    else:
        rect.topleft = (int(x), int(y))
    if shadow:
        sh = fnt.render(str(text), True, (0, 0, 0))
        if alpha < 255:
            sh.set_alpha(alpha)
        surface.blit(sh, rect.move(S(2), S(2)))
    if alpha < 255:
        img.set_alpha(alpha)
    surface.blit(img, rect)
    return rect


def wrap_lines(text, fnt, width):
    words = text.split()
    lines, line = [], ""
    for w in words:
        test = (line + " " + w).strip()
        if fnt.size(test)[0] > width and line:
            lines.append(line)
            line = w
        else:
            line = test
    if line:
        lines.append(line)
    return lines


def load_save():
    try:
        with open(SAVE_FILE) as f:
            data = json.load(f)
            if isinstance(data, dict):
                return data
    except (OSError, ValueError):
        pass
    return {}


def write_save(data):
    try:
        with open(SAVE_FILE, "w") as f:
            json.dump(data, f)
    except OSError:
        pass


# ==================================================================
# PLAYER
# ==================================================================

class Player:

    def __init__(self):
        self.x = 1.5
        self.y = 1.5
        self.angle = 0.0
        self.stamina = 100.0
        self.exhausted = False
        self.sprinting = False
        self.battery = 100.0
        self.flash_on = True
        self.crouch_toggle = False
        self.crouching = False
        self.cam_h = CAM_STAND
        self.bob = 0.0
        self.bob_amp = 0.0
        self.step_acc = 0.0
        self.step_side = 1
        self.sanity = 100.0
        self.flares = 0
        self.talismans = 0
        self.fuses = 0
        self.hiding = None
        self.breath = 100.0
        self.holding = False
        self.breath_lock = 0.0
        self.turn_left = 0.0
        self.turn_cd = 0.0
        self.flicker = 1.0
        self.moved = 0.0

    @property
    def dx(self):
        return math.cos(self.angle)

    @property
    def dy(self):
        return math.sin(self.angle)


# ==================================================================
# GAME
# ==================================================================

class Game:

    def __init__(self):
        self.loading(0.0, "Painting the walls...")
        self.art = Art()
        self.renderer = Renderer(self.art)
        self.audio = AudioEngine()
        self.audio.build(lambda p: self.loading(0.3 + p * 4.0,
                                                "Recording the dark..."))
        self.audio.start_background()

        save = load_save()
        self.best_score = int(save.get("best_score", 0))
        self.best_depth = int(save.get("best_depth", 0))

        self.view = View()
        self.time = 0.0
        self.state = "menu"
        self.state_t = 0.0
        self.fade = 1.0
        self.messages = []
        self.show_map = False
        self.note_text = None
        self.note_item = None
        self.scan = self.make_scanlines()
        self.slits = self.make_slits()
        self.jump_canvas = pygame.Surface((WIDTH // UI, HEIGHT // UI)).convert()
        self.static_noise = [self.make_static() for _ in range(4)]
        self.jump_face = 0
        self.killer = None
        self.new_record = False
        self.flash_range = 8.0
        self.flash_white = 0.0
        self.fear = 0.0
        self.heart_pulse = 0.0
        self.sprite_of = {}
        self.fuses_total = 0
        self.notes_read = 0
        self.total_time = 0.0
        self.level_time = 0.0
        self.descend_bonus = 0
        self.elevator_t = 0.0
        self.menu_level = Level(1, seed=4242)
        self.player = Player()
        self.depth = 1
        self.level = self.menu_level
        self.monsters = []
        self.flares = []
        self.shadows = []
        self.score = 0
        self.audio.set_loop("menu", 0.75)

    # ------------------------------------------------------------
    # setup helpers
    # ------------------------------------------------------------

    def loading(self, progress, text):
        screen.fill((4, 4, 6))
        draw_text(screen, "HOLLOW", F_BIG, (120, 20, 18), WIDTH // 2,
                  HEIGHT // 2 - S(60), True)
        draw_text(screen, text, F_TXT, GREY, WIDTH // 2, HEIGHT // 2, True)
        pygame.draw.rect(screen, (40, 40, 40), (WIDTH // 2 - S(160),
                                                HEIGHT // 2 + S(30),
                                                S(320), S(6)))
        pygame.draw.rect(screen, (150, 20, 18),
                         (WIDTH // 2 - S(160), HEIGHT // 2 + S(30),
                          S(320 * min(1.0, progress)), S(6)))
        draw_text(screen, "Best experienced with headphones, in the dark.",
                  F_SMALL, DIM, WIDTH // 2, HEIGHT - S(40), True)
        pygame.display.flip()
        pygame.event.pump()

    def make_scanlines(self):
        line = pygame.Surface((WIDTH, S(1))).convert()
        line.fill((200, 200, 200))
        return [(line, (0, y), None, pygame.BLEND_RGB_MULT)
                for y in range(0, HEIGHT, S(3))]

    def make_slits(self):
        s = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
        s.fill((6, 6, 7, 255))
        top = HEIGHT // 2 - S(95)
        for i in range(6):
            y = top + i * S(34)
            pygame.draw.rect(s, (0, 0, 0, 0),
                             (WIDTH // 2 - S(250), y, S(500), S(17)),
                             border_radius=S(3))
            pygame.draw.rect(s, (30, 34, 32, 255),
                             (WIDTH // 2 - S(254), y - S(3), S(508), S(23)),
                             S(3), border_radius=S(4))
        return s

    def make_static(self):
        size = (WIDTH // S(4), HEIGHT // S(4))
        s = pygame.Surface(size)
        arr = np.random.randint(0, 255, size)
        pygame.surfarray.blit_array(s, np.stack([arr, arr, arr], -1)
                                    .astype(np.uint8))
        return pygame.transform.scale(s, self.jump_canvas.get_size())

    def message(self, text, color=WHITE, life=3.0):
        self.messages.append([text, color, life, life])
        if len(self.messages) > 3:
            self.messages.pop(0)

    # ------------------------------------------------------------
    # game flow
    # ------------------------------------------------------------

    def new_game(self):
        self.player = Player()
        self.depth = 1
        self.score = 0
        self.fuses_total = 0
        self.notes_read = 0
        self.total_time = 0.0
        self.new_record = False
        self.killer = None
        self.state = "intro"
        self.state_t = 0.0
        self.audio.set_loop("menu", 0.0)
        self.audio.set_loop("hum", 0.5)

    def load_level(self, depth):
        self.depth = depth
        self.level = Level(depth, seed=random.randrange(1 << 30))
        lv = self.level
        p = self.player
        p.x, p.y = lv.start
        p.angle = lv.start_angle
        p.fuses = 0
        p.hiding = None
        p.stamina = 100.0
        p.exhausted = False
        p.sanity = min(100.0, p.sanity + 25)
        p.breath = 100.0
        p.battery = max(p.battery, 35.0)
        if depth > 1 and p.battery < 60:
            p.battery += 15
        p.flash_on = p.battery > 0

        self.monsters = []
        grace = max(5.0, 13.0 - depth)
        spawns = [("hollow", 1)]
        if depth >= 3:
            spawns.append(("crawler", 3))
        if depth >= 5:
            spawns.append(("watcher", 5))
        if depth >= 8:
            spawns.append(("hollow", 8))
        if depth >= 11:
            spawns.append(("crawler", 11))
        if depth >= 14:
            spawns.append(("watcher", 14))
        for i, (kind, _) in enumerate(spawns):
            cx, cy = lv.far_cell(*lv.start_cell, fraction=0.6)
            x, y = cx + 0.5, cy + 0.5
            g = grace + i * 6
            if kind == "hollow":
                self.monsters.append(Hollow(x, y, depth, g))
            elif kind == "crawler":
                self.monsters.append(Crawler(x, y, depth, g + 4))
            else:
                self.monsters.append(Watcher(x, y, depth, g + 10))

        self.sprite_of = {}
        self.flares = []
        self.shadows = []
        self.level_time = 0.0
        self.elevator_t = 0.0
        self.amb_t = random.uniform(3, 6)
        self.heart_t = 0.0
        self.chase_hold = 0.0
        self.sanity_t = 20.0
        self.shadow_t = random.uniform(8, 14)
        self.note_text = None
        self.note_item = None
        self.show_map = False
        self.state = "play"
        self.fade = 1.0
        self.message(f"SUBLEVEL -{depth}", (190, 30, 25), 3.5)
        self.message(f"Find {lv.fuses_needed} fuses. Power the elevator.",
                     GREY, 4.0)
        self.audio.set_loop("hum", 0.0)
        self.audio.set_loop("drone", 0.55)

    def caught(self, monster):
        if self.state != "play":
            return
        p = self.player
        if p.talismans > 0:
            p.talismans -= 1
            monster.state = "banished"
            monster.timer = 9.0
            cx, cy = self.level.far_cell(int(p.x), int(p.y), 0.7)
            monster.x, monster.y = cx + 0.5, cy + 0.5
            self.audio.play("banish", 1.0)
            self.audio.play("scream", 0.6)
            p.sanity = max(0.0, p.sanity - 20)
            self.flash_white = 1.0
            self.message("THE TALISMAN SHATTERS", PURPLE, 3.0)
            if p.hiding is not None:
                self.leave_locker()
            return
        self.killer = monster
        self.state = "jumpscare"
        self.state_t = 0.0
        self.jump_face = random.randint(0, 1)
        self.audio.silence(instant=True)
        self.audio.play("jumpscare", 1.0)

    def game_over(self):
        self.state = "gameover"
        self.state_t = 0.0
        self.total_time += self.level_time
        self.score += int(self.level_time)
        record = False
        if self.score > self.best_score:
            self.best_score = self.score
            record = True
        if self.depth > self.best_depth:
            self.best_depth = self.depth
        self.new_record = record
        write_save({"best_score": self.best_score,
                    "best_depth": self.best_depth})
        self.audio.set_loop("gameover", 0.8)

    def descend(self):
        self.state = "descend"
        self.state_t = 0.0
        bonus = 1000 * self.depth + max(0, int(300 - self.level_time)) * 5
        self.score += bonus
        self.descend_bonus = bonus
        self.total_time += self.level_time
        self.audio.silence()
        self.audio.set_loop("hum", 0.75)
        self.audio.play("doors", 0.9)

    # ------------------------------------------------------------
    # world helpers used by monsters
    # ------------------------------------------------------------

    def light_at(self, x, y):
        total = 0.0
        for lamp in self.level.lamps:
            d = math.hypot(lamp.x - x, lamp.y - y)
            if d < 2.4:
                total += lamp.level * (1 - d / 2.4)
        for f in self.flares:
            d = math.hypot(f.x - x, f.y - y)
            if d < 3.4:
                total += 1 - d / 3.4
        return total

    def player_lit(self):
        p = self.player
        return (p.flash_on and p.battery > 0) or \
            self.light_at(p.x, p.y) > 0.45

    def torch_on(self, monster):
        p = self.player
        inst = self.sprite_of.get(monster)
        if not p.flash_on or inst is None or not inst.drawn:
            return False
        return abs(inst.scr_x - RW / 2) < RW * 0.3 and \
            inst.depth < self.flash_range * 1.4

    def make_noise(self, x, y, radius):
        if radius <= 0:
            return
        for m in self.monsters:
            m.hear(self, x, y, radius)

    def emit(self, monster, name, base):
        p = self.player
        occluded = not self.level.los(p.x, p.y, monster.x, monster.y)
        ref = 3.5 if name != "growl" else 5.0
        self.audio.play_at(name, p, monster.x, monster.y, base, occluded,
                           ref=ref, max_dist=34)

    def on_awaken(self, monster):
        p = self.player
        vol, pan, _ = self.audio.spatial(p.x, p.y, p.angle, monster.x,
                                         monster.y, 12.0)
        self.audio.play("howl", max(0.35, vol), pan, muffled=True)
        self.message("Something is awake.", (150, 40, 35), 3.0)

    def monster_alert(self, monster):
        p = self.player
        vol, pan, _ = self.audio.spatial(p.x, p.y, p.angle, monster.x,
                                         monster.y, 6.0)
        self.audio.play("scream", max(0.55, vol), pan)
        self.chase_hold = 5.0
        p.sanity = max(0.0, p.sanity - 8)

    # ------------------------------------------------------------
    # input
    # ------------------------------------------------------------

    def read_keys(self):
        k = pygame.key.get_pressed()
        return {
            "fwd": k[pygame.K_w] or k[pygame.K_UP],
            "back": k[pygame.K_s] or k[pygame.K_DOWN],
            "left": k[pygame.K_a] or k[pygame.K_LEFT],
            "right": k[pygame.K_d] or k[pygame.K_RIGHT],
            "strafe": k[pygame.K_LALT] or k[pygame.K_RALT],
            "sprint": k[pygame.K_LSHIFT] or k[pygame.K_RSHIFT],
            "crouch": k[pygame.K_LCTRL] or k[pygame.K_RCTRL],
            "breath": k[pygame.K_SPACE],
        }

    def handle_event(self, event):
        if event.type != pygame.KEYDOWN:
            return
        key = event.key
        if key == pygame.K_F11:
            pygame.display.toggle_fullscreen()
            return
        if self.state == "menu":
            if key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_SPACE):
                if self.audio.ready:
                    self.new_game()
            elif key == pygame.K_ESCAPE:
                self.quit()
        elif self.state == "intro":
            if key in (pygame.K_RETURN, pygame.K_SPACE, pygame.K_ESCAPE,
                       pygame.K_e):
                self.load_level(1)
        elif self.state == "play":
            p = self.player
            if key in (pygame.K_ESCAPE, pygame.K_p):
                self.state = "pause"
                self.audio.pause()
            elif key in (pygame.K_e, pygame.K_RETURN):
                self.interact()
            elif key == pygame.K_f:
                self.toggle_flashlight()
            elif key == pygame.K_g:
                self.throw_flare()
            elif key == pygame.K_c:
                p.crouch_toggle = not p.crouch_toggle
            elif key in (pygame.K_TAB, pygame.K_m):
                self.show_map = not self.show_map
                self.audio.play("paper", 0.4)
            elif key == pygame.K_SPACE and p.hiding is None and \
                    p.turn_cd <= 0:
                p.turn_left = math.pi
                p.turn_cd = 0.7
        elif self.state == "pause":
            if key in (pygame.K_ESCAPE, pygame.K_p, pygame.K_RETURN):
                self.state = "play"
                self.audio.unpause()
            elif key == pygame.K_q:
                self.audio.unpause()
                self.game_over()
        elif self.state == "gameover":
            if self.state_t > 1.5:
                if key in (pygame.K_r, pygame.K_RETURN):
                    self.audio.set_loop("gameover", 0.0)
                    self.new_game()
                elif key == pygame.K_ESCAPE:
                    self.audio.set_loop("gameover", 0.0)
                    self.audio.set_loop("menu", 0.75)
                    self.level = self.menu_level
                    self.monsters = []
                    self.state = "menu"

    def quit(self):
        pygame.quit()
        sys.exit()

    # ------------------------------------------------------------
    # actions
    # ------------------------------------------------------------

    def toggle_flashlight(self):
        p = self.player
        if p.hiding is not None:
            return
        if p.battery <= 0:
            self.audio.play("click", 0.6)
            self.message("The battery is dead.", GREY, 2.0)
            return
        p.flash_on = not p.flash_on
        self.audio.play("click", 0.7)
        self.make_noise(p.x, p.y, NOISE_TORCH)

    def throw_flare(self):
        p = self.player
        if p.flares <= 0 or p.hiding is not None:
            return
        p.flares -= 1
        x, y = p.x, p.y
        for _ in range(14):
            nx = x + p.dx * 0.2
            ny = y + p.dy * 0.2
            if self.level.is_solid(nx, ny):
                break
            x, y = nx, ny
        self.flares.append(Flare(x, y))
        self.audio.play("flare_ignite", 0.8)
        self.make_noise(x, y, NOISE_FLARE)

    def find_interaction(self):
        p = self.player
        if p.hiding is not None:
            return ("leave", None)
        best = None
        for item in self.level.items:
            if not item.alive:
                continue
            d = math.hypot(item.x - p.x, item.y - p.y)
            if d < 1.0:
                ang = math.atan2(item.y - p.y, item.x - p.x)
                diff = abs((ang - p.angle + math.pi) % (2 * math.pi) - math.pi)
                if diff < 1.1 or d < 0.4:
                    if best is None or d < best[0]:
                        best = (d, item)
        if best:
            return ("item", best[1])
        fx = p.x + p.dx * 0.75
        fy = p.y + p.dy * 0.75
        cx, cy = int(fx), int(fy)
        if self.level.is_solid(fx, fy):
            g = int(self.level.grid[cy, cx])
            if g == W_LOCKER:
                for lk in self.level.lockers:
                    if (lk.wx, lk.wy) == (cx, cy):
                        if (int(p.x), int(p.y)) != (lk.fx, lk.fy):
                            lk.fx, lk.fy = int(p.x), int(p.y)
                            lk.angle = math.atan2(lk.fy - lk.wy,
                                                  lk.fx - lk.wx)
                        return ("locker", lk)
            if (cx, cy) == self.level.elevator:
                return ("elevator", None)
        return None

    def prompt_text(self):
        target = self.find_interaction()
        if target is None:
            return None
        kind, obj = target
        p = self.player
        if kind == "leave":
            return "[E] Leave locker      hold [SPACE] Hold breath"
        if kind == "locker":
            return "[E] Hide in locker"
        if kind == "elevator":
            need = self.level.fuses_needed
            if p.fuses < need:
                return f"Elevator - no power  ({p.fuses}/{need} fuses)"
            if self.elevator_t > 0:
                return "The elevator is coming... stay close."
            return "[E] Call the elevator"
        names = {"fuse": "Take fuse", "battery": "Take battery",
                 "note": "Read note", "flare": "Take flare",
                 "pills": "Take pills", "talisman": "Take talisman"}
        return "[E] " + names.get(obj.kind, "Take")

    def interact(self):
        target = self.find_interaction()
        p = self.player
        if self.note_text is not None and (target is None or
                                           target[0] != "item"):
            self.note_text = None
            return
        if target is None:
            return
        kind, obj = target
        if kind == "leave":
            self.leave_locker()
        elif kind == "locker":
            self.enter_locker(obj)
        elif kind == "elevator":
            need = self.level.fuses_needed
            if p.fuses < need:
                self.audio.play("click", 0.5)
                self.message(f"No power. {need - p.fuses} fuse(s) missing.",
                             GREY, 2.5)
            elif self.elevator_t <= 0:
                self.elevator_t = 6.0
                self.audio.play("ding", 0.8)
                self.audio.set_loop("hum", 0.5)
                self.make_noise(p.x, p.y, NOISE_ELEVATOR)
                self.message("The elevator is coming. They heard it too.",
                             AMBER, 4.0)
        elif kind == "item":
            self.pickup(obj)

    def pickup(self, item):
        p = self.player
        item.alive = False
        self.make_noise(p.x, p.y, NOISE_PICKUP)
        if item.kind == "fuse":
            p.fuses += 1
            self.fuses_total += 1
            self.score += 150
            self.audio.play("fuse", 0.8)
            need = self.level.fuses_needed
            if p.fuses >= need:
                ex, ey = self.level.elevator
                self.level.grid[ey, ex] = W_ELEV_ON
                self.message("POWER RESTORED. Return to the elevator.",
                             GREEN, 4.5)
                self.audio.play("bang", 0.7)
            else:
                self.message(f"Fuse {p.fuses}/{need}", AMBER, 2.5)
        elif item.kind == "battery":
            p.battery = min(100.0, p.battery + 55)
            self.audio.play("battery", 0.8)
            self.message("Battery +55%", GREY, 2.0)
        elif item.kind == "note":
            self.note_text = item.note
            self.note_item = (item.x, item.y)
            self.notes_read += 1
            self.score += 50
            self.audio.play("paper", 0.8)
        elif item.kind == "flare":
            p.flares += 1
            self.audio.play("battery", 0.5)
            self.message("Flare  [G] to throw", (230, 80, 60), 3.0)
        elif item.kind == "pills":
            p.sanity = min(100.0, p.sanity + 45)
            self.audio.play("pills", 0.8)
            self.message("The shadows recede.", GREY, 2.5)
        elif item.kind == "talisman":
            p.talismans += 1
            self.audio.play("banish", 0.4)
            self.message("A talisman. It will save you once.", PURPLE, 3.5)

    def enter_locker(self, locker):
        p = self.player
        old = (p.x, p.y)
        p.hiding = locker
        p.x, p.y = locker.inside
        p.angle = locker.angle
        p.flash_on = False
        p.breath = max(p.breath, 60.0)
        self.audio.play("locker", 0.8)
        self.make_noise(old[0], old[1], NOISE_LOCKER)
        for m in self.monsters:
            if m.kind in ("hollow", "crawler") and m.state == "hunt" and \
                    m.dist_to(*old) < 11 and \
                    self.level.los(m.x, m.y, old[0], old[1]):
                m.state = "open_locker"
                m.locker = locker

    def leave_locker(self):
        p = self.player
        lk = p.hiding
        if lk is None:
            return
        p.hiding = None
        p.x, p.y = lk.front
        p.angle = lk.angle
        p.holding = False
        self.audio.play("locker", 0.8)
        self.make_noise(p.x, p.y, NOISE_LOCKER)

    # ------------------------------------------------------------
    # update
    # ------------------------------------------------------------

    def update(self, dt):
        if self.state == "pause":
            return
        self.time += dt
        self.state_t += dt
        self.fade = max(0.0, self.fade - dt * 0.8)
        self.flash_white = max(0.0, self.flash_white - dt * 2)
        for m in self.messages:
            m[2] -= dt
        self.messages = [m for m in self.messages if m[2] > 0]

        if self.state == "intro":
            if self.state_t > len(INTRO) * 2.6 + 1.5:
                self.load_level(1)
        elif self.state == "play":
            self.update_play(dt)
        elif self.state == "descend":
            if self.state_t > 5.5:
                self.load_level(self.depth + 1)
                self.audio.play("ding", 0.8)
                self.audio.play("doors", 0.7)
        elif self.state == "jumpscare":
            if self.state_t > 1.9:
                self.game_over()

        self.audio.update(dt)

    def update_play(self, dt):
        p = self.player
        lv = self.level
        keys = self.read_keys()
        self.level_time += dt

        if p.hiding is not None:
            self.update_hiding(dt, keys)
        else:
            self.update_movement(dt, keys)
        self.update_flashlight(dt)

        for m in self.monsters:
            m.update(self, dt)
            if self.state != "play":
                return

        # flares
        for f in self.flares:
            f.life -= dt
        self.flares = [f for f in self.flares if f.life > 0]

        # lamps
        for lamp in lv.lamps:
            if lamp.update(dt):
                d = math.hypot(lamp.x - p.x, lamp.y - p.y)
                if d < 7:
                    self.audio.play_at("buzz", p, lamp.x, lamp.y, 0.7,
                                       not lv.los(p.x, p.y, lamp.x, lamp.y))

        # explored cells
        cx, cy = int(p.x), int(p.y)
        lv.explored[max(0, cy - 1):cy + 2, max(0, cx - 1):cx + 2] = True
        lv.explored[self.renderer.hit_y, self.renderer.hit_x] = True

        # notes close when walking away
        if self.note_text is not None and self.note_item:
            if math.hypot(p.x - self.note_item[0], p.y - self.note_item[1]) > 2:
                self.note_text = None

        self.update_sanity(dt)
        self.update_shadows(dt)
        self.update_ambience(dt)
        self.update_dynamic_audio(dt)

        # elevator sequence
        if self.elevator_t > 0:
            self.elevator_t -= dt
            if self.elevator_t <= 0:
                sx, sy = lv.start
                if math.hypot(p.x - sx, p.y - sy) < 1.8 and p.hiding is None:
                    self.descend()
                else:
                    self.audio.play("doors", 0.6)
                    self.audio.set_loop("hum", 0.0)
                    self.message("The doors opened... and closed again.",
                                 GREY, 3.0)

        if p.sanity <= 0:
            self.sanity_t -= dt
            if self.sanity_t <= 0:
                self.sanity_t = 15.0
                for m in self.monsters:
                    if m.kind == "hollow":
                        m.hear(self, p.x, p.y, 999)
                self.message("It can smell your fear.", BLOOD, 2.5)

    def update_movement(self, dt, keys):
        p = self.player
        lv = self.level
        p.turn_cd -= dt

        turn = int(bool(keys["right"])) - int(bool(keys["left"]))
        strafe = 0
        if keys["strafe"]:
            strafe, turn = turn, 0
        if p.turn_left > 0:
            step = min(p.turn_left, 11.0 * dt)
            p.angle += step
            p.turn_left -= step
        p.angle += turn * TURN_SPEED * dt

        fwd = int(bool(keys["fwd"])) - int(bool(keys["back"]))
        p.crouching = p.crouch_toggle or bool(keys["crouch"])
        if p.exhausted and p.stamina > 35:
            p.exhausted = False
        p.sprinting = bool(keys["sprint"]) and fwd > 0 and not p.crouching \
            and not p.exhausted and p.stamina > 0

        if p.crouching:
            speed = CROUCH_SPEED
        elif p.sprinting:
            speed = SPRINT_SPEED
        else:
            speed = WALK_SPEED
        if fwd < 0:
            speed *= 0.6

        mx = p.dx * fwd * speed + (-p.dy) * strafe * speed * 0.8
        my = p.dy * fwd * speed + p.dx * strafe * speed * 0.8
        ox, oy = p.x, p.y
        nx = p.x + mx * dt
        if not self.blocked(nx, p.y):
            p.x = nx
        ny = p.y + my * dt
        if not self.blocked(p.x, ny):
            p.y = ny
        moved = math.hypot(p.x - ox, p.y - oy)
        p.moved = moved / max(dt, 1e-6)

        if p.sprinting and moved > 0:
            p.stamina = max(0.0, p.stamina - 20 * dt)
            if p.stamina <= 0:
                p.exhausted = True
        else:
            p.stamina = min(100.0, p.stamina + 13 * dt)

        target_h = CAM_CROUCH if p.crouching else CAM_STAND
        p.cam_h += (target_h - p.cam_h) * min(1.0, dt * 8)

        if moved > 0:
            p.bob += moved * (5.0 if p.sprinting else 4.2)
            p.bob_amp = min(1.0, p.bob_amp + dt * 4)
        else:
            p.bob_amp = max(0.0, p.bob_amp - dt * 4)

        p.step_acc += moved
        stride = 0.95 if p.sprinting else (0.55 if p.crouching else 0.75)
        if p.step_acc >= stride:
            p.step_acc = 0.0
            p.step_side = -p.step_side
            pan = 0.12 * p.step_side
            if p.crouching:
                self.audio.play("step", 0.12, pan)
            elif p.sprinting:
                self.audio.play("step_run", 0.75, pan)
                self.make_noise(p.x, p.y, NOISE_RUN)
            else:
                self.audio.play("step", 0.55, pan)
                self.make_noise(p.x, p.y, NOISE_WALK)

    def blocked(self, x, y):
        lv = self.level
        r = PLAYER_R
        return (lv.is_solid(x - r, y - r) or lv.is_solid(x + r, y - r) or
                lv.is_solid(x - r, y + r) or lv.is_solid(x + r, y + r))

    def update_hiding(self, dt, keys):
        p = self.player
        lk = p.hiding
        turn = int(bool(keys["right"])) - int(bool(keys["left"]))
        p.angle += turn * TURN_SPEED * 0.5 * dt
        diff = (p.angle - lk.angle + math.pi) % (2 * math.pi) - math.pi
        diff = max(-0.55, min(0.55, diff))
        p.angle = lk.angle + diff
        p.cam_h += (0.52 - p.cam_h) * min(1.0, dt * 6)
        p.bob_amp = max(0.0, p.bob_amp - dt * 4)
        p.stamina = min(100.0, p.stamina + 13 * dt)

        p.breath_lock -= dt
        if keys["breath"] and p.breath_lock <= 0 and p.breath > 0:
            p.holding = True
            p.breath -= 21 * dt
            if p.breath <= 0:
                p.breath = 0
                p.holding = False
                p.breath_lock = 2.0
                self.audio.play("gasp", 1.0)
                fx, fy = lk.front
                self.make_noise(fx, fy, NOISE_GASP)
                for m in self.monsters:
                    if m.kind in ("hollow", "crawler") and \
                            m.dist_to(fx, fy) < 4.0 and m.awake:
                        m.state = "open_locker"
                        m.locker = lk
        else:
            if p.holding:
                self.audio.play("gasp", 0.35)
            p.holding = False
            p.breath = min(100.0, p.breath + 28 * dt)

        fx, fy = lk.front
        for m in self.monsters:
            if m.kind not in ("hollow", "crawler") or not m.awake:
                continue
            if m.state == "open_locker":
                continue
            if m.dist_to(fx, fy) < 3.0 and not p.holding:
                m.sniff += dt
                if m.sniff > max(0.6, 1.3 - 0.03 * self.depth):
                    m.state = "open_locker"
                    m.locker = lk
            else:
                m.sniff = max(0.0, m.sniff - dt * 0.5)

    def update_flashlight(self, dt):
        p = self.player
        if p.flash_on and p.hiding is None:
            p.battery -= (1.3 + 0.08 * self.depth) * dt
            if p.battery <= 0:
                p.battery = 0.0
                p.flash_on = False
                self.audio.play("dead_battery", 0.8)
                self.message("The flashlight dies.", RED, 3.0)
        p.flicker = 1.0
        if p.flash_on and p.battery < 22:
            if random.random() < (22 - p.battery) / 22 * 0.25:
                p.flicker = random.choice([0.0, 0.15, 0.5])
                if random.random() < 0.05:
                    self.audio.play("buzz", 0.25)
        self.flash_range = 4.5 + 4.0 * min(1.0, p.battery / 60)

    def update_sanity(self, dt):
        p = self.player
        lit = self.player_lit()
        if not lit:
            p.sanity -= 0.9 * (1 + 0.04 * self.depth) * dt
        else:
            p.sanity += 0.3 * dt
        for m in self.monsters:
            inst = self.sprite_of.get(m)
            if inst is not None and inst.drawn and inst.pixels > 40:
                p.sanity -= 5.0 * dt
            if m.awake and m.dist_to(p.x, p.y) < 5:
                p.sanity -= 2.0 * dt
        p.sanity = max(0.0, min(100.0, p.sanity))

    def update_shadows(self, dt):
        p = self.player
        lv = self.level
        for s in self.shadows:
            s["life"] -= dt
            d = math.hypot(s["x"] - p.x, s["y"] - p.y)
            inst = s["inst"]
            if inst.drawn and abs(inst.scr_x - RW / 2) < 30:
                s["stare"] += dt
            if d < 2.6 or s["stare"] > 0.45 or s["life"] <= 0:
                s["life"] = -1
                if d < 9:
                    self.audio.play("static", 0.5)
                    self.audio.play("whisper", 0.6, random.uniform(-0.6, 0.6))
        self.shadows = [s for s in self.shadows if s["life"] > 0]

        if p.sanity < 40 and p.hiding is None:
            self.shadow_t -= dt * (1.0 + (40 - p.sanity) / 20)
            if self.shadow_t <= 0:
                self.shadow_t = random.uniform(6, 14)
                for _ in range(10):
                    a = p.angle + random.uniform(-0.55, 0.55)
                    d = random.uniform(4.5, 8.5)
                    x = p.x + math.cos(a) * d
                    y = p.y + math.sin(a) * d
                    if not lv.is_solid(x, y) and lv.los(p.x, p.y, x, y):
                        self.shadows.append({
                            "x": x, "y": y, "life": 3.0, "stare": 0.0,
                            "inst": SpriteInstance(x, y, self.art.shadow)})
                        break

    def update_ambience(self, dt):
        p = self.player
        self.amb_t -= dt
        if self.amb_t > 0:
            return
        self.amb_t = random.uniform(4.0, 10.0) / (1 + self.depth * 0.04)
        options = [("bang", 3), ("creak", 3), ("drip", 3), ("slam", 1.5),
                   ("radio", 1), ("musicbox", 1), ("howl", 0.4)]
        if p.sanity < 60:
            options.append(("whisper", 3 + (60 - p.sanity) / 10))
        if p.sanity < 45:
            options.append(("fakestep", 2.5))
        hollows = [m for m in self.monsters if m.kind == "hollow" and m.awake]
        if hollows:
            options.append(("growl", 2))
        names = [o[0] for o in options]
        weights = [o[1] for o in options]
        name = random.choices(names, weights=weights)[0]

        if name == "growl":
            m = random.choice(hollows)
            self.emit(m, "growl", 0.8)
            return
        if name == "whisper":
            self.audio.play("whisper", random.uniform(0.35, 0.7),
                            random.choice([-0.9, -0.6, 0.6, 0.9]))
            return
        if name == "fakestep":
            a = p.angle + math.pi + random.uniform(-0.4, 0.4)
            x = p.x + math.cos(a) * 3.0
            y = p.y + math.sin(a) * 3.0
            for i in range(3):
                self.audio.play_at("m_step", p, x, y, 0.8, True)
            return
        a = random.uniform(0, math.tau)
        d = random.uniform(6, 16)
        x = p.x + math.cos(a) * d
        y = p.y + math.sin(a) * d
        vol, pan, _ = self.audio.spatial(p.x, p.y, p.angle, x, y, 8.0)
        base = {"bang": 0.8, "creak": 0.7, "drip": 0.9, "slam": 0.8,
                "radio": 0.5, "musicbox": 0.6, "howl": 0.6}[name]
        self.audio.play(name, base * max(0.3, vol), pan,
                        muffled=(name == "howl"))

    def update_dynamic_audio(self, dt):
        p = self.player
        lv = self.level
        au = self.audio

        nearest = 99.0
        near_hollow = None
        near_hollow_d = 99.0
        hunted = False
        watcher_moving = None
        lx, ly = p.hiding.front if p.hiding is not None else (p.x, p.y)
        for m in self.monsters:
            if not m.awake:
                continue
            d_path = lv.path_dist(m.x, m.y, lx, ly)
            nearest = min(nearest, d_path)
            if m.state == "hunt" or (m.kind == "crawler" and
                                     m.state == "investigate" and d_path < 8):
                hunted = True
            d = m.dist_to(p.x, p.y)
            if m.kind == "hollow" and d < near_hollow_d:
                near_hollow, near_hollow_d = m, d
            if m.kind == "watcher" and m.moving and d < 16:
                if watcher_moving is None or d < watcher_moving[1]:
                    watcher_moving = (m, d)

        if hunted:
            self.chase_hold = max(self.chase_hold, 3.5)
        self.chase_hold -= dt
        chasing = self.chase_hold > 0

        tension = max(0.0, min(1.0, 1.0 - (nearest - 2) / 13.0))
        au.set_loop("drone", 0.35 if chasing else 0.55)
        au.set_loop("tension", 0.0 if chasing else tension * 0.8)
        au.set_loop("chase", 0.85 if chasing else 0.0)

        fear = max(tension * 0.85, 1.0 if chasing else 0.0,
                   (40 - p.sanity) / 60 if p.sanity < 40 else 0.0)
        self.fear = fear
        bpm = 58 + fear * 112
        self.heart_t += dt
        if fear > 0.12 and self.heart_t >= 60.0 / bpm:
            self.heart_t = 0.0
            au.play("heart", 0.2 + 0.8 * fear)
            self.heart_pulse = 1.0
        self.heart_pulse = max(0.0, getattr(self, "heart_pulse", 0) - dt * 4)

        breath = 0.0
        if p.exhausted:
            breath = 0.75
        elif p.stamina < 100:
            breath = (1 - p.stamina / 100) * 0.55
        breath = max(breath, fear * 0.4)
        if p.hiding is not None:
            breath = 0.0 if p.holding else max(breath, 0.35)
        au.set_loop("breath", breath)

        if near_hollow is not None and near_hollow_d < 7:
            vol, pan, _ = au.spatial(p.x, p.y, p.angle, near_hollow.x,
                                     near_hollow.y, 2.5)
            if not lv.los(p.x, p.y, near_hollow.x, near_hollow.y):
                vol *= 0.45
            au.set_loop("m_breath", min(1.0, vol * 1.3), pan)
        else:
            au.set_loop("m_breath", 0.0)

        if watcher_moving:
            m, d = watcher_moving
            vol, pan, _ = au.spatial(p.x, p.y, p.angle, m.x, m.y, 4.0)
            au.set_loop("grind", min(1.0, vol * 1.4), pan, rate=8.0)
        else:
            au.set_loop("grind", 0.0, rate=8.0)

        if self.flares:
            f = min(self.flares, key=lambda fl: math.hypot(fl.x - p.x,
                                                           fl.y - p.y))
            vol, pan, _ = au.spatial(p.x, p.y, p.angle, f.x, f.y, 3.0)
            au.set_loop("hiss", vol, pan)
        else:
            au.set_loop("hiss", 0.0)

    # ============================================================
    # RENDERING
    # ============================================================

    def build_view(self, menu=False):
        v = self.view
        p = self.player
        lv = self.level
        t = self.time
        v.time = t
        if menu:
            sx, sy = lv.start
            a = lv.start_angle + math.sin(t * 0.15) * 0.9
            v.x, v.y = sx, sy
            v.cam_h = 0.5
            v.pitch = math.sin(t * 0.7) * 2
            flick = 0.0 if random.random() < 0.04 else 1.0
            v.flash = 1.4 * flick
            v.flash_range = 7.0
            v.sway = (math.sin(t * 0.9) * 8, math.sin(t * 1.3) * 4)
            v.ambient = 0.05
            v.ambient_tint = LEVEL_TINTS[0]
            v.fog = 0.11
            v.distort = 0.0
            v.desat = 0.2
            v.red = 0.0
            v.dark = 0.0
            sprites = []
        else:
            a = p.angle
            v.x, v.y = p.x, p.y
            v.cam_h = p.cam_h
            v.pitch = math.sin(p.bob) * 3.0 * p.bob_amp * \
                (1.6 if p.sprinting else 1.0) + math.sin(t * 1.4) * 0.6
            on = p.flash_on and p.hiding is None
            intensity = 1.55 * max(0.35, min(1.0, p.battery / 35.0))
            v.flash = intensity * p.flicker if on else 0.0
            v.flash_range = self.flash_range
            v.sway = (math.cos(p.bob * 0.5) * 5 * p.bob_amp +
                      math.sin(t * 0.8) * 2,
                      abs(math.sin(p.bob * 0.5)) * 4 * p.bob_amp)
            v.ambient = max(0.09, 0.16 - 0.005 * self.depth)
            if p.hiding is not None:
                v.ambient = max(v.ambient * 2.6, 0.11)
            v.ambient_tint = LEVEL_TINTS[(self.depth - 1) % len(LEVEL_TINTS)]
            v.fog = 0.10 + 0.004 * min(self.depth, 15)
            insanity = max(0.0, (40 - p.sanity) / 40)
            v.distort = insanity * 0.9
            v.desat = (1 - p.sanity / 100) * 0.55
            v.red = 0.12 * getattr(self, "heart_pulse", 0) * \
                getattr(self, "fear", 0)
            v.dark = 0.12 * getattr(self, "heart_pulse", 0) * \
                getattr(self, "fear", 0)
            sprites = self.collect_sprites()
        v.dx, v.dy = math.cos(a), math.sin(a)
        v.plx, v.ply = -v.dy * PLANE, v.dx * PLANE
        v.grain = 1.0 + (0 if menu else (1 - p.sanity / 100) * 0.7)

        lights = []
        for lamp in lv.lamps:
            if lamp.level > 0.05 and abs(lamp.x - v.x) + abs(lamp.y - v.y) < 18:
                lights.append((lamp.x, lamp.y, 1.25 * lamp.level, lamp.color,
                               1.5))
        if not menu:
            for f in self.flares:
                lights.append((f.x, f.y, f.intensity, (1.0, 0.28, 0.16), 2.4))
            for item in lv.items:
                if item.alive and item.kind == "fuse" and \
                        abs(item.x - v.x) + abs(item.y - v.y) < 10:
                    lights.append((item.x, item.y, 0.55, (1.0, 0.55, 0.2),
                                   0.55))
            if p.fuses >= lv.fuses_needed:
                ex, ey = lv.elevator
                lights.append((ex + 0.5, ey + 0.5, 0.8, (0.3, 1.0, 0.4), 1.2))
        lights.sort(key=lambda l: abs(l[0] - v.x) + abs(l[1] - v.y))
        lights = lights[:6]
        if not menu and v.flash <= 0.05:
            # eyes adjusting to the dark: a faint glow right around you
            lights.append((v.x, v.y, 0.45, (0.55, 0.62, 0.72), 1.1))
        v.lights = lights
        v.sprites = sprites
        return v

    def collect_sprites(self):
        art = self.art
        lv = self.level
        p = self.player
        sprites = []
        for item in lv.items:
            if not item.alive:
                continue
            a = art.items[item.kind]
            lift = a.lift + (math.sin(self.time * 2 + item.bob) * 0.03
                             if a.lift > 0 else 0)
            sprites.append(SpriteInstance(item.x, item.y, a, lift=lift))
        for kind, x, y in lv.decor:
            sprites.append(SpriteInstance(x, y, art.items[kind]))
        for f in self.flares:
            sprites.append(SpriteInstance(f.x, f.y, art.items["flare_lit"]))
        self.sprite_of = {}
        for m in self.monsters:
            if m.state == "dormant" and m.kind != "watcher":
                continue
            if m.kind == "hollow":
                frames = art.hollow
            elif m.kind == "crawler":
                frames = art.crawler
            else:
                frames = art.watcher
            inst = SpriteInstance(m.x, m.y, frames[m.frame(self)], owner=m)
            self.sprite_of[m] = inst
            sprites.append(inst)
        for s in self.shadows:
            sprites.append(s["inst"])
        return sprites

    def update_watcher_sight(self):
        p = self.player
        for m in self.monsters:
            if m.kind != "watcher":
                continue
            inst = self.sprite_of.get(m)
            seen = False
            if inst is not None and inst.drawn and inst.pixels > 12 and \
                    p.hiding is None:
                beam = p.flash_on and p.flicker > 0.4 and \
                    abs(inst.scr_x - RW / 2) < RW * 0.34 and \
                    inst.depth < self.flash_range * 1.5
                close = inst.depth < 2.3
                lit = self.light_at(m.x, m.y) > 0.4
                seen = beam or close or lit
            m.seen = seen

    def draw(self, surface):
        st = self.state
        if st in ("menu",):
            self.level = self.menu_level
            view = self.build_view(menu=True)
            frame = self.renderer.render(view, self.level)
            pygame.transform.scale(frame, (WIDTH, HEIGHT), surface)
            surface.blits(self.scan, False)
            self.draw_menu(surface)
            return
        if st == "intro":
            self.draw_intro(surface)
            return
        if st == "descend":
            self.draw_descend(surface)
            return
        if st == "gameover":
            self.draw_game_over(surface)
            return
        if st == "jumpscare":
            self.draw_jumpscare(surface)
            return

        view = self.build_view()
        frame = self.renderer.render(view, self.level)
        if st == "play":
            self.update_watcher_sight()
        pygame.transform.scale(frame, (WIDTH, HEIGHT), surface)
        surface.blits(self.scan, False)

        p = self.player
        if p.hiding is not None:
            surface.blit(self.slits, (0, 0))

        if self.flash_white > 0:
            fl = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
            fl.fill((255, 255, 255, int(220 * self.flash_white)))
            surface.blit(fl, (0, 0))

        if st in ("play", "pause"):
            self.draw_hud(surface)
            if self.show_map:
                self.draw_map(surface)
            if self.note_text is not None:
                self.draw_note(surface)
        self.draw_messages(surface)

        if self.fade > 0:
            f = pygame.Surface((WIDTH, HEIGHT))
            f.set_alpha(int(255 * self.fade))
            surface.blit(f, (0, 0))

        if st == "pause":
            self.draw_pause(surface)
        elif st == "gameover":
            self.draw_game_over(surface)

    # ---------------- HUD ----------------

    def draw_hud(self, surface):
        p = self.player
        lv = self.level
        draw_text(surface, f"SUBLEVEL -{self.depth}", F_TXT_B, (170, 40, 35),
                  S(18), S(14))
        for i in range(lv.fuses_needed):
            x = 22 + i * 22
            pts = [(S(a), S(b)) for a, b in
                   ((x, 46), (x + 7, 53), (x, 60), (x - 7, 53))]
            if i < p.fuses:
                pygame.draw.polygon(surface, AMBER, pts)
            pygame.draw.polygon(surface, (150, 100, 50), pts, S(1))

        # battery
        x, y = S(18), HEIGHT - S(38)
        pygame.draw.rect(surface, (90, 90, 90), (x, y, S(46), S(20)), S(2))
        pygame.draw.rect(surface, (90, 90, 90),
                         (x + S(46), y + S(6), S(4), S(8)))
        col = GREEN if p.battery > 40 else (AMBER if p.battery > 15 else RED)
        pygame.draw.rect(surface, col, (x + S(3), y + S(3),
                                        S(40 * p.battery / 100), S(14)))
        label = "ON" if p.flash_on else "OFF"
        draw_text(surface, f"[F] {label}", F_SMALL, GREY, x + S(60), y + S(2))
        info = []
        if p.flares:
            info.append((f"FLARES {p.flares} [G]", (230, 90, 70)))
        if p.talismans:
            info.append((f"TALISMAN x{p.talismans}", PURPLE))
        if p.crouching:
            info.append(("CROUCHING", CYAN))
        for i, (text, color) in enumerate(info):
            draw_text(surface, text, F_SMALL, color, S(18),
                      HEIGHT - S(64 + i * 20))

        # stamina
        if p.stamina < 99.5 and p.hiding is None:
            w = S(180)
            x0 = WIDTH // 2 - w // 2
            col = RED if p.exhausted else (170, 170, 160)
            pygame.draw.rect(surface, (30, 30, 30),
                             (x0, HEIGHT - S(22), w, S(5)))
            pygame.draw.rect(surface, col, (x0, HEIGHT - S(22),
                                            int(w * p.stamina / 100), S(5)))

        # breath
        if p.hiding is not None:
            w = S(240)
            x0 = WIDTH // 2 - w // 2
            draw_text(surface, "BREATH", F_SMALL, GREY, WIDTH // 2,
                      HEIGHT - S(70), True)
            col = CYAN if p.holding else (120, 120, 120)
            if p.breath < 30:
                col = RED
            pygame.draw.rect(surface, (30, 30, 30),
                             (x0, HEIGHT - S(56), w, S(8)))
            pygame.draw.rect(surface, col, (x0, HEIGHT - S(56),
                                            int(w * p.breath / 100), S(8)))

        # sanity
        sx = WIDTH - S(130)
        draw_text(surface, "SANITY", F_SMALL, GREY, sx, S(14))
        pygame.draw.rect(surface, (30, 30, 30), (sx, S(34), S(110), S(5)))
        sc = (170, 170, 200) if p.sanity > 40 else (170, 40, 40)
        pygame.draw.rect(surface, sc,
                         (sx, S(34), S(110 * p.sanity / 100), S(5)))

        prompt = self.prompt_text()
        if prompt:
            draw_text(surface, prompt, F_TXT_B, WHITE, WIDTH // 2,
                      HEIGHT - S(108), True)

        if self.elevator_t > 0:
            draw_text(surface, f"ELEVATOR  {self.elevator_t:3.1f}", F_MED,
                      AMBER, WIDTH // 2, S(60), True)

    def draw_messages(self, surface):
        y = HEIGHT // 2 - S(150)
        for text, color, life, total in self.messages:
            alpha = int(255 * min(1.0, life / 0.6, (total - life) / 0.3 + 0.2))
            r = draw_text(surface, text, F_MED, color, WIDTH // 2, y, True,
                          alpha=max(0, min(255, alpha)))
            y += r.height + S(6)

    def make_paper(self, w, h):
        rng = random.Random(3)
        paper = pygame.Surface((w, h))
        paper.fill((214, 204, 174))
        stains = pygame.Surface((w, h), pygame.SRCALPHA)
        for _ in range(26):
            pygame.draw.circle(stains, (150, 120, 80, rng.randint(14, 40)),
                               (rng.randint(0, w), rng.randint(0, h)),
                               rng.randint(8, 40))
        for _ in range(3):
            x = rng.randint(20, w - 20)
            pygame.draw.circle(stains, (120, 20, 15, 70),
                               (x, rng.randint(10, h - 10)), rng.randint(3, 7))
        paper.blit(stains, (0, 0))
        edge = pygame.Surface((w, h), pygame.SRCALPHA)
        for i in range(14):
            pygame.draw.rect(edge, (90, 70, 40, 10), (i, i, w - 2 * i,
                                                      h - 2 * i), 1)
        paper.blit(edge, (0, 0))
        return paper

    def draw_note(self, surface):
        w, h = S(560), S(250)
        x0 = WIDTH // 2 - w // 2
        y0 = HEIGHT // 2 - h // 2 - S(20)
        if getattr(self, "paper", None) is None:
            self.paper = pygame.transform.smoothscale(
                self.make_paper(w // UI, h // UI), (w, h))
        surface.blit(self.paper, (x0, y0))
        pygame.draw.rect(surface, (90, 70, 50), (x0, y0, w, h), S(2))
        lines = wrap_lines(self.note_text, F_NOTE, w - S(50))
        for i, line in enumerate(lines):
            draw_text(surface, line, F_NOTE, (40, 30, 24), x0 + S(25),
                      y0 + S(25 + i * 28), shadow=False)
        draw_text(surface, "[E] close", F_SMALL, (90, 70, 50), x0 + w - S(20),
                  y0 + h - S(26), right=True, shadow=False)

    def draw_map(self, surface):
        lv = self.level
        p = self.player
        size = lv.size
        cell = int(S(432) / size)
        w = cell * size
        x0 = WIDTH // 2 - w // 2
        y0 = HEIGHT // 2 - w // 2
        bg = pygame.Surface((w + S(20), w + S(20)), pygame.SRCALPHA)
        bg.fill((190, 180, 150, 225))
        surface.blit(bg, (x0 - S(10), y0 - S(10)))
        ink = (60, 50, 40)
        for y in range(size):
            for x in range(size):
                if not lv.explored[y, x]:
                    continue
                r = (x0 + x * cell, y0 + y * cell, cell, cell)
                if lv.solid[y][x]:
                    g = int(lv.grid[y, x])
                    col = ink
                    if g == W_LOCKER:
                        col = (40, 90, 70)
                    elif g in (W_ELEV_OFF, W_ELEV_ON):
                        col = (30, 130, 50) if g == W_ELEV_ON else (150, 30, 25)
                    pygame.draw.rect(surface, col, r)
        for item in lv.items:
            if item.alive and item.kind == "fuse" and \
                    lv.explored[int(item.y), int(item.x)]:
                pygame.draw.circle(surface, (210, 110, 20),
                                   (x0 + int(item.x * cell),
                                    y0 + int(item.y * cell)), max(S(2), cell // 3))
        px = x0 + p.x * cell
        py = y0 + p.y * cell
        tip = (px + p.dx * cell, py + p.dy * cell)
        pygame.draw.line(surface, (160, 20, 20), (px, py), tip, S(2))
        pygame.draw.circle(surface, (160, 20, 20), (int(px), int(py)),
                           max(S(2), cell // 3))
        draw_text(surface, "MAP (time keeps running)  [TAB] close", F_SMALL,
                  ink, WIDTH // 2, y0 - S(2), True, shadow=False)

    # ---------------- full-screen states ----------------

    def draw_menu(self, surface):
        dark = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
        dark.fill((0, 0, 0, 120))
        surface.blit(dark, (0, 0))
        jitter = (S(random.randint(-2, 2)), S(random.randint(-1, 1))) \
            if random.random() < 0.1 else (0, 0)
        alpha = 255 if random.random() > 0.05 else 90
        draw_text(surface, "HOLLOW", F_TITLE, (150, 18, 14),
                  WIDTH // 2 + jitter[0], S(145) + jitter[1], True, alpha=alpha)
        draw_text(surface, "There is always another floor below.", F_TXT,
                  GREY, WIDTH // 2, S(220), True)
        lines = [
            ("W/S  ARROWS", "walk          A/D  turn     ALT+turn  sidestep"),
            ("SHIFT", "run (loud!)   C / CTRL  crouch (silent)"),
            ("F", "flashlight - it sees the beam"),
            ("E", "take / hide in locker / use elevator"),
            ("SPACE", "spin around - hold in a locker to hold your breath"),
            ("G", "throw flare      TAB  map      P  pause"),
        ]
        y = S(275)
        for key, desc in lines:
            draw_text(surface, key, F_TXT_B, AMBER, WIDTH // 2 - S(200), y,
                      right=True)
            draw_text(surface, desc, F_TXT, WHITE, WIDTH // 2 - S(180), y)
            y += S(28)
        draw_text(surface, f"DEEPEST  -{self.best_depth}      "
                  f"BEST SCORE  {self.best_score:,}", F_TXT_B, (170, 40, 35),
                  WIDTH // 2, HEIGHT - S(100), True)
        if not self.audio.ready:
            pct = int(self.audio.progress * 100)
            draw_text(surface, f"preparing the sound of the dark...  {pct}%",
                      F_TXT, GREY, WIDTH // 2, HEIGHT - S(60), True)
        elif int(self.time * 1.6) % 2 == 0:
            draw_text(surface, "PRESS ENTER", F_MED, WHITE, WIDTH // 2,
                      HEIGHT - S(60), True)
        draw_text(surface, "headphones recommended", F_SMALL, DIM,
                  WIDTH // 2, HEIGHT - S(24), True)

    def draw_intro(self, surface):
        surface.fill((0, 0, 0))
        for i, line in enumerate(INTRO):
            start = i * 2.6
            t = self.state_t - start
            if t <= 0:
                break
            shown = line[:int(t * 28)]
            draw_text(surface, shown, F_TXT_B, (200, 195, 180) if i < 4
                      else (190, 40, 35), WIDTH // 2, S(200 + i * 44), True)
        draw_text(surface, "[ENTER] skip", F_SMALL, DIM, WIDTH - S(20),
                  HEIGHT - S(30), right=True)

    def draw_descend(self, surface):
        surface.fill((0, 0, 0))
        t = self.state_t
        shake = S(random.randint(-2, 2)) if t < 5 else 0
        draw_text(surface, "DESCENDING", F_BIG, (150, 20, 16),
                  WIDTH // 2 + shake, HEIGHT // 2 - S(60), True)
        draw_text(surface, f"SUBLEVEL -{self.depth}  >>  -{self.depth + 1}",
                  F_MED, GREY, WIDTH // 2, HEIGHT // 2, True)
        draw_text(surface, f"+{self.descend_bonus:,}", F_MED, AMBER,
                  WIDTH // 2, HEIGHT // 2 + S(50), True)
        draw_text(surface, f"SCORE {self.score:,}", F_TXT, WHITE,
                  WIDTH // 2, HEIGHT // 2 + S(90), True)
        for i in range(8):
            y = S(t * 260 + i * 80) % HEIGHT
            pygame.draw.line(surface, (25, 25, 25), (0, y), (WIDTH, y), S(2))

    def draw_jumpscare(self, target):
        # composed at 960 x 600: rotating a full-size face every frame is slow
        surface = self.jump_canvas
        w0, h0 = surface.get_size()
        t = self.state_t
        surface.fill((0, 0, 0))
        if t < 1.45:
            face = self.art.faces[self.jump_face]
            if t < 0.12:
                scale = 0.25 + 0.45 * (t / 0.12)
            else:
                scale = 0.7 + (t - 0.12) * 0.45
            scale += random.uniform(-0.03, 0.03)
            w = int(face.get_width() * scale)
            h = int(face.get_height() * scale)
            img = pygame.transform.scale(face, (w, h))
            img = pygame.transform.rotate(img, random.uniform(-4, 4))
            r = img.get_rect(center=(w0 // 2 + random.randint(-14, 14),
                                     h0 // 2 + 40 +
                                     random.randint(-14, 14)))
            if random.random() < 0.12:
                surface.fill((255, 255, 255))
                surface.blit(img, r, special_flags=pygame.BLEND_RGB_SUB)
            else:
                surface.blit(img, r)
            red = pygame.Surface((w0, h0), pygame.SRCALPHA)
            red.fill((200, 0, 0, random.randint(30, 110)))
            surface.blit(red, (0, 0))
            st = random.choice(self.static_noise)
            st.set_alpha(random.randint(15, 55))
            surface.blit(st, (0, 0))
        else:
            st = random.choice(self.static_noise)
            st.set_alpha(140)
            surface.blit(st, (0, 0))
        pygame.transform.scale(surface, (WIDTH, HEIGHT), target)

    def draw_pause(self, surface):
        dark = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
        dark.fill((0, 0, 0, 170))
        surface.blit(dark, (0, 0))
        draw_text(surface, "PAUSED", F_BIG, WHITE, WIDTH // 2, S(230), True)
        draw_text(surface, "P / ESC  resume        Q  give up", F_TXT, GREY,
                  WIDTH // 2, S(300), True)

    def draw_game_over(self, surface):
        surface.fill((8, 0, 0))
        k = min(1.0, self.state_t / 1.5)
        name = self.killer.name if self.killer else "THE DARK"
        draw_text(surface, "YOU WERE TAKEN", F_BIG, (int(170 * k), 15, 12),
                  WIDTH // 2, S(140), True)
        draw_text(surface, f"by {name} on sublevel -{self.depth}", F_TXT,
                  GREY, WIDTH // 2, S(195), True)
        rows = [
            ("SCORE", f"{self.score:,}"),
            ("DEEPEST SUBLEVEL", f"-{self.depth}"),
            ("FUSES RECOVERED", str(self.fuses_total)),
            ("NOTES READ", str(self.notes_read)),
            ("TIME BELOW", f"{int(self.total_time // 60)}m "
                           f"{int(self.total_time % 60)}s"),
            ("BEST SCORE", f"{self.best_score:,}"),
            ("DEEPEST EVER", f"-{self.best_depth}"),
        ]
        y = S(250)
        for label, value in rows:
            draw_text(surface, label, F_TXT, GREY, WIDTH // 2 - S(190), y)
            draw_text(surface, value, F_TXT_B, WHITE, WIDTH // 2 + S(190), y,
                      right=True)
            y += S(30)
        if self.new_record and int(self.time * 3) % 2 == 0:
            draw_text(surface, "NEW BEST SCORE", F_MED, AMBER, WIDTH // 2,
                      y + S(14), True)
        if self.state_t > 1.5:
            draw_text(surface, "R / ENTER  try again          ESC  menu",
                      F_TXT_B, WHITE, WIDTH // 2, HEIGHT - S(50), True)


# ==================================================================
# MAIN LOOP
# ==================================================================

def main():
    game = Game()
    while True:
        dt = min(clock.tick(FPS) / 1000.0, 1 / 20)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                game.quit()
            game.handle_event(event)
        game.update(dt)
        game.draw(screen)
        pygame.display.flip()


if __name__ == "__main__":
    main()
