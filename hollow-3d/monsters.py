"""
HOLLOW - the things that live below.

THE HOLLOW    sees and hears.  Wanders, investigates noises, hunts on
              sight, searches where it lost you, checks lockers it saw
              you climb into, and is repelled by burning flares.
THE CRAWLER   (sublevel 3+) is blind but hears everything and is fast.
              Burning flares hiss - it cannot resist them.
THE MANNEQUIN (sublevel 5+) only moves while nobody is looking at it.
"""

import math
import random

from config import RW


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class Monster:

    kind = "monster"
    name = "SOMETHING"

    def __init__(self, x, y):
        self.x = x
        self.y = y
        self.facing = random.uniform(-math.pi, math.pi)
        self.state = "dormant"
        self.timer = 0.0
        self.target = None
        self.exact = None
        self.anim = 0.0
        self.step_acc = 0.0
        self.moving = False
        self.sniff = 0.0
        self.locker = None
        self.seen = False

    def cell(self):
        return int(self.x), int(self.y)

    def dist_to(self, x, y):
        return math.hypot(self.x - x, self.y - y)

    @property
    def awake(self):
        return self.state not in ("dormant", "banished")

    def move_to(self, game, target, speed, dt, exact=None):
        """Walk along the BFS path towards target cell. True on arrival."""
        level = game.level
        cx, cy = self.cell()
        tx, ty = target
        if (cx, cy) == (tx, ty):
            gx, gy = exact if exact else (tx + 0.5, ty + 0.5)
        else:
            step = level.next_step(cx, cy, tx, ty)
            if step is None:
                self.moving = False
                return True
            gx, gy = step[0] + 0.5, step[1] + 0.5
        dx = gx - self.x
        dy = gy - self.y
        d = math.hypot(dx, dy)
        if d < 1e-4:
            self.moving = False
            return (cx, cy) == (tx, ty)
        move = min(d, speed * dt)
        self.x += dx / d * move
        self.y += dy / d * move
        want = math.atan2(dy, dx)
        self.facing += wrap(want - self.facing) * min(1.0, dt * 8)
        self.moving = move > 0
        self.step_acc += move
        self.anim += move
        return (cx, cy) == (tx, ty) and d - move < 0.12

    def hear(self, game, x, y, radius):
        pass

    def update(self, game, dt):
        pass


# ==================================================================

class Hollow(Monster):

    kind = "hollow"
    name = "THE HOLLOW"

    def __init__(self, x, y, depth, grace):
        super().__init__(x, y)
        self.timer = grace
        self.v_wander = min(1.05 + 0.04 * depth, 1.6)
        self.v_invest = min(1.9 + 0.06 * depth, 2.7)
        self.v_hunt = min(2.7 + 0.09 * depth, 3.6)
        self.sight_lit = 15.0 + 0.3 * depth
        self.sight_dark = 4.0 + 0.15 * depth
        self.hearing = 1.0 + 0.06 * depth
        self.lose_time = 3.5 + 0.15 * depth
        self.last_seen = None
        self.lost = 0.0
        self.vision_t = 0.0
        self.growl_t = random.uniform(5, 10)
        self.scream_cd = 0.0
        self.stride = 0.95

    def can_see(self, game):
        p = game.player
        if p.hiding is not None:
            return False
        d = self.dist_to(p.x, p.y)
        lit = game.player_lit()
        reach = self.sight_lit if lit else \
            self.sight_dark * (0.6 if p.crouching else 1.0)
        if d > reach:
            return False
        if d > 2.0:
            ang = math.atan2(p.y - self.y, p.x - self.x)
            if abs(wrap(ang - self.facing)) > math.radians(80):
                if not game.torch_on(self):
                    return False
        return game.level.los(self.x, self.y, p.x, p.y)

    def hear(self, game, x, y, radius):
        if self.state in ("dormant", "banished", "hunt", "flee",
                          "open_locker"):
            return
        d = self.dist_to(x, y)
        if not game.level.los(self.x, self.y, x, y):
            radius *= 0.6
        if d <= radius * self.hearing:
            jitter = 1 if d > radius * 0.6 else 0
            tx = int(x) + random.randint(-jitter, jitter)
            ty = int(y) + random.randint(-jitter, jitter)
            if game.level.solid[ty][tx]:
                tx, ty = int(x), int(y)
            self.state = "investigate"
            self.target = (tx, ty)

    def update(self, game, dt):
        p = game.player
        level = game.level
        self.scream_cd -= dt
        self.growl_t -= dt

        if self.state == "dormant":
            self.timer -= dt
            if self.timer <= 0:
                self.state = "wander"
                game.on_awaken(self)
            return
        if self.state == "banished":
            self.timer -= dt
            if self.timer <= 0:
                self.state = "wander"
                self.target = None
            return

        for flare in game.flares:
            if math.hypot(flare.x - self.x, flare.y - self.y) < 3.6 and \
                    self.state != "flee":
                self.state = "flee"
                self.timer = 3.5
                best = None
                for _ in range(8):
                    c = level.random_cell_near(int(self.x), int(self.y), 9)
                    score = math.hypot(c[0] - flare.x, c[1] - flare.y)
                    if best is None or score > best[0]:
                        best = (score, c)
                self.target = best[1]
                game.emit(self, "growl", 1.0)

        self.vision_t -= dt
        if self.vision_t <= 0 and self.state != "flee":
            self.vision_t = 0.12
            if self.can_see(game):
                self.last_seen = (p.x, p.y)
                self.lost = 0.0
                if self.state != "hunt":
                    self.state = "hunt"
                    if self.scream_cd <= 0:
                        self.scream_cd = 14.0
                        game.monster_alert(self)

        state = self.state
        if state == "wander":
            if self.target is None:
                if random.random() < 0.45:
                    self.target = level.random_cell_near(
                        int(p.x), int(p.y), 7 + game.depth // 3)
                else:
                    self.target = level.random_cell_near(
                        int(self.x), int(self.y), 12)
            if self.move_to(game, self.target, self.v_wander, dt):
                self.target = None
                if random.random() < 0.4:
                    self.state = "look"
                    self.timer = random.uniform(1.5, 3.0)
        elif state == "look":
            self.moving = False
            self.timer -= dt
            self.facing += math.sin(game.time * 1.7) * dt * 1.5
            if self.timer <= 0:
                self.state = "wander"
                self.target = None
        elif state == "investigate":
            if self.move_to(game, self.target, self.v_invest, dt):
                self.state = "look"
                self.timer = random.uniform(2.0, 3.5)
        elif state == "hunt":
            self.lost += dt
            ls = self.last_seen or (p.x, p.y)
            if self.lost < 0.35:
                self.move_to(game, (int(p.x), int(p.y)), self.v_hunt, dt,
                             (p.x, p.y))
            else:
                self.move_to(game, (int(ls[0]), int(ls[1])), self.v_hunt, dt,
                             ls)
            if self.lost > self.lose_time:
                self.state = "search"
                ls = self.last_seen or (p.x, p.y)
                self.target = (int(ls[0]), int(ls[1]))
        elif state == "search":
            if self.move_to(game, self.target, self.v_invest * 1.1, dt):
                self.state = "look"
                self.timer = 3.0
        elif state == "open_locker":
            lk = self.locker
            front = (lk.fx, lk.fy)
            arrived = self.move_to(game, front, self.v_invest * 1.25, dt,
                                   lk.front)
            if arrived or self.dist_to(*lk.front) < 0.35:
                if p.hiding is lk:
                    game.caught(self)
                    return
                self.state = "look"
                self.timer = 2.0
        elif state == "flee":
            self.timer -= dt
            self.move_to(game, self.target, self.v_hunt, dt)
            if self.timer <= 0:
                self.state = "wander"
                self.target = None

        if self.step_acc >= self.stride:
            self.step_acc = 0.0
            game.emit(self, "m_step", 1.0 if self.state != "hunt" else 1.2)

        if self.growl_t <= 0:
            self.growl_t = random.uniform(3, 6) if self.state == "hunt" else \
                random.uniform(7, 15)
            game.emit(self, "growl", 0.9)

        if self.state not in ("flee", "open_locker") and p.hiding is None:
            if self.dist_to(p.x, p.y) < 0.6:
                game.caught(self)

    def frame(self, game):
        if self.state == "hunt" and self.dist_to(game.player.x,
                                                 game.player.y) < 3.0:
            return 2
        return int(self.anim * 2.2) % 2


# ==================================================================

class Crawler(Monster):

    kind = "crawler"
    name = "THE CRAWLER"

    def __init__(self, x, y, depth, grace):
        super().__init__(x, y)
        self.timer = grace
        self.v_wander = 0.9
        self.v_invest = min(3.3 + 0.05 * depth, 4.2)
        self.hearing = 1.7 + 0.04 * depth
        self.flare_t = 0.0
        self.chitter_t = 0.0

    def hear(self, game, x, y, radius):
        if self.state in ("dormant", "banished", "open_locker"):
            return
        d = self.dist_to(x, y)
        if not game.level.los(self.x, self.y, x, y):
            radius *= 0.7
        if d <= radius * self.hearing:
            if self.state != "investigate" and self.chitter_t <= 0:
                self.chitter_t = 3.0
                game.emit(self, "chitter", 1.0)
            self.state = "investigate"
            self.target = (int(x), int(y))
            self.exact = (x, y)

    def update(self, game, dt):
        p = game.player
        level = game.level
        self.chitter_t -= dt
        if self.state == "dormant":
            self.timer -= dt
            if self.timer <= 0:
                self.state = "wander"
                game.emit(self, "chitter", 1.0)
            return
        if self.state == "banished":
            self.timer -= dt
            if self.timer <= 0:
                self.state = "wander"
                self.target = None
            return

        self.flare_t -= dt
        if self.flare_t <= 0 and game.flares:
            self.flare_t = 1.0
            f = min(game.flares, key=lambda fl: self.dist_to(fl.x, fl.y))
            if self.dist_to(f.x, f.y) < 18 and self.state != "open_locker":
                self.state = "investigate"
                self.target = (int(f.x), int(f.y))
                self.exact = (f.x, f.y)

        if self.state == "wander":
            if self.target is None:
                self.target = level.random_cell_near(int(self.x), int(self.y),
                                                     10)
            if self.move_to(game, self.target, self.v_wander, dt):
                self.target = None
        elif self.state == "investigate":
            if self.move_to(game, self.target, self.v_invest, dt, self.exact):
                self.state = "look"
                self.timer = random.uniform(1.5, 2.5)
        elif self.state == "look":
            self.moving = False
            self.timer -= dt
            if self.timer <= 0:
                self.state = "wander"
                self.target = None
        elif self.state == "open_locker":
            lk = self.locker
            arrived = self.move_to(game, (lk.fx, lk.fy), self.v_invest, dt,
                                   lk.front)
            if arrived or self.dist_to(*lk.front) < 0.35:
                if p.hiding is lk:
                    game.caught(self)
                    return
                self.state = "look"
                self.timer = 1.5

        if self.step_acc >= 0.5:
            self.step_acc = 0.0
            game.emit(self, "skitter", 0.9 if self.state == "investigate"
                      else 0.6)

        if p.hiding is None and self.dist_to(p.x, p.y) < 0.55:
            game.caught(self)

    def frame(self, game):
        return int(self.anim * 6) % 2


# ==================================================================

class Watcher(Monster):

    kind = "watcher"
    name = "THE MANNEQUIN"

    def __init__(self, x, y, depth, grace):
        super().__init__(x, y)
        self.timer = grace
        self.speed = min(2.2 + 0.06 * depth, 3.2)
        self.pose = 0
        self.was_moving = False

    def hear(self, game, x, y, radius):
        pass

    def update(self, game, dt):
        p = game.player
        if self.state == "dormant":
            self.timer -= dt
            if self.timer <= 0:
                self.state = "active"
            return
        if self.state == "banished":
            self.timer -= dt
            if self.timer <= 0:
                self.state = "active"
            return

        if self.seen or p.hiding is not None:
            self.moving = False
            self.was_moving = False
            return

        if not self.was_moving:
            self.pose = 1 - self.pose
            self.was_moving = True
        self.move_to(game, (int(p.x), int(p.y)), self.speed, dt, (p.x, p.y))
        if self.dist_to(p.x, p.y) < 0.6:
            game.caught(self)

    def frame(self, game):
        return self.pose
