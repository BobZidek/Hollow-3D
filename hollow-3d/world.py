"""
HOLLOW - procedural sublevels, navigation and pickups.

Each sublevel is a maze with loops and rooms, themed zones, lockers,
an elevator, fuses, supplies, lamps and decorations.  BFS distance
fields drive monster navigation; a grid ray march provides line of
sight for vision and sound occlusion.
"""

import math
import random
from collections import deque

import numpy as np

from config import (W_CONCRETE, W_TILES, W_METAL, W_BRICK, W_LOCKER,
                    W_ELEV_OFF, W_BLOOD, W_WRITING, W_PIPES, F_CONCRETE,
                    F_TILES, F_GRATE, C_PANELS, C_CONCRETE, NOTES)

DIRS = [(1, 0), (-1, 0), (0, 1), (0, -1)]


class Item:

    def __init__(self, kind, x, y):
        self.kind = kind
        self.x = x
        self.y = y
        self.alive = True
        self.note = None
        self.bob = random.uniform(0, math.tau)


class Lamp:

    def __init__(self, x, y, color, broken):
        self.x = x
        self.y = y
        self.color = color
        self.broken = broken
        self.level = 1.0
        self.timer = random.uniform(0.5, 4.0)
        self.flicker = 0.0

    def update(self, dt):
        self.timer -= dt
        if self.flicker > 0:
            self.flicker -= dt
            self.level = random.choice([0.0, 0.1, 0.7, 1.0])
            if self.flicker <= 0:
                self.level = 0.0 if self.broken and random.random() < 0.3 \
                    else 1.0
        elif self.timer <= 0:
            self.timer = random.uniform(1.0, 3.0) if self.broken else \
                random.uniform(4.0, 12.0)
            self.flicker = random.uniform(0.2, 0.9)
            return True
        return False


class Flare:

    def __init__(self, x, y):
        self.x = x
        self.y = y
        self.life = 14.0

    @property
    def intensity(self):
        k = min(1.0, self.life / 2.0)
        return (2.0 + random.uniform(-0.25, 0.25)) * k


class Locker:

    def __init__(self, wx, wy, fx, fy):
        self.wx = wx
        self.wy = wy
        self.fx = fx
        self.fy = fy
        self.angle = math.atan2(fy - wy, fx - wx)

    @property
    def inside(self):
        """Camera position while hiding (just inside the locker)."""
        return (self.wx + 0.5 + (self.fx - self.wx) * 0.42,
                self.wy + 0.5 + (self.fy - self.wy) * 0.42)

    @property
    def front(self):
        return self.fx + 0.5, self.fy + 0.5


class Level:

    def __init__(self, depth, seed=None):
        self.depth = depth
        rng = random.Random(seed)
        self.rng = rng
        size = min(21 + 2 * (depth - 1), 41)
        self.size = size
        solid = [[True] * size for _ in range(size)]

        # ---------------- maze (iterative backtracker) -------------
        start = (1, 1)
        solid[1][1] = False
        stack = [start]
        while stack:
            x, y = stack[-1]
            options = []
            for dx, dy in DIRS:
                nx, ny = x + dx * 2, y + dy * 2
                if 0 < nx < size - 1 and 0 < ny < size - 1 and solid[ny][nx]:
                    options.append((nx, ny, dx, dy))
            if options:
                nx, ny, dx, dy = rng.choice(options)
                solid[y + dy][x + dx] = False
                solid[ny][nx] = False
                stack.append((nx, ny))
            else:
                stack.pop()

        # loops so you can escape a chase
        loop_p = 0.12
        for y in range(1, size - 1):
            for x in range(1, size - 1):
                if solid[y][x] and (x % 2) != (y % 2) and rng.random() < loop_p:
                    solid[y][x] = False

        # rooms
        rooms = []
        for _ in range(3 + size // 9):
            w = rng.choice([3, 5, 5])
            h = rng.choice([3, 3, 5])
            x0 = rng.randrange(1, size - w - 1, 2)
            y0 = rng.randrange(1, size - h - 1, 2)
            for yy in range(y0, y0 + h):
                for xx in range(x0, x0 + w):
                    solid[yy][xx] = False
            rooms.append((x0, y0, w, h))
        self.rooms = rooms
        self.solid = solid

        # ---------------- themes ----------------
        themes = [(W_CONCRETE, F_CONCRETE, C_PANELS),
                  (W_TILES, F_TILES, C_PANELS),
                  (W_METAL, F_GRATE, C_CONCRETE),
                  (W_BRICK, F_CONCRETE, C_CONCRETE)]
        rng.shuffle(themes)
        zone = max(5, size // 3)
        grid = np.zeros((size, size), np.int32)
        floor_map = np.zeros((size, size), np.int32)
        ceil_map = np.zeros((size, size), np.int32)
        for y in range(size):
            for x in range(size):
                wall, floor, ceil = themes[((x // zone) + (y // zone) * 2) % 4]
                floor_map[y, x] = floor
                ceil_map[y, x] = ceil
                if solid[y][x]:
                    r = rng.random()
                    if r < 0.045:
                        grid[y, x] = W_BLOOD
                    elif r < 0.07:
                        grid[y, x] = W_WRITING
                    elif r < 0.13 and wall in (W_CONCRETE, W_METAL):
                        grid[y, x] = W_PIPES
                    else:
                        grid[y, x] = wall
        self.grid = grid
        self.floor_map = floor_map
        self.ceil_map = ceil_map

        # ---------------- start + elevator ----------------
        open_cells = [(x, y) for y in range(size) for x in range(size)
                      if not solid[y][x]]
        self.open_cells = open_cells
        dead_ends = [c for c in open_cells if self.open_neighbours(*c) == 1]
        corner = rng.choice([(1, 1), (size - 2, 1), (1, size - 2),
                             (size - 2, size - 2)])
        pool = dead_ends or open_cells
        pool.sort(key=lambda c: abs(c[0] - corner[0]) + abs(c[1] - corner[1]))
        sx, sy = pool[0]
        exit_dir = None
        for dx, dy in DIRS:
            if not solid[sy + dy][sx + dx]:
                exit_dir = (dx, dy)
                break
        if exit_dir is None:
            exit_dir = (1, 0)
            solid[sy][sx + 1] = False
            grid[sy, sx + 1] = 0
        ex, ey = sx - exit_dir[0], sy - exit_dir[1]
        if not (0 < ex < size - 1 and 0 < ey < size - 1) or not solid[ey][ex]:
            for dx, dy in DIRS:
                cx, cy = sx + dx, sy + dy
                if 0 < cx < size - 1 and 0 < cy < size - 1 and solid[cy][cx]:
                    ex, ey = cx, cy
                    break
        self.elevator = (ex, ey)
        grid[ey, ex] = W_ELEV_OFF
        self.start = (sx + 0.5, sy + 0.5)
        self.start_angle = math.atan2(sy - ey, sx - ex)
        self.start_cell = (sx, sy)

        dist = self.bfs(sx, sy)
        self.start_dist = dist
        far = max(dist[y][x] for x, y in open_cells if dist[y][x] >= 0)

        # ---------------- fuses ----------------
        self.fuses_needed = min(3 + (depth - 1) // 2, 7)
        candidates = [c for c in open_cells
                      if dist[c[1]][c[0]] >= far * 0.35]
        rng.shuffle(candidates)
        candidates.sort(key=lambda c: -(self.open_neighbours(*c) == 1))
        fuses = []
        for need_gap in (8, 6, 4, 2, 0):
            for c in candidates:
                if len(fuses) >= self.fuses_needed:
                    break
                if all(abs(c[0] - f[0]) + abs(c[1] - f[1]) >= need_gap
                       for f in fuses) and c not in fuses:
                    fuses.append(c)
            if len(fuses) >= self.fuses_needed:
                break
        self.items = [Item("fuse", x + 0.5, y + 0.5) for x, y in fuses]
        used = set(fuses)

        # ---------------- supplies ----------------
        def free_cell(min_dist=4):
            for _ in range(200):
                c = rng.choice(open_cells)
                if c in used or dist[c[1]][c[0]] < min_dist:
                    continue
                used.add(c)
                return c
            return None

        def add_item(kind, count):
            for _ in range(count):
                c = free_cell()
                if c:
                    item = Item(kind, c[0] + 0.5 + rng.uniform(-0.25, 0.25),
                                c[1] + 0.5 + rng.uniform(-0.25, 0.25))
                    if kind == "note":
                        item.note = rng.choice(NOTES)
                    self.items.append(item)

        add_item("battery", max(1, 3 - depth // 3) + rng.randint(0, 1))
        add_item("note", 1 + (rng.random() < 0.5))
        if depth >= 2 and rng.random() < 0.7:
            add_item("flare", 1)
        if rng.random() < 0.55:
            add_item("pills", 1)
        if rng.random() < 0.2:
            add_item("talisman", 1)

        # ---------------- lockers ----------------
        self.lockers = []
        lockers_wanted = 5 + size // 5
        walls = []
        for x, y in open_cells:
            if (x, y) == (sx, sy):
                continue
            for dx, dy in DIRS:
                wx, wy = x + dx, y + dy
                if 0 < wx < size - 1 and 0 < wy < size - 1 and \
                        solid[wy][wx] and grid[wy, wx] != W_ELEV_OFF:
                    walls.append((wx, wy, x, y))
        rng.shuffle(walls)
        for wx, wy, fx, fy in walls:
            if len(self.lockers) >= lockers_wanted:
                break
            if any(abs(wx - l.wx) + abs(wy - l.wy) < 6 for l in self.lockers):
                continue
            grid[wy, wx] = W_LOCKER
            self.lockers.append(Locker(wx, wy, fx, fy))

        # ---------------- lamps & decor ----------------
        self.lamps = []
        lamp_cells = [(x0 + w // 2, y0 + h // 2) for x0, y0, w, h in rooms]
        lamp_cells += rng.sample(open_cells, min(len(open_cells),
                                                 2 + size // 12))
        for x, y in lamp_cells:
            color = rng.choice([(1.0, 0.82, 0.55), (0.7, 1.0, 0.75),
                                (1.0, 0.55, 0.45)])
            broken = rng.random() < 0.45
            self.lamps.append(Lamp(x + 0.5, y + 0.5, color, broken))

        self.decor = []
        for x0, y0, w, h in rooms:
            for _ in range(rng.randint(1, 3)):
                x = x0 + rng.uniform(0.3, w - 0.3)
                y = y0 + rng.uniform(0.3, h - 0.3)
                self.decor.append((rng.choice(["barrel", "chair", "bodybag"]),
                                   x, y))

        self.explored = np.zeros((size, size), bool)
        self._fields = {}

    # ------------------------------------------------------------
    # queries
    # ------------------------------------------------------------

    def is_solid(self, x, y):
        ix, iy = int(math.floor(x)), int(math.floor(y))
        if ix < 0 or iy < 0 or ix >= self.size or iy >= self.size:
            return True
        return self.solid[iy][ix]

    def open_neighbours(self, x, y):
        count = 0
        for dx, dy in DIRS:
            nx, ny = x + dx, y + dy
            if 0 <= nx < self.size and 0 <= ny < self.size and \
                    not self.solid[ny][nx]:
                count += 1
        return count

    def bfs(self, tx, ty):
        size = self.size
        dist = [[-1] * size for _ in range(size)]
        if self.solid[ty][tx]:
            return dist
        dist[ty][tx] = 0
        queue = deque([(tx, ty)])
        solid = self.solid
        while queue:
            x, y = queue.popleft()
            d = dist[y][x] + 1
            for dx, dy in DIRS:
                nx, ny = x + dx, y + dy
                if not solid[ny][nx] and dist[ny][nx] < 0:
                    dist[ny][nx] = d
                    queue.append((nx, ny))
        return dist

    def field(self, tx, ty):
        key = (tx, ty)
        f = self._fields.get(key)
        if f is None:
            if len(self._fields) > 64:
                self._fields.clear()
            f = self.bfs(tx, ty)
            self._fields[key] = f
        return f

    def path_dist(self, x0, y0, x1, y1):
        f = self.field(int(x1), int(y1))
        d = f[int(y0)][int(x0)]
        return d if d >= 0 else 999

    def next_step(self, cx, cy, tx, ty):
        """Neighbour cell of (cx, cy) one step closer to (tx, ty)."""
        f = self.field(tx, ty)
        best = None
        best_d = f[cy][cx] if f[cy][cx] >= 0 else 10 ** 6
        for dx, dy in DIRS:
            nx, ny = cx + dx, cy + dy
            d = f[ny][nx]
            if d >= 0 and d < best_d:
                best_d = d
                best = (nx, ny)
        return best

    def los(self, x0, y0, x1, y1):
        dx = x1 - x0
        dy = y1 - y0
        dist = math.hypot(dx, dy)
        steps = int(dist / 0.2) + 1
        solid = self.solid
        for i in range(1, steps):
            t = i / steps
            x = int(x0 + dx * t)
            y = int(y0 + dy * t)
            if solid[y][x]:
                return False
        return True

    def random_cell_near(self, x, y, radius):
        cells = [c for c in self.open_cells
                 if abs(c[0] - x) + abs(c[1] - y) <= radius]
        return self.rng.choice(cells) if cells else self.rng.choice(
            self.open_cells)

    def far_cell(self, x, y, fraction=0.6):
        d = self.field(int(x), int(y))
        cells = [c for c in self.open_cells if d[c[1]][c[0]] >= 0]
        far = max(d[c[1]][c[0]] for c in cells)
        pool = [c for c in cells if d[c[1]][c[0]] >= far * fraction]
        return self.rng.choice(pool)
