"""
HOLLOW - numpy raycasting renderer.

All rays are cast in parallel with a vectorised DDA.  Walls, floors and
ceilings are textured per pixel; sprites are depth-tested against the
wall z-buffer; then every pixel is lit by the flashlight cone, ambient
light and coloured point lights (lamps, flares, fuses) with distance
fog.  Finally film grain, vignette and sanity distortion are applied.
"""

import math

import numpy as np
import pygame

from config import RW, RH, PROJ, TEX, MAX_STEPS, SPRITE_MAX_DEPTH

F32 = np.float32


class SpriteInstance:

    __slots__ = ("x", "y", "art", "owner", "drawn", "scr_x", "depth",
                 "lift", "pixels")

    def __init__(self, x, y, art, owner=None, lift=None):
        self.x = x
        self.y = y
        self.art = art
        self.owner = owner
        self.lift = art.lift if lift is None else lift
        self.drawn = False
        self.scr_x = 0.0
        self.depth = 0.0
        self.pixels = 0


class View:
    """Everything the renderer needs for one frame."""

    def __init__(self):
        self.x = self.y = 0.0
        self.dx, self.dy = 1.0, 0.0
        self.plx, self.ply = 0.0, 0.72
        self.cam_h = 0.5
        self.pitch = 0.0
        self.flash = 0.0
        self.flash_range = 7.0
        self.flash_tint = (1.0, 0.93, 0.8)
        self.sway = (0.0, 0.0)
        self.ambient = 0.05
        self.ambient_tint = (0.75, 0.85, 0.8)
        self.lights = []
        self.sprites = []
        self.fog = 0.09
        self.distort = 0.0
        self.desat = 0.0
        self.red = 0.0
        self.grain = 1.0
        self.time = 0.0
        self.dark = 0.0


class Renderer:

    def __init__(self, art):
        # one flat texture atlas: walls, then floors, then ceilings
        texel = TEX * TEX
        self.floor_off = art.walls.shape[0] * texel
        self.ceil_off = self.floor_off + art.floors.shape[0] * texel
        self.atlas = np.concatenate([art.walls.reshape(-1, 3),
                                     art.floors.reshape(-1, 3),
                                     art.ceils.reshape(-1, 3)]).astype(F32)
        self.atlas_em = np.concatenate([
            art.wall_em.ravel(),
            np.zeros(art.floors.shape[0] * texel + art.ceils.shape[0] * texel)
        ]).astype(F32)
        self.surface = pygame.Surface((RW, RH), 0, 32)
        self.shifts = self.surface.get_shifts()[:3]
        self.camx = ((2 * (np.arange(RW) + 0.5) / RW) - 1).astype(F32)
        self.rows = (np.arange(RH) + 0.5).astype(F32)
        self.zbuf = np.full(RW, 100.0, F32)
        self.hit_x = np.zeros(RW, np.int32)
        self.hit_y = np.zeros(RW, np.int32)

        # flashlight cone, twice the screen size so it can sway
        gx = (np.arange(RW * 2) - RW + 0.5)[:, None]
        gy = (np.arange(RH * 2) - RH + 0.5)[None, :]
        r = np.sqrt(gx * gx + gy * gy) / (RW * 0.30)
        beam = np.clip(1 - r * r, 0, 1) ** 1.6
        hot = np.clip(1 - (r * 2.4) ** 2, 0, 1) * 0.45
        spill = np.clip(1 - (r / 2.3) ** 2, 0, 1) * 0.12
        ring = np.exp(-((r - 0.95) / 0.06) ** 2) * 0.08
        self.flash = (beam + hot + spill + ring).astype(F32)

        vx = (np.arange(RW) - RW / 2 + 0.5)[:, None] / (RW / 2)
        vy = (np.arange(RH) - RH / 2 + 0.5)[None, :] / (RH / 2)
        self.vignette = np.clip(1.15 - 0.45 * (vx * vx + vy * vy), 0.25,
                                1.0).astype(F32)

        rng = np.random.default_rng(5)
        self.grain = [rng.normal(0, 7, (RW, RH)).astype(F32)
                      for _ in range(8)]
        self.grain_i = 0

    # ------------------------------------------------------------

    def cast(self, grid, px, py, rdx, rdy):
        H, W = grid.shape
        mapx = np.full(RW, int(px), np.int32)
        mapy = np.full(RW, int(py), np.int32)
        with np.errstate(divide="ignore"):
            ddx = np.where(rdx == 0, 1e30, np.abs(1.0 / rdx)).astype(F32)
            ddy = np.where(rdy == 0, 1e30, np.abs(1.0 / rdy)).astype(F32)
        stepx = np.where(rdx < 0, -1, 1).astype(np.int32)
        stepy = np.where(rdy < 0, -1, 1).astype(np.int32)
        sdx = np.where(rdx < 0, (px - mapx) * ddx,
                       (mapx + 1.0 - px) * ddx).astype(F32)
        sdy = np.where(rdy < 0, (py - mapy) * ddy,
                       (mapy + 1.0 - py) * ddy).astype(F32)
        hit = np.zeros(RW, bool)
        side = np.zeros(RW, np.int8)
        for _ in range(MAX_STEPS):
            act = ~hit
            if not act.any():
                break
            go_x = sdx < sdy
            mx = act & go_x
            my = act & ~go_x
            sdx += ddx * mx
            mapx += stepx * mx
            sdy += ddy * my
            mapy += stepy * my
            side[mx] = 0
            side[my] = 1
            np.clip(mapx, 0, W - 1, out=mapx)
            np.clip(mapy, 0, H - 1, out=mapy)
            hit |= act & (grid[mapy, mapx] > 0)
        perp = np.where(side == 0, sdx - ddx, sdy - ddy)
        perp = np.maximum(perp, 0.02).astype(F32)
        return perp, side, mapx, mapy

    def plane_index(self, wx, wy, id_map, offset):
        H, W = id_map.shape
        ix = wx.astype(np.int32)
        iy = wy.astype(np.int32)
        np.clip(ix, 0, W - 1, out=ix)
        np.clip(iy, 0, H - 1, out=iy)
        tx = (wx * TEX).astype(np.int32) & (TEX - 1)
        ty = (wy * TEX).astype(np.int32) & (TEX - 1)
        idx = id_map[iy, ix]
        idx *= TEX
        idx += tx
        idx *= TEX
        idx += ty
        idx += offset
        return idx

    # ------------------------------------------------------------

    def render(self, view, level):
        grid = level.grid
        px, py = view.x, view.y
        rdx = (view.dx + view.plx * self.camx).astype(F32)
        rdy = (view.dy + view.ply * self.camx).astype(F32)

        perp, side, mapx, mapy = self.cast(grid, px, py, rdx, rdy)
        self.zbuf = perp
        self.hit_x = mapx
        self.hit_y = mapy
        tid = grid[mapy, mapx]

        wallx = np.where(side == 0, py + perp * rdy, px + perp * rdx)
        wallx -= np.floor(wallx)
        texx = (wallx * TEX).astype(np.int32)
        flip = ((side == 0) & (rdx > 0)) | ((side == 1) & (rdy < 0))
        texx = np.where(flip, TEX - 1 - texx, texx)
        np.clip(texx, 0, TEX - 1, out=texx)

        horizon = RH * 0.5 + view.pitch
        cam_h = view.cam_h
        lh = PROJ / perp
        top = horizon - lh * (1 - cam_h)
        bot = horizon + lh * cam_h
        Y = self.rows[None, :]
        T = top[:, None]
        wall = (Y >= T) & (Y < bot[:, None])
        ty = ((Y - T) * (TEX / lh)[:, None]).astype(np.int32)
        np.clip(ty, 0, TEX - 1, out=ty)
        wall_idx = ty + ((tid * TEX + texx) * TEX)[:, None]

        # floor + ceiling: texture index, depth and world position
        plane_idx = np.empty((RW, RH), np.int32)
        depth = np.empty((RW, RH), F32)
        need_pos = bool(view.lights)
        if need_pos:
            posx = np.empty((RW, RH), F32)
            posy = np.empty((RW, RH), F32)
        hrow = int(np.clip(math.ceil(horizon - 0.5), 0, RH))
        for floor_part in (True, False):
            if floor_part:
                if hrow >= RH:
                    continue
                sl = slice(hrow, RH)
                yv = self.rows[sl] - horizon
                dist = np.minimum(cam_h * PROJ / np.maximum(yv, 0.25), 40.0)
                id_map, off = level.floor_map, self.floor_off
            else:
                if hrow <= 0:
                    continue
                sl = slice(0, hrow)
                yv = horizon - self.rows[sl]
                dist = np.minimum((1 - cam_h) * PROJ / np.maximum(yv, 0.25),
                                  40.0)
                id_map, off = level.ceil_map, self.ceil_off
            dist = dist.astype(F32)
            wx = px + dist[None, :] * rdx[:, None]
            wy = py + dist[None, :] * rdy[:, None]
            plane_idx[:, sl] = self.plane_index(wx, wy, id_map, off)
            depth[:, sl] = dist[None, :]
            if need_pos:
                posx[:, sl] = wx
                posy[:, sl] = wy

        idx = np.where(wall, wall_idx, plane_idx)
        rgb = self.atlas.take(idx, axis=0)
        emis = self.atlas_em.take(idx)
        depth = np.where(wall, perp[:, None], depth)
        if need_pos:
            posx = np.where(wall, (px + perp * rdx)[:, None], posx)
            posy = np.where(wall, (py + perp * rdy)[:, None], posy)
        else:
            posx = posy = None
        shade = np.where(wall & (side[:, None] == 1), F32(0.7), F32(1.0))

        self.draw_sprites(view, rgb, depth, posx, posy, emis, horizon)

        # ---------------- lighting ----------------
        fade = np.exp(depth * F32(-view.fog))
        fade *= self.vignette
        if view.dark > 0:
            fade *= F32(1.0 - view.dark)
        fade *= shade
        # lighting is done per colour plane (fast outer-axis numpy ops)
        at = view.ambient_tint
        amb = view.ambient
        light = [fade * F32(amb * at[c]) for c in range(3)]

        if view.flash > 0:
            ox = int(np.clip(RW // 2 - view.sway[0], 0, RW))
            oy = int(np.clip(RH // 2 - view.sway[1], 0, RH))
            cone = self.flash[ox:ox + RW, oy:oy + RH]
            inv_r2 = F32(1.0 / (view.flash_range * view.flash_range))
            fl = cone * fade
            fl /= 1.0 + depth * depth * inv_r2
            fl *= F32(view.flash)
            ft = view.flash_tint
            for c in range(3):
                light[c] += fl * F32(ft[c])

        for lx, ly, li, lc, lr in view.lights:
            d2 = (posx - F32(lx)) ** 2
            d2 += (posy - F32(ly)) ** 2
            inv = F32(1.0 / (lr * lr))
            contrib = np.clip(1.0 - d2 * (inv / 9.0), 0.0, 1.0)
            contrib /= 1.0 + d2 * inv
            contrib *= fade
            for c in range(3):
                light[c] += contrib * F32(li * lc[c])

        out = []
        for c in range(3):
            light[c] += emis
            out.append(rgb[..., c] * light[c])

        # ---------------- post effects ----------------
        if view.desat > 0:
            lum = (out[0] + out[1] + out[2]) * F32(view.desat / 3.0)
            keep = F32(1.0 - view.desat)
            for c in range(3):
                out[c] *= keep
                out[c] += lum
        if view.red > 0:
            out[0] *= F32(1 + view.red)
            out[1] *= F32(1 - view.red * 0.4)
            out[2] *= F32(1 - view.red * 0.4)

        if view.distort > 0:
            t = view.time
            off = (np.sin(self.rows * 0.11 + t * 3.0) * view.distort * 6 +
                   np.sin(self.rows * 0.37 + t * 7.0) * view.distort * 2)
            idx = (np.arange(RW)[:, None] + off[None, :].astype(np.int32)) % RW
            cols = np.arange(RH)[None, :]
            shift = int(1 + view.distort * 3)
            out = [o[idx, cols] for o in out]
            out[0] = np.roll(out[0], shift, axis=0)
            out[2] = np.roll(out[2], -shift, axis=0)

        self.grain_i = (self.grain_i + 1) % len(self.grain)
        grain = self.grain[self.grain_i] * F32(view.grain)
        packed = None
        for c, shift in enumerate(self.shifts):
            ch = out[c]
            ch += grain
            np.clip(ch, 0, 255, out=ch)
            val = ch.astype(np.uint32) << np.uint32(shift)
            packed = val if packed is None else (packed | val)
        pygame.surfarray.blit_array(self.surface, packed)
        return self.surface

    # ------------------------------------------------------------

    def draw_sprites(self, view, rgb, depth, posx, posy, emis, horizon):
        px, py = view.x, view.y
        dx, dy = view.dx, view.dy
        plx, ply = view.plx, view.ply
        det = plx * dy - dx * ply
        if abs(det) < 1e-9:
            return
        inv = 1.0 / det
        cam_h = view.cam_h

        items = []
        for s in view.sprites:
            s.drawn = False
            s.pixels = 0
            sx = s.x - px
            sy = s.y - py
            tz = inv * (-ply * sx + plx * sy)
            if tz < 0.15 or tz > SPRITE_MAX_DEPTH:
                continue
            tx = inv * (dy * sx - dx * sy)
            items.append((tz, tx, s))
        items.sort(key=lambda item: -item[0])

        zbuf = self.zbuf
        for tz, tx, s in items:
            art = s.art
            scr_x = RW * 0.5 * (1 + tx / tz)
            h = PROJ * art.height / tz
            w = h * art.aspect
            bottom = horizon + PROJ * (cam_h - s.lift) / tz
            top = bottom - h
            x0 = scr_x - w / 2
            xa = max(0, int(x0))
            xb = min(RW, int(x0 + w) + 1)
            ya = max(0, int(top))
            yb = min(RH, int(bottom) + 1)
            if xa >= xb or ya >= yb:
                continue
            vis = tz < zbuf[xa:xb]
            if not vis.any():
                continue
            u = ((np.arange(xa, xb) + 0.5 - x0) / w * art.tw).astype(np.int32)
            v = ((np.arange(ya, yb) + 0.5 - top) / h * art.th).astype(np.int32)
            np.clip(u, 0, art.tw - 1, out=u)
            np.clip(v, 0, art.th - 1, out=v)
            uu = u[:, None]
            vv = v[None, :]
            mask = art.alpha[uu, vv] & vis[:, None]
            count = int(mask.sum())
            if count == 0:
                continue
            sub = rgb[xa:xb, ya:yb]
            sub[mask] = art.rgb[uu, vv][mask]
            depth[xa:xb, ya:yb][mask] = tz
            if posx is not None:
                posx[xa:xb, ya:yb][mask] = s.x
                posy[xa:xb, ya:yb][mask] = s.y
            if art.em is not None:
                emis[xa:xb, ya:yb][mask] = art.em[uu, vv][mask]
            s.drawn = True
            s.scr_x = scr_x
            s.depth = tz
            s.pixels = count
