import math
import os
import sys
import time

import numpy as np
import pygame

width, height = 960, 760
FontSize = 10
fps = 1000
pause = 10.0
duration = 10.0 + pause
message = "let it bloom "
typed = "bloom()"
ramp = ".:;=+*xo%#&@"
glitch = "01<>{}[]#$%&*+=?!ABXZ"
background = (0, 0, 0)
elevation = math.radians(55)
scale = 265
CenterY = height * 0.56
lamp = np.array([-0.45, -0.75, 0.9])

layers = [
    (6, 1.00, 0.34, 80, 2.0, 5.2, 0.70, 0.00, 1.00),
    (6, 0.80, 0.30, 58, 2.3, 5.5, 0.50, math.pi / 6, 0.95),
    (5, 0.62, 0.27, 40, 2.6, 5.8, 0.35, 0.30, 0.90),
    (4, 0.46, 0.24, 26, 2.9, 6.1, 0.20, 0.90, 0.85),
]
BlowStart = 7.6 + pause

record = "--record" in sys.argv
folder = "frames3d"
if record:
    os.makedirs(folder, exist_ok=True)

pygame.init()
screen = pygame.display.set_mode((width, height))
pygame.display.set_caption("blue_flower.py")
font = pygame.font.SysFont("consolas,menlo,dejavusansmono,liberationmono,couriernew", FontSize, bold=True)
CellWidth, CellHeight = font.size("M")
columns, rows = width // CellWidth, height // CellHeight

RampChars = np.array(list(ramp))
letters = np.array([c for c in message if c != " "])
MessageGrid = np.array([[message[(r * columns + c) % len(message)] for c in range(columns)]
                     for r in range(rows)])
rng = np.random.default_rng(11)
settle = 0.12 + rng.random((rows, columns)) * 0.5

def smooth(a, b, x):
    k = np.clip((x - a) / (b - a), 0.0, 1.0)
    return k * k * (3 - 2 * k)

rings, spokes = 64, 45
uu = np.linspace(0, 1, rings)[None, :, None]
vv = np.linspace(-1, 1, spokes)[None, None, :]

pet = {k: [] for k in ("theta", "L", "W", "open", "t0", "t1", "curl", "tint", "delay")}
for li, (n, length, Wd, op, t0, t1, curl, az, tint) in enumerate(layers):
    for k in range(n):
        pet["theta"].append(az + 2 * math.pi * k / n + rng.uniform(-0.08, 0.08))
        pet["L"].append(length * rng.uniform(0.95, 1.05))
        pet["W"].append(Wd)
        pet["open"].append(math.radians(op))
        pet["t0"].append(t0 + rng.uniform(-0.1, 0.1))
        pet["t1"].append(t1)
        pet["curl"].append(curl)
        pet["tint"].append(tint * rng.uniform(0.8, 1.1))
        pet["delay"].append(BlowStart + 0.22 * li + rng.uniform(0, 0.35))
pet = {k: np.array(v) for k, v in pet.items()}
points = len(pet["theta"])
PetalPoints = points * rings * spokes

jitter = rng.normal(size=(PetalPoints, 3)) * np.array([0.6, 0.6, 0.9])
tags = rng.integers(0, 10_000, PetalPoints)

stops = np.array([[0.03, 0.10, 0.62], [0.06, 0.30, 1.00], [0.28, 0.60, 1.00], [0.78, 0.90, 1.00]])
cu = np.linspace(0, 1, rings) * (len(stops) - 1)
i0 = np.minimum(cu.astype(int), len(stops) - 2)
fr = (cu - i0)[:, None]
StripColor = stops[i0] * (1 - fr) + stops[i0 + 1] * fr
PetalColor = (StripColor[None, :, None, :] * pet["tint"][:, None, None, None]
        * np.ones((1, 1, spokes, 1))).reshape(-1, 3)

occlusion = ((0.25 + 0.75 * np.linspace(0, 1, rings) ** 0.8)[None, :, None]
      * (1 - 0.35 * np.abs(np.linspace(-1, 1, spokes)) ** 3)[None, None, :]
      * np.ones((points, 1, 1))).reshape(-1)

seeds = 2600
kk = np.arange(seeds)
SeedRadius = np.sqrt((kk + 0.5) / seeds)
SeedAngle = kk * 2.39996323
SeedJitter = rng.normal(size=(seeds, 3)) * np.array([0.5, 0.5, 0.9])
SeedTags = rng.integers(0, 10_000, seeds)
SeedColor = np.array([1.0, 0.85, 0.35]) * (1 - SeedRadius[:, None]) + np.array([1.0, 0.45, 0.08]) * SeedRadius[:, None]
SeedDelay = BlowStart + 1.15

def petals(t):
    prog = smooth(pet["t0"], pet["t1"], t)
    alpha = np.radians(6) + (pet["open"] - np.radians(6)) * prog
    phi = alpha[:, None, None] * (0.25 + 0.75 * uu) + (pet["curl"] * prog)[:, None, None] * uu ** 2
    du = 1 / (rings - 1)
    Lr = pet["L"][:, None, None]
    rho = np.cumsum(np.sin(phi), axis=1) * du * Lr
    z = np.cumsum(np.cos(phi), axis=1) * du * Lr
    w = pet["W"][:, None, None] * np.sin(np.pi * uu ** 1.6) ** 0.7
    OffSide = vv * w
    OffNormal = 0.55 * vv ** 2 * w
    rotation = 0.04 + rho - OffNormal * np.cos(phi)
    zs = z + OffNormal * np.sin(phi)
    th = pet["theta"][:, None, None]
    x = rotation * np.cos(th) - OffSide * np.sin(th)
    y = rotation * np.sin(th) + OffSide * np.cos(th)
    pts = np.stack(np.broadcast_arrays(x, y, zs), axis=-1)
    n = np.cross(np.gradient(pts, axis=1), np.gradient(pts, axis=2))
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9
    delay = np.repeat(pet["delay"], rings * spokes)
    return pts.reshape(-1, 3), n.reshape(-1, 3), delay

def centre(t):
    rc = 0.17 * smooth(3.0, 5.5, t)
    r = SeedRadius * rc
    pts = np.stack([r * np.cos(SeedAngle), r * np.sin(SeedAngle), 0.10 + 0.10 * (1 - SeedRadius ** 2) * smooth(3, 5.5, t)], -1)
    n = np.stack([np.cos(SeedAngle) * SeedRadius * 0.7, np.sin(SeedAngle) * SeedRadius * 0.7, np.ones(seeds)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return pts, n

CamDir = np.array([0.0, -math.cos(elevation), math.sin(elevation)])
CamUp = np.array([0.0, math.sin(elevation), math.cos(elevation)])
beam = lamp / np.linalg.norm(lamp)
halfway = (beam + CamDir) / np.linalg.norm(beam + CamDir)
wind = np.array([1.7, 0.0, 0.75])

def rasterize(t):
    pp, pn, pdelay = petals(t)
    cp, cn = centre(t)
    pos = np.concatenate([pp, cp])
    nrm = np.concatenate([pn, cn])
    col = np.concatenate([PetalColor, SeedColor])
    delay = np.concatenate([pdelay, np.full(seeds, SeedDelay)])
    jit = np.concatenate([jitter, SeedJitter])
    ao = np.concatenate([occlusion, np.ones(seeds)])
    pid = np.concatenate([tags, SeedTags])

    s = smooth(0.9, 2.6, t) * (1 + 0.02 * math.sin(2 * math.pi * (t - 6) / 2.4) * smooth(6, 6.8, t))
    if s <= 0:
        return None
    pos = pos * s

    yaw = 0.4 + 0.32 * t
    cosyaw, sinyaw = math.cos(yaw), math.sin(yaw)
    rot = np.array([[cosyaw, -sinyaw, 0], [sinyaw, cosyaw, 0], [0, 0, 1]])
    pos = pos @ rot.T
    nrm = nrm @ rot.T

    tau = np.maximum(0.0, t - delay)

    split = np.maximum(0.0, tau - 0.3)
    pos = pos + wind * (tau ** 2)[:, None] * 1.5 + jit * (split ** 1.5 * 0.9)[:, None]
    pos[:, 2] += 0.1 * np.sin(tau * 5 + pid % 7) * split
    keep = (split == 0) | (pid % 9 == 0)
    fade = np.clip(1 - tau / 1.5, 0, 1) * keep
    flying = split > 0

    depth = pos @ CamDir
    facing = nrm @ CamDir
    nrm = np.where((facing < 0)[:, None], -nrm, nrm)
    facing = np.abs(facing)
    diff = np.maximum(nrm @ beam, 0)
    spec = np.maximum(nrm @ halfway, 0) ** 24
    lum = (0.25 + 0.95 * diff + 0.3 * (1 - facing) ** 2) * (0.35 + 0.65 * ao)
    dof = 0.55 + 0.45 * np.clip((depth + 0.8) / 1.6, 0, 1)
    rgb = (col * lum[:, None] * 1.2 + 0.45 * spec[:, None]) * (dof * fade)[:, None]
    light = np.clip((lum + 0.45 * spec) * dof * fade, 0, 1)

    k = 5.0 / (5.0 - depth)
    sx = pos[:, 0] * k
    sy = (pos @ CamUp) * k
    c = ((width / 2 + sx * scale) / CellWidth).astype(int)
    r = ((CenterY - sy * scale) / CellHeight).astype(int)
    ok = (c >= 0) & (c < columns) & (r >= 0) & (r < rows) & (fade > 0)
    idx = np.nonzero(ok)[0]
    ids = r[idx] * columns + c[idx]
    order = np.argsort(-depth[idx], kind="stable")
    used, first = np.unique(ids[order], return_index=True)
    winners = idx[order[first]]

    Lg = np.zeros(rows * columns)
    Cg = np.zeros((rows * columns, 3))
    Dg = np.full(rows * columns, -3.0)
    Fg = np.zeros(rows * columns, bool)
    Pg = np.zeros(rows * columns, int)
    Lg[used] = light[winners]
    Cg[used] = rgb[winners]
    Dg[used] = depth[winners]
    Fg[used] = flying[winners]
    Pg[used] = pid[winners]
    layout = (rows, columns)
    return Lg.reshape(layout), Cg.reshape(layout + (3,)), Dg.reshape(layout), Fg.reshape(layout), Pg.reshape(layout)

def EdgeChars(filled, depths):

    field = np.where(filled, depths, -3.0)
    Fp = np.pad(field, 1, constant_values=-3.0)
    neighbors = [Fp[1:-1, 2:], Fp[1:-1, :-2], Fp[2:, 1:-1], Fp[:-2, 1:-1]]
    jump = np.max([np.abs(field - neighbor) for neighbor in neighbors], axis=0)
    edge = filled & (jump > 0.35) & ((jump > 2.0) | (field >= np.max(neighbors, axis=0)))
    gx = (Fp[1:-1, 2:] - Fp[1:-1, :-2]) / CellWidth
    gy = (Fp[2:, 1:-1] - Fp[:-2, 1:-1]) / CellHeight
    a = np.degrees(np.arctan2(-gx, -gy)) % 180
    slashes = np.select([(a < 22.5) | (a >= 157.5), a < 67.5, a < 112.5], ["-", "/", "|"], "\\")
    return edge, slashes

def TextLayer(t, gen):

    row = int(CenterY / CellHeight)
    out = []
    blink = (t * 2.2) % 1 < 0.55
    if t < 0.3:
        if blink:
            out.append(("_", columns // 2, row, (220, 230, 255)))
    elif t < 0.85:
        n = int((t - 0.3) / 0.55 * len(typed)) + 1
        s = typed[:n] + "_"
        left = columns // 2 - len(typed) // 2
        for i, letter in enumerate(s):
            out.append((letter, left + i, row, (220, 230, 255)))
    elif t < 1.3:
        f = 1 - (t - 0.85) / 0.45
        left = columns // 2 - len(typed) // 2
        for i, letter in enumerate(typed):
            if gen.random() < 0.6:
                letter = glitch[gen.integers(len(glitch))]
            if gen.random() < f:
                v = int(255 * f)
                out.append((letter, left + i, row, (int(v * 0.5), int(v * 0.8), v)))
    elif t > 9.35 + pause and blink:
        out.append(("_", columns // 2, row, (220, 230, 255)))
    return out

cache = {}

def glyph(letter, rgb):
    key = (letter, rgb)
    s = cache.get(key)
    if s is None:
        s = font.render(letter, True, rgb)
        cache[key] = s
    return s

def main():
    gen = np.random.default_rng(5)
    FirstOn = np.full((rows, columns), np.inf)
    start = time.perf_counter()
    frame = 0
    previous = 0.0
    clock = pygame.time.Clock()

    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                pygame.quit()
                return
            if e.type == pygame.KEYDOWN and e.key == pygame.K_SPACE:
                start = time.perf_counter()

        t = frame / fps if record else (time.perf_counter() - start) % duration
        if t < previous:
            FirstOn[:] = np.inf
        previous = t

        screen.fill(background)
        blits = []
        res = rasterize(t)
        if res is not None:
            Lg, Cg, Dg, Fg, Pg = res
            filled = Lg > 0.03
            edge, slashes = EdgeChars(filled, Dg)
            edge &= ~Fg

            chars = RampChars[np.clip((Lg * (len(ramp) - 1)).astype(int), 0, len(ramp) - 1)]
            chars = np.where(Lg > 0.86, MessageGrid, chars)
            chars = np.where(edge, slashes, chars)
            chars = np.where(Fg, letters[Pg % len(letters)], chars)

            hues = np.where(edge[..., None], Cg * 1.25 + 0.06, Cg)

            if t < 5.5:
                FirstOn[filled & np.isinf(FirstOn)] = t
                FirstOn[~filled] = np.inf
                glitching = filled & ((t - FirstOn) < settle)
                hues = np.where(glitching[..., None], hues * 0.5 + 0.45, hues)
            else:
                glitching = np.zeros_like(filled)

            hues = (np.clip(hues, 0, 1) * 255 // 10 * 10).astype(int)
            RowIdx, ColIdx = np.nonzero(filled)
            for rr, cc in zip(RowIdx.tolist(), ColIdx.tolist()):
                letter = glitch[gen.integers(len(glitch))] if glitching[rr, cc] else chars[rr, cc]
                if letter == " ":
                    continue
                rgb = (int(hues[rr, cc, 0]), int(hues[rr, cc, 1]), int(hues[rr, cc, 2]))
                if rgb == (0, 0, 0):
                    continue
                blits.append((glyph(letter, rgb), (cc * CellWidth, rr * CellHeight)))

        for letter, cc, rr, rgb in TextLayer(t, gen):
            blits.append((glyph(letter, rgb), (cc * CellWidth, rr * CellHeight)))
        screen.blits(blits, doreturn=False)

        for div in (5, 18):
            small = pygame.transform.smoothscale(screen, (width // div, height // div))
            screen.blit(pygame.transform.smoothscale(small, (width, height)), (0, 0),
                        special_flags=pygame.BLEND_ADD)

        pygame.display.flip()

        if record:
            pygame.image.save(screen, f"{folder}/f_{frame:04d}.png")
            if frame + 1 >= int(duration * fps):
                print("@k30d")
                pygame.quit()
                return
        else:
            clock.tick(60)
        frame += 1

if __name__ == "__main__":
    main()
