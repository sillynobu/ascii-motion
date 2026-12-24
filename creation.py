import math
import os
import sys
import time

print("renderer from art by @sillynobu", flush=True)
os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"

import numpy as np
import pygame

width, height = 1280, 720
FontSize = 7
fps = 1000
pause = 10.0
message = "creation "
typed = "genesis()"
ramp = ".:;-=+*xo%#&@"
glitch = "01<>{}[]#$%&*+=?!ABXZ"
background = (0, 0, 0)
scale = 215
CenterY = height * 0.50
distance = 4.2
lamp = np.array([-0.5, 0.75, 0.45])
arrival, ReachTime = 4.6, 5.6
touch = ReachTime + pause
blast = touch + 0.9
duration = blast + 2.6

here = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
source = os.path.join(here, "creation_ref.png")
pixels = 270
bulge = 0.32
AdamTip, GodTip = (860, 595), (1070, 575)

AdamStops = [(89, 61, 43), (108, 79, 59), (122, 91, 68), (137, 105, 82), (160, 128, 105),
              (178, 147, 126), (189, 158, 138), (198, 168, 148), (211, 184, 166)]
GodStops = [(103, 75, 58), (121, 94, 76), (135, 108, 88), (149, 121, 101), (163, 135, 115),
             (179, 151, 132), (194, 166, 149), (204, 177, 160), (214, 187, 171)]
SparkStops = [(255, 190, 110), (255, 235, 200), (255, 250, 240)]
hot = np.array([1.0, 0.95, 0.86])

record = "--record" in sys.argv
folder = "frames_hand"
if record:
    os.makedirs(folder, exist_ok=True)

pygame.init()
screen = pygame.display.set_mode((width, height))
pygame.display.set_caption("gods_hand.py")
font = pygame.font.SysFont("consolas,menlo,dejavusansmono,liberationmono,couriernew", FontSize, bold=True)
CellWidth, CellHeight = font.size("M")
columns, rows = width // CellWidth, height // CellHeight

charset = sorted(set(ramp + glitch + message + "-/|\\"))
code = {c: i for i, c in enumerate(charset)}


def encode(s):
    return np.array([code[c] for c in s])


RampCodes, GlitchCodes, EdgeCodes = encode(ramp), encode(glitch), encode("-/|\\")
LetterCodes = encode(message.replace(" ", ""))
RowGrid, ColGrid = np.indices((rows, columns))
MessageGrid = encode(message)[(RowGrid * columns + ColGrid) % len(message)]
space = code[" "]
places = [(c * CellWidth, r * CellHeight) for r in range(rows) for c in range(columns)]
rng = np.random.default_rng(11)
settle = 0.12 + rng.random((rows, columns)) * 0.5


def smooth(a, b, x):
    k = np.clip((x - a) / (b - a), 0.0, 1.0)
    return k * k * (3 - 2 * k)


def rotz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def rotx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def roty(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def SkinRamp(stops, n=256):
    pos = np.concatenate([[0.0], np.linspace(0.15, 1.0, len(stops))])
    palette = np.concatenate([[[0, 0, 0]], np.array(stops) / 255])
    x = np.linspace(0, 1, n)
    return np.stack([np.interp(x, pos, palette[:, i]) for i in range(3)], -1)


skin = np.stack([SkinRamp(AdamStops), SkinRamp(GodStops), SkinRamp(SparkStops)])


def BoxBlur(a, rx, ry):
    p = np.pad(a, ((ry, ry), (rx, rx)), mode="edge")
    c = np.zeros((p.shape[0] + 1, p.shape[1] + 1))
    c[1:, 1:] = p.cumsum(0).cumsum(1)
    return (c[2 * ry + 1:, 2 * rx + 1:] - c[:-2 * ry - 1, 2 * rx + 1:]
            - c[2 * ry + 1:, :-2 * rx - 1] + c[:-2 * ry - 1, :-2 * rx - 1]) / ((2 * rx + 1) * (2 * ry + 1))


ink = pygame.surfarray.array3d(pygame.image.load(source)).transpose(1, 0, 2).mean(-1) / 255
PicHeight, PicWidth = ink.shape
density = BoxBlur(ink, 3, 6)
mask = density > 0.05
shading = np.clip(BoxBlur(ink, 4, 10) / np.percentile(density[mask], 97), 0, 1) ** 0.8
shading *= smooth(0, 220, np.arange(PicWidth)) * smooth(0, 220, PicWidth - np.arange(PicWidth))
puff = BoxBlur(BoxBlur(mask.astype(float), 12, 12), 12, 12)
relief = np.sqrt(np.clip(puff, 0, 1)) * mask * bulge
gy, gx = np.gradient(relief)
normal = np.stack([-gx * pixels, gy * pixels, np.ones_like(relief)], -1)
normal /= np.linalg.norm(normal, axis=-1, keepdims=True)

ys, xs = np.nonzero(mask[::3, ::2])
ys, xs = ys * 3, xs * 2
middle = (AdamTip[0] + GodTip[0]) / 2
order = np.argsort(xs > middle, kind="stable")
ys, xs = ys[order], xs[order]
god = xs > middle
sides = (slice(0, int((~god).sum())), slice(int((~god).sum()), len(xs)))


def world(x, y):
    return np.stack([(np.asarray(x) - PicWidth / 2) / pixels, (PicHeight / 2 - np.asarray(y)) / pixels], -1)


points = np.concatenate([world(xs, ys), relief[ys, xs][:, None]], -1)
normals = normal[ys, xs]
shade = shading[ys, xs]
del ink, density, puff, relief, gx, gy, normal, shading
pivots = np.array([[*world(0, 750), 0.0], [*world(PicWidth, 420), 0.0]])
fingertips = np.array([[*world(*AdamTip), 0.05], [*world(*GodTip), 0.05]])

fingers = [(0, (796, 582), (866, 598), 22),
           (0, (772, 592), (772, 665), 40),
           (0, (681, 598), (681, 665), 44),
           (1, (1215, 575), (1060, 577), 30),
           (1, (1248, 705), (1248, 825), 46),
           (1, (1328, 722), (1328, 812), 28)]
FingerPoints = []
taken = np.zeros(len(xs), bool)
for side, knuckle, tip, half in fingers:
    axis = np.subtract(tip, knuckle, dtype=float)
    length = np.linalg.norm(axis)
    axis /= length
    along = (xs - knuckle[0]) * axis[0] + (ys - knuckle[1]) * axis[1]
    across = (xs - knuckle[0]) * axis[1] - (ys - knuckle[1]) * axis[0]
    inside = (god == bool(side)) & ~taken & (along >= 0) & (along <= 1.25 * length) & (np.abs(across) <= half)
    taken |= inside
    FingerPoints.append((np.nonzero(inside)[0], np.clip(along[inside] / length, 0, 1), np.array([*world(*knuckle), 0.0])))
assert all(len(i) > 50 for i, _, _ in FingerPoints), "a finger region found no points in the picture"
pointers = (0, 3)


def bend(v, a, b):
    ca, sa, cb, sb = np.cos(a), np.sin(a), np.cos(b), np.sin(b)
    lifted = v[..., 1] * cb - v[..., 2] * sb
    return np.stack([v[..., 0] * ca - lifted * sa, v[..., 0] * sa + lifted * ca, v[..., 1] * sb + v[..., 2] * cb], -1)


def FingerPose(t, reach):
    hold = float(smooth(ReachTime, ReachTime + 1.0, t)) * (1 - float(smooth(touch, touch + 0.5, t)))
    PulseAdam = max(0.0, math.sin(2 * math.pi * (t - ReachTime) / 4.4)) ** 3 * hold
    PulseGod = max(0.0, math.sin(2 * math.pi * (t - ReachTime - 2.2) / 4.4)) ** 3 * hold
    final = float(smooth(touch, touch + 0.9, t))
    sway = lambda phase: 0.05 * math.sin(t * 1.3 + phase)
    return [(-0.20 + 0.32 * reach + 0.10 * PulseAdam + 0.08 * final, 0.0),
            (-0.14 + 0.20 * reach + sway(0.0), -0.18 * (1 - reach)),
            (-0.08 + 0.10 * reach + sway(1.5), -0.10 * (1 - reach)),
            (0.75 * (1 - reach) + 0.12 * PulseGod - 0.05 * final, 0.0),
            (0.16 * (1 - reach) - sway(3.0), 0.12 * (1 - reach)),
            (0.10 * (1 - reach) - sway(4.5), 0.0)]


def curl(t, reach):
    moved, turned, tips = points.copy(), normals.copy(), fingertips.copy()
    for i, ((idx, w, knuckle), (a, b)) in enumerate(zip(FingerPoints, FingerPose(t, reach))):
        moved[idx] = bend(points[idx] - knuckle, a * w, b * w) + knuckle
        turned[idx] = bend(normals[idx], a * w, b * w)
        if i in pointers:
            side = pointers.index(i)
            tips[side] = bend(fingertips[side] - knuckle, a, b) + knuckle
    return moved, turned, tips

sparks = 500
SparkDirs = rng.normal(size=(sparks, 3))
SparkDirs /= np.linalg.norm(SparkDirs, axis=1, keepdims=True)
SparkRadii = np.abs(rng.normal(size=sparks)) * 0.5
who = np.concatenate([god.astype(int), np.full(sparks, 2)])
HandCount, total = len(points), len(who)
brightness = np.concatenate([shade, np.ones(sparks)])
SparkNormals = np.tile([0.0, 0.0, 1.0], (sparks, 1))
tags = rng.integers(0, 10_000, total)
jitter = rng.normal(size=(total, 3)) * np.array([0.8, 0.8, 0.6])


def SparkLevel(t):
    build = float(smooth(ReachTime, ReachTime + 2.5, t)) * (0.45 + 0.2 * math.sin(t * 7.3) * math.sin(t * 3.1))
    flare = 2.5 * float(smooth(touch + 0.3, blast, t))
    return (build + flare) * (1 - float(smooth(blast, blast + 0.8, t)))


def orbit(t):
    yaw = -0.4 * (1 - float(smooth(1.0, 6.0, t))) + 0.28 * math.sin(2 * math.pi * (t - 6) / 16) * float(smooth(5.0, 7.5, t))
    pitch = 0.10 * math.sin(t * 0.23)
    return rotx(pitch) @ roty(yaw)


def scene(t):
    reach = float(smooth(2.4, ReachTime, t))
    slide = 4.5 * (1 - float(smooth(1.0, arrival, t)))
    close = 0.22 * float(smooth(touch, touch + 0.9, t))
    moves = [(-0.05 * (1 - reach) + 0.010 * math.sin(t * 0.9), [-slide + close, 0.02 * math.sin(t * 1.1), 0]),
             (0.04 * (1 - reach) + 0.008 * math.sin(t * 0.8 + 1), [slide - close, 0.02 * math.sin(t + 2), 0])]
    moved, turned, BentTips = curl(t, reach)
    pos, nrm, tips = np.empty((total, 3)), np.empty((total, 3)), np.empty((2, 3))
    for side, (angle, shift) in enumerate(moves):
        rotation, part, pivot = rotz(angle), sides[side], pivots[side]
        pos[part] = (moved[part] - pivot) @ rotation.T + (pivot + shift)
        nrm[part] = turned[part] @ rotation.T
        tips[side] = (BentTips[side] - pivot) @ rotation.T + pivot + shift
    centre = tips.mean(0)
    level = SparkLevel(t)
    size = 0.07 * (1 + 6 * float(smooth(touch + 0.3, blast, t)) + 14 * float(smooth(blast, blast + 0.8, t)))
    twinkle = np.random.default_rng(int(t * 24)).random(sparks)
    pos[HandCount:] = centre + SparkDirs * (SparkRadii * twinkle * size)[:, None]
    nrm[HandCount:] = SparkNormals

    fade = np.full(total, float(smooth(1.0, 1.6, t)))
    flying = np.zeros(total, bool)
    if t > blast:
        delay = blast + 0.10 * np.abs(pos[:, 0] - centre[0])
        tau = np.maximum(0.0, t - delay)
        split = np.maximum(0.0, tau - 0.08)
        out = np.stack([np.sign(pos[:, 0] - centre[0]), np.full(total, 0.3), np.full(total, 0.35)], -1)
        pos = pos + out * (tau ** 2)[:, None] * 1.4 + jitter * (split ** 1.4 * 0.6)[:, None]
        fade = np.clip(1 - tau / 1.4, 0, 1) * ((split == 0) | (tags % 5 == 0))
        flying = split > 0
    fade[-sparks:] = np.clip(level * 3, 0, 1)
    flying[-sparks:] = True

    rotation = orbit(t)
    zoom = 1 + 0.10 * float(smooth(ReachTime, blast, t))
    return ((pos - centre) * zoom) @ rotation.T, nrm @ rotation.T, fade, flying, level, zoom


beam = lamp / np.linalg.norm(lamp)
halfway = (beam + [0.0, 0.0, 1.0]) / np.linalg.norm(beam + [0.0, 0.0, 1.0])


def rasterize(t):
    pos, nrm, fade, flying, level, zoom = scene(t)
    depth = pos[:, 2]
    k = distance / np.maximum(distance - depth, 0.1)
    c = np.floor((width / 2 + pos[:, 0] * k * scale) / CellWidth).astype(int)
    r = np.floor((CenterY - pos[:, 1] * k * scale) / CellHeight).astype(int)
    ok = ((nrm[:, 2] > -0.05) & (fade > 0) & (depth < distance - 0.3)
          & (c >= 0) & (c < columns) & (r >= 0) & (r < rows))
    idx = np.nonzero(ok)[0]
    ids = r[idx] * columns + c[idx]
    d = depth[idx]
    zbuf = np.full(rows * columns, -np.inf)
    np.maximum.at(zbuf, ids, d)
    front = d >= zbuf[ids]
    cell = np.full(rows * columns, -1)
    cell[ids[front]] = idx[front]
    used = np.nonzero(cell >= 0)[0]
    winners = cell[used]

    p, nrm, fade, depth = pos[winners], nrm[winners], fade[winners], depth[winners]
    facing = np.abs(nrm[:, 2])
    radius = np.linalg.norm(p, axis=1)
    spot = 1 / (1 + (radius / 3.2) ** 4)
    glow = level * 0.9 / (1 + (radius / zoom / 0.25) ** 2)
    glow[winners >= HandCount] = level * 1.4
    key = np.clip((nrm @ beam + 0.3) / 1.3, 0, 1)
    spec = np.maximum(nrm @ halfway, 0) ** 30
    rim = (1 - facing) ** 3
    s = (brightness[winners] * (0.55 + 0.85 * key) + 0.25 * rim + 0.2 * spec) * spot + glow
    base = skin[who[winners], (np.clip(s, 0, 1) * 255).astype(int)]
    rgb = (base + np.clip(s - 1, 0, 1)[:, None] * hot) * fade[:, None]
    light = np.clip(s, 0, 1) * fade

    n = rows * columns
    Lg, Cg, Dg = np.zeros(n), np.zeros((n, 3)), np.full(n, -3.0)
    Fg, Pg = np.zeros(n, bool), np.zeros(n, int)
    Lg[used], Cg[used], Dg[used], Fg[used], Pg[used] = light, rgb, depth, flying[winners], tags[winners]
    layout = (rows, columns)
    return Lg.reshape(layout), Cg.reshape(layout + (3,)), Dg.reshape(layout), Fg.reshape(layout), Pg.reshape(layout)


def EdgeChars(filled, depths):
    field = np.where(filled, depths, -3.0)
    Fp = np.pad(field, 1, constant_values=-3.0)
    neighbors = [Fp[1:-1, 2:], Fp[1:-1, :-2], Fp[2:, 1:-1], Fp[:-2, 1:-1]]
    jump = np.max([np.abs(field - neighbor) for neighbor in neighbors], axis=0)
    edge = filled & (jump > 0.28) & ((jump > 1.8) | (field >= np.max(neighbors, axis=0)))
    gx = (Fp[1:-1, 2:] - Fp[1:-1, :-2]) / CellWidth
    gy = (Fp[2:, 1:-1] - Fp[:-2, 1:-1]) / CellHeight
    a = np.degrees(np.arctan2(-gx, -gy)) % 180
    slashes = np.select([(a < 22.5) | (a >= 157.5), a < 67.5, a < 112.5], EdgeCodes[:3], EdgeCodes[3])
    return edge, slashes


def TextLayer(t, gen):
    row = int(CenterY / CellHeight)
    out = []
    blink = (t * 2.2) % 1 < 0.55
    left = columns // 2 - len(typed) // 2
    if t < 0.3:
        if blink:
            out.append(("_", columns // 2, row, (255, 236, 210)))
    elif t < 0.9:
        n = int((t - 0.3) / 0.6 * len(typed)) + 1
        for i, c in enumerate(typed[:n] + "_"):
            out.append((c, left + i, row, (255, 236, 210)))
    elif t < 1.3:
        f = 1 - (t - 0.9) / 0.4
        for i, c in enumerate(typed):
            if gen.random() < 0.6:
                c = glitch[gen.integers(len(glitch))]
            if gen.random() < f:
                v = int(255 * f)
                out.append((c, left + i, row, (v, int(v * 0.8), int(v * 0.62))))
    elif t > duration - 0.6 and blink:
        out.append(("_", columns // 2, row, (255, 236, 210)))
    return out


cache = {}


def glyph(c, rgb):
    key = (c, rgb)
    s = cache.get(key)
    if s is None:
        s = cache[key] = font.render(c, True, rgb)
    return s


glyphs = {}


def paint(k):
    rgb = tuple((k >> shift & 31) * 255 // 31 for shift in (10, 5, 0))
    glyphs[k] = font.render(charset[k >> 15], True, rgb)


class State:
    def __init__(self):
        self.gen = np.random.default_rng(5)
        self.FirstOn = np.full((rows, columns), np.inf)
        self.PrevLight = np.zeros((rows, columns))
        self.PrevColor = np.zeros((rows, columns, 3))


blend = 0.4


def draw(t, state):
    screen.fill(background)
    Lg, Cg, Dg, Fg, Pg = rasterize(t)
    filled = Lg > 0.03
    steady = filled & ~Fg & (state.PrevLight > 0.03)
    Lg = np.where(steady, (1 - blend) * Lg + blend * state.PrevLight, Lg)
    Cg = np.where(steady[..., None], (1 - blend) * Cg + blend * state.PrevColor, Cg)
    state.PrevLight, state.PrevColor = Lg, Cg
    edge, slashes = EdgeChars(filled, Dg)
    edge &= ~Fg
    chars = RampCodes[np.clip((Lg * (len(ramp) - 1)).astype(int), 0, len(ramp) - 1)]
    chars = np.where(Lg > 0.97, MessageGrid, chars)
    chars = np.where(edge, slashes, chars)
    chars = np.where(Fg, LetterCodes[Pg % len(LetterCodes)], chars)
    hues = np.where(edge[..., None], Cg * 1.15, Cg)
    if t < ReachTime:
        state.FirstOn[filled & np.isinf(state.FirstOn)] = t
        state.FirstOn[~filled] = np.inf
        glitching = filled & ~Fg & ((t - state.FirstOn) < settle)
        hues = np.where(glitching[..., None], hues * 0.5 + 0.45, hues)
        chars = np.where(glitching, GlitchCodes[state.gen.integers(len(GlitchCodes), size=chars.shape)], chars)
    q = (np.clip(hues, 0, 1) * 31 + 0.5).astype(int)
    keys = (chars << 15 | q[..., 0] << 10 | q[..., 1] << 5 | q[..., 2]).ravel()
    flat = np.nonzero((filled & (chars != space) & (q.sum(-1) > 0)).ravel())[0]
    wanted = keys[flat]
    for k in set(np.unique(wanted).tolist()) - glyphs.keys():
        paint(k)
    blits = [(glyphs[k], places[i]) for k, i in zip(wanted.tolist(), flat.tolist())]
    for c, x, y, col in TextLayer(t, state.gen):
        blits.append((glyph(c, col), (x * CellWidth, y * CellHeight)))
    screen.blits(blits, doreturn=False)

    soft = pygame.transform.smoothscale(screen, (width // 5, height // 5))
    wide = pygame.transform.smoothscale(soft, (width // 18, height // 18))
    soft.blit(pygame.transform.smoothscale(wide, soft.get_size()), (0, 0), special_flags=pygame.BLEND_ADD)
    screen.blit(pygame.transform.smoothscale(soft, (width, height)), (0, 0), special_flags=pygame.BLEND_ADD)


def main():
    state = State()
    start = time.perf_counter()
    frame, previous = 0, 0.0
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
            state = State()
        previous = t
        draw(t, state)
        pygame.display.flip()

        if record:
            pygame.image.save(screen, f"{folder}/f_{frame:04d}.png")
            if frame + 1 >= int(duration * fps):
                pygame.quit()
                return
        else:
            clock.tick(60)
        frame += 1


if __name__ == "__main__":
    main()
