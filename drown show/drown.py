#!/usr/bin/env python3
"""
DRONE SHOW  -  turn your photo into a night-sky drone light show.

    swarm launches  ->  vortex  ->  glowing sphere  ->  morphs into YOUR PORTRAIT
    (with rockets + crackling fireworks, twinkling stars, a city skyline, a camera sway
     and your NAME written in single-stroke drone letters BESIDE the portrait)
    Whole show lasts 16 seconds.

Usage
-----
    python drone_show.py                         # plays live; uses the photo in this folder
    python drone_show.py --photo me.jpg          # pick a specific photo
    python drone_show.py --name "VEDANT"         # write a name beside the portrait (default: JANVI)
    python drone_show.py --export show.mp4       # render a video file (1080x1920) instead
    python drone_show.py --help                  # all options

Controls (live window):  SPACE pause | R restart | F fullscreen | S screenshot | ESC quit
"""
import argparse
import colorsys
import glob
import math
import os
import shutil
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

HERE = os.path.dirname(os.path.abspath(__file__))
IMG_EXT = (".jpg", ".jpeg", ".jfif", ".png", ".webp", ".bmp", ".tif", ".tiff", ".gif")
AUDIO_EXT = (".mp3", ".wav", ".ogg", ".m4a", ".flac")

# ----------------------------------------------------------------------------
# Timeline (seconds)
# ----------------------------------------------------------------------------
SHOW_DURATION = 16.0    # total length of the show (seconds)
T_LAUNCH = 2.0          # drones rise from the ground into the swarm
T_VORTEX_END = 4.0      # swirling swarm
T_SPHERE_START = 4.0    # swarm -> sphere
T_SPHERE_FORMED = 6.0
T_SPHERE_END = 8.0      # sphere rotates
T_FACE_START = 8.0      # sphere -> portrait (+ drone-written text)
T_FACE_FORMED = 12.0    # portrait and text fully formed, then ~4 s of hold
FIREWORK_START = 0.8    # first rocket goes up after this many seconds
FIREWORK_BUSY = (3.5, 13.0)   # seconds during which fireworks are fast and dense
# >>> WINDOW SHAPE: change this to make the window wider/narrower (width / height) <<<
#     9/16 = tall phone-style (default)   1.0 = square   4/3 = wide   16/9 = very wide (landscape)
WINDOW_ASPECT = 16 / 9
CAM_D = 2.3             # camera distance (perspective strength)

WARM = np.array([1.0, 0.80, 0.70], np.float32)
NAME_COLOR = np.array([255, 226, 168], np.float32) / 255   # warm golden-white drone lights
DEFAULT_TEXT = "Janvi"
TEXT_HEIGHT = 0.22      # letter height in world units (portrait is ~1.18 tall)
TEXT_MIN_SCALE = 0.55   # letters may shrink to this fraction on narrow windows before the whole scene scales
TEXT_GAP = 0.20         # clear space between portrait and text (world units)
TEXT_Z = -0.08          # text sits on roughly the same depth plane as the face
LAYOUT_MARGIN = 1.10    # extra room reserved for camera sway / perspective


# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------
def sstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * x * (x * (x * 6 - 15) + 10)


def find_photo(explicit=None):
    if explicit:
        if not os.path.isfile(explicit):
            sys.exit(f"Photo not found: {explicit}")
        return explicit
    cands = []
    for f in os.listdir(HERE):
        p = os.path.join(HERE, f)
        if os.path.isfile(p) and f.lower().endswith(IMG_EXT) and not f.lower().startswith(("drone_show", "screenshot")):
            cands.append(p)
    if cands:
        return max(cands, key=os.path.getmtime)  # newest photo wins
    demo = sorted(glob.glob(os.path.join(HERE, "samples", "*")))
    demo = [d for d in demo if d.lower().endswith(IMG_EXT)]
    if demo:
        print("[!] No photo found next to the script - using the demo image. "
              "Put your photo (jpg/png/...) in this folder.")
        return demo[0]
    sys.exit("No photo found. Put a .jpg/.png photo in the same folder as drone_show.py")


def find_audio(explicit=None):
    if explicit:
        return explicit if os.path.isfile(explicit) else None
    for f in sorted(os.listdir(HERE)):
        if f.lower().endswith(AUDIO_EXT):
            return os.path.join(HERE, f)
    return None


def find_ffmpeg():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


# ----------------------------------------------------------------------------
# Photo  ->  drone positions
# ----------------------------------------------------------------------------
def background_mask(im):
    """True where the pixel is (probably) background. Flood-fills from the borders."""
    small = im.copy()
    small.thumbnail((320, 320))
    small = small.filter(ImageFilter.GaussianBlur(1.5))
    w, h = small.size
    marker = (1, 254, 3)
    seeds = []
    for k in range(0, 9):
        f = k / 8
        seeds += [(int(f * (w - 1)), 0), (int(f * (w - 1)), h - 1), (0, int(f * (h - 1))), (w - 1, int(f * (h - 1)))]
    for sd in seeds:
        if small.getpixel(sd) != marker:
            ImageDraw.floodfill(small, sd, marker, thresh=48)
    arr = np.asarray(small)
    bg = np.all(arr == np.array(marker), axis=-1)
    m = Image.fromarray((~bg * 255).astype(np.uint8))           # foreground
    m = m.filter(ImageFilter.MedianFilter(5))
    m = m.filter(ImageFilter.MaxFilter(7)).filter(ImageFilter.MinFilter(7))   # close holes
    m = m.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.MaxFilter(3))   # remove specks
    return m  # 'L' image, 255 = subject


BAYER = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]], np.float32) / 16.0


def hex_lattice(w, h, s):
    dy = s * 0.8660254
    nj, ni = int(h / dy) + 1, int(w / s) + 2
    jj, ii = np.meshgrid(np.arange(nj), np.arange(ni), indexing="ij")
    X = ii * s + (jj % 2) * s * 0.5
    Y = jj * dy
    ok = (X < w - 1) & (Y < h - 1)
    return X[ok], Y[ok], ii[ok], jj[ok]


def build_portrait(path, target_n, args):
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    im.thumbnail((900, 900), Image.LANCZOS)

    # --- find subject --------------------------------------------------------
    mask_img = None
    if args.bg != "keep":
        try:
            if args.bg == "ai":
                from rembg import remove  # optional, better results
                cut = remove(im)
                mask_img = cut.split()[-1]
            else:
                mask_img = background_mask(im).resize(im.size, Image.BILINEAR)
        except Exception as e:
            print(f"[!] background removal skipped ({e})")
        if mask_img is not None:
            frac = (np.asarray(mask_img) > 127).mean()
            if frac < 0.08 or frac > 0.97:
                mask_img = None
    if mask_img is not None:
        bbox = mask_img.point(lambda v: 255 if v > 127 else 0).getbbox()
        pad = int(0.03 * max(im.size))
        bbox = (max(0, bbox[0] - pad), max(0, bbox[1] - pad),
                min(im.size[0], bbox[2] + pad), min(im.size[1], bbox[3] + pad))
        im, mask_img = im.crop(bbox), mask_img.crop(bbox)
    w, h = im.size
    rgb = np.asarray(im).astype(np.float32) / 255.0
    lum = rgb @ np.array([0.299, 0.587, 0.114], np.float32)

    if mask_img is not None:
        mask = np.asarray(mask_img) > 127
    else:  # no clean cut-out: use a soft oval so the photo edges don't show as a rectangle
        yy, xx = np.mgrid[0:h, 0:w]
        mask = (((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2) <= 1.0

    # --- tone: stretch + local contrast so eyes / hair strands pop -----------------------
    lo, hi = np.percentile(lum[mask], (2, 98))
    tone = np.clip((lum - lo) / max(hi - lo, 1e-3), 0, 1)
    if args.invert:
        tone = 1 - tone
    t8 = Image.fromarray((tone * 255).astype(np.uint8))
    blur = np.asarray(t8.filter(ImageFilter.GaussianBlur(max(w, h) / 45))).astype(np.float32) / 255
    tone = np.clip(tone + 1.1 * (tone - blur), 0, 1)
    thr = np.percentile(tone[mask], args.dark_cut)

    def keep_for(s):
        X, Y, ii, jj = hex_lattice(w, h, s)
        xi, yi = X.astype(int), Y.astype(int)
        tv = tone[yi, xi]
        ok = mask[yi, xi] & (tv + (BAYER[jj % 4, ii % 4] - 0.5) * 0.35 > thr)
        return X[ok], Y[ok], tv[ok], rgb[yi[ok], xi[ok]]

    lo_s, hi_s = 1.0, float(max(w, h))
    for _ in range(28):  # find lattice spacing that gives ~target_n drones
        mid = (lo_s + hi_s) / 2
        if len(keep_for(mid)[0]) > target_n:
            lo_s = mid
        else:
            hi_s = mid
    s_img = hi_s
    X, Y, tv, col = keep_for(s_img)

    PH = 1.18  # world height of the portrait (screen width == 1.0)
    sc = min(PH / h, 0.90 / w)
    x = (X - w / 2) * sc
    y = -(Y - h / 2) * sc
    x -= (x.max() + x.min()) / 2
    y -= (y.max() + y.min()) / 2
    y += 0.03
    # gentle 3-D relief: head bulges toward the camera, bright = slightly nearer
    rx = x / max(np.abs(x).max(), 1e-3)
    ry = y / max(np.abs(y).max(), 1e-3)
    z = -(0.11 * np.sqrt(np.clip(1 - 0.55 * rx ** 2 - 0.35 * ry ** 2, 0, 1)) + 0.035 * tv)
    pts = np.stack([x, y, z], 1).astype(np.float32)

    # colours
    if args.color == "photo":
        c = col / np.maximum(col.max(1, keepdims=True), 0.35)
        c = 0.65 * c + 0.35 * WARM
    elif args.color == "white":
        c = np.ones_like(col) * np.array([1.0, 0.97, 0.92], np.float32)
    else:
        c = np.ones_like(col) * WARM
    bri = 0.45 + 0.55 * np.clip(tv, 0, 1)
    return pts, c.astype(np.float32), bri.astype(np.float32), s_img * sc


# ----------------------------------------------------------------------------
# Name written in single-stroke drone letters (ported from the HTML version).
# Each glyph is a set of strokes in a 4 x 6 box; drones sit evenly along each stroke.
# ----------------------------------------------------------------------------
_O = "1,0 3,0 4,1 4,5 3,6 1,6 0,5 0,1 1,0"
_P = "0,6 0,0 3,0 4,1 4,2 3,3 0,3"
GLYPHS = {
    "A": ["0,6 2,0 4,6", ".7,4 3.3,4"], "B": [_P, "3,3 4,4 4,5 3,6 0,6"],
    "C": ["4,1 3,0 1,0 0,1 0,5 1,6 3,6 4,5"], "D": ["0,0 0,6 2.5,6 4,4.5 4,1.5 2.5,0 0,0"],
    "E": ["4,0 0,0 0,6 4,6", "0,3 3,3"], "F": ["4,0 0,0 0,6", "0,3 3,3"],
    "G": ["4,1 3,0 1,0 0,1 0,5 1,6 3,6 4,5 4,3.5 2.5,3.5"], "H": ["0,0 0,6", "4,0 4,6", "0,3 4,3"],
    "I": ["1,0 3,0", "2,0 2,6", "1,6 3,6"], "J": ["4,0 4,5 3,6 1,6 0,5"], "K": ["0,0 0,6", "4,0 0,3.5", "1.3,2.6 4,6"],
    "L": ["0,0 0,6 4,6"], "M": ["0,6 0,0 2,3 4,0 4,6"], "N": ["0,6 0,0 4,6 4,0"], "O": [_O], "P": [_P],
    "Q": [_O, "2.5,4.5 4,6"], "R": [_P, "2,3 4,6"],
    "S": ["4,1 3,0 1,0 0,1 0,2 1,3 3,3 4,4 4,5 3,6 1,6 0,5"],
    "T": ["0,0 4,0", "2,0 2,6"], "U": ["0,0 0,5 1,6 3,6 4,5 4,0"], "V": ["0,0 2,6 4,0"],
    "W": ["0,0 1,6 2,3 3,6 4,0"], "X": ["0,0 4,6", "4,0 0,6"], "Y": ["0,0 2,3 4,0", "2,3 2,6"],
    "Z": ["0,0 4,0 0,6 4,6"],
    "0": [_O], "1": ["1,1 2,0 2,6", "1,6 3,6"], "2": ["0,1 1,0 3,0 4,1 4,2 0,6 4,6"],
    "3": ["0,1 1,0 3,0 4,1 4,2 3,3 1.5,3", "3,3 4,4 4,5 3,6 1,6 0,5"], "4": ["3,6 3,0 0,4 4,4"],
    "5": ["4,0 0,0 0,3 3,3 4,4 4,5 3,6 0,6"], "6": ["4,.5 3,0 1,0 0,1 0,5 1,6 3,6 4,5 4,4 3,3 0,3"],
    "7": ["0,0 4,0 1.5,6"], "8": ["1,3 0,2 0,1 1,0 3,0 4,1 4,2 3,3 1,3 0,4 0,5 1,6 3,6 4,5 4,4 3,3"],
    "9": ["4,3 1,3 0,2 0,1 1,0 3,0 4,1 4,5 3,6 1,6"], "-": ["1,3 3,3"], "!": ["2,0 2,4.2", "2,6 2,6"],
    ".": ["2,6 2,6"], "\u2665": ["2,6 0,3 0,1 1,0 2,1 3,0 4,1 4,3 2,6"],
}


def name_points(text, y_center, max_w=0.86, height=0.085):
    """World-space (x, y, z) drone positions that spell `text`, centred on x = 0."""
    chars = [c for c in text.upper()[:24] if c in GLYPHS or c == " "]
    if not chars:
        return np.zeros((0, 3), np.float32)
    units = sum((2.6 if c == " " else 4) + (1.6 if i else 0) for i, c in enumerate(chars))
    u = height / 6
    if units * u > max_w:                       # shrink long names to fit the width
        u = max_w / units
    step = 0.78 * u
    y0 = (height - 6 * u) / 2                   # y grows downward inside this local box
    x = -units * u / 2
    pts = []

    def push(px, py):
        for q in pts:
            if math.hypot(q[0] - px, q[1] - py) < 0.7 * step:
                return
        pts.append((px, py))

    for i, c in enumerate(chars):
        if i:
            x += 1.6 * u
        if c == " ":
            x += 2.6 * u
            continue
        for stroke in GLYPHS[c]:
            pl = [tuple(float(v) for v in p.split(",")) for p in stroke.split(" ")]
            cum = [0.0]
            for k in range(1, len(pl)):
                cum.append(cum[-1] + math.hypot(pl[k][0] - pl[k - 1][0], pl[k][1] - pl[k - 1][1]) * u)
            L = cum[-1]
            n = int(L // step)

            def at(d, pl=pl, cum=cum, x=x):
                k = 1
                while k < len(cum) - 1 and cum[k] < d:
                    k += 1
                f = 0.0 if cum[k] == cum[k - 1] else (d - cum[k - 1]) / (cum[k] - cum[k - 1])
                return (x + (pl[k - 1][0] + (pl[k][0] - pl[k - 1][0]) * f) * u,
                        y0 + (pl[k - 1][1] + (pl[k][1] - pl[k - 1][1]) * f) * u)

            if L == 0:
                push(x + pl[0][0] * u, y0 + pl[0][1] * u)
            else:
                for k in range(n + 1):
                    p = at(k * step)
                    push(p[0], p[1])
                if L - n * step > step * 0.4:
                    p = at(L)
                    push(p[0], p[1])
        x += 4 * u
    if not pts:
        return np.zeros((0, 3), np.float32)
    a = np.array(pts, np.float32)
    X = a[:, 0]
    Y = y_center + height / 2 - a[:, 1]
    return np.stack([X, Y, np.full_like(X, -0.02)], 1).astype(np.float32)


# ----------------------------------------------------------------------------
# Fireworks (ported from the HTML version): rockets rise from the skyline, burst with
# a flash, spark streaks, rings, and gold "willow" bursts that crackle and flicker.
# ----------------------------------------------------------------------------
HUE_RANGES = [(0, 30), (45, 55), (120, 160), (190, 210), (280, 320), (330, 350)]
WILLOW_COL = np.array([255, 200, 120], np.float32) / 255


class Fireworks:
    def __init__(self, W, H, rng, horizon, box=None):
        self.W, self.H, self.rng = W, H, rng
        self.M = min(W, H)
        self.horizon = horizon
        self.box = box            # (x0, y0, x1, y1): rockets never burst over the portrait
        self.reset()

    def reset(self):
        self.rk = []              # rockets: [x0, y0, tx, ty, dur, u]
        self.p = np.zeros((0, 2), np.float32)
        self.v = np.zeros((0, 2), np.float32)
        self.life = np.zeros(0, np.float32)
        self.maxlife = np.zeros(0, np.float32)
        self.drag = np.zeros(0, np.float32)
        self.col = np.zeros((0, 3), np.float32)
        self.crack = np.zeros(0, bool)
        self.flash = []           # [x, y, age]
        self.cd = FIREWORK_START

    def in_box(self, x, y):
        if self.box is None:
            return False
        x0, y0, x1, y1 = self.box
        return x0 < x < x1 and y0 < y < y1

    def launch_rocket(self):
        r, W = self.rng, self.W
        tx = ty = 0.0
        for _ in range(30):
            tx = W * (0.04 + 0.92 * r.random())
            ty = self.horizon * (0.08 + 0.72 * r.random())
            if not self.in_box(tx, ty):
                break
        dur = 0.9 + 0.6 * r.random()
        x0 = tx + (r.random() - 0.5) * W * 0.06
        self.rk.append([x0, self.horizon, tx, ty, dur, 0.0])

    def burst(self, cx, cy):
        r = self.rng
        n = 110 + int(r.integers(0, 81))
        sp0 = self.M * (0.2 + 0.12 * r.random())
        ring = r.random() < 0.3
        willow = r.random() < 0.18
        crack = willow or r.random() < 0.35
        hlo, hhi = HUE_RANGES[int(r.integers(0, len(HUE_RANGES)))]
        a = np.linspace(0, 2 * np.pi, n, endpoint=False) if ring else r.random(n) * 2 * np.pi
        sp = np.full(n, sp0) if ring else sp0 * (0.25 + 0.75 * np.sqrt(r.random(n)))
        v = np.stack([np.cos(a) * sp, np.sin(a) * sp], 1)
        if willow:
            mx = 2.6 + r.random(n)
            col = np.tile(WILLOW_COL, (n, 1))
        else:
            mx = 1.3 + 0.9 * r.random(n)
            hues = hlo + (hhi - hlo) * r.random(n)
            col = np.array([colorsys.hls_to_rgb(h / 360.0, 0.64, 1.0) for h in hues], np.float32)
        drag = np.full(n, 1.6 if willow else 1.1)
        self.p = np.concatenate([self.p, np.tile([cx, cy], (n, 1)).astype(np.float32)])
        self.v = np.concatenate([self.v, v.astype(np.float32)])
        self.life = np.concatenate([self.life, np.zeros(n, np.float32)])
        self.maxlife = np.concatenate([self.maxlife, mx.astype(np.float32)])
        self.drag = np.concatenate([self.drag, drag.astype(np.float32)])
        self.col = np.concatenate([self.col, col.astype(np.float32)])
        self.crack = np.concatenate([self.crack, np.full(n, crack)])
        self.flash.append([cx, cy, 0.0])

    def update(self, t, dt):
        r = self.rng
        if dt > 0:
            self.cd -= dt
            if self.cd <= 0:
                busy = FIREWORK_BUSY[0] <= t <= FIREWORK_BUSY[1]
                self.launch_rocket()
                if busy and r.random() < 0.35:
                    self.launch_rocket()
                self.cd = (0.3 + 0.5 * r.random()) if busy else (0.9 + 1.3 * r.random())
        for k in range(len(self.rk) - 1, -1, -1):
            rk = self.rk[k]
            rk[5] += dt / rk[4]
            if rk[5] >= 1:
                self.burst(rk[2], rk[3])
                self.rk.pop(k)
        if len(self.life):
            self.life += dt
            alive = self.life <= self.maxlife
            if not alive.all():
                for name in ("p", "v", "life", "maxlife", "drag", "col", "crack"):
                    setattr(self, name, getattr(self, name)[alive])
            if len(self.life):
                k = np.exp(-self.drag * dt)[:, None]
                self.v *= k
                self.v[:, 1] += self.H * 0.09 * dt
                self.p += self.v * dt
        for f in self.flash:
            f[2] += dt
        self.flash = [f for f in self.flash if f[2] <= 0.6]

    def draw(self, buf, rad):
        W, H = buf.shape[:2]
        xs, ys, cs = [], [], []

        # rocket streaks
        for x0, y0, tx, ty, dur, u in self.rk:
            u = min(max(u, 0.0), 1.0)
            u2 = max(0.0, u - 0.06)
            for q in np.linspace(u2, u, 6):
                e = 1 - (1 - q) ** 2
                xs.append(x0 + (tx - x0) * e)
                ys.append(y0 + (ty - y0) * e)
                cs.append((255 * 0.8, 220 * 0.8, 180 * 0.8))

        # spark streaks: draw the tail first, the bright head last
        if len(self.life):
            k = self.life / self.maxlife
            a = np.clip(1 - k, 0, 1) ** 1.5
            flick = self.crack & (k > 0.6)
            a = np.where(flick, a * (0.6 + 0.4 * np.sin(40 * self.life)), a)
            col = np.clip(self.col * a[:, None] * 255, 0, 255)
            for s in (3, 2, 1, 0):
                pos = self.p - self.v * 0.07 * (s / 3.0)
                xs.extend(pos[:, 0])
                ys.extend(pos[:, 1])
                cs.extend(col)
        if not xs:
            return
        ix = np.asarray(xs).astype(int)
        iy = np.asarray(ys).astype(int)
        col = np.asarray(cs, np.float32).clip(0, 255).astype(np.uint8)
        m = rad + 1
        ok = (ix > m) & (ix < W - m - 1) & (iy > m) & (iy < H - m - 1)
        stamp(buf, ix[ok], iy[ok], col[ok], rad)


OFFS_CACHE = {}


def offsets(r):
    if r not in OFFS_CACHE:
        OFFS_CACHE[r] = [(dx, dy) for dx in range(-r, r + 1) for dy in range(-r, r + 1)
                         if 0 < dx * dx + dy * dy <= r * r + 1]
    return OFFS_CACHE[r]


def stamp(buf, ix, iy, col, r):
    if r > 0:
        dim = (col * 0.5).astype(np.uint8)
        for dx, dy in offsets(r):
            buf[ix + dx, iy + dy] = dim
    buf[ix, iy] = col


GLOW_CACHE = {}


def glow_offsets(r):
    """Disc of radius r (full brightness core) plus a soft falloff halo around it."""
    if r not in GLOW_CACHE:
        R = r + 3
        lst = []
        for dx in range(-R, R + 1):
            for dy in range(-R, R + 1):
                d = math.hypot(dx, dy)
                if d <= r + 0.4:
                    lst.append((dx, dy, 1.0))
                elif d <= R + 0.4:
                    lst.append((dx, dy, 0.55 * math.exp(-(((d - r) / 1.7) ** 2))))
        GLOW_CACHE[r] = lst
    return GLOW_CACHE[r]


def glow_stamp(buf, ix, iy, col, r):
    """Draw glowing drone lights: bright core + soft halo (max-blended so dots never darken each other)."""
    cf = col.astype(np.float32)
    for dx, dy, f in glow_offsets(r):
        v = col if f >= 1.0 else (cf * f).astype(np.uint8)
        px, py = ix + dx, iy + dy
        buf[px, py] = np.maximum(buf[px, py], v)


# ----------------------------------------------------------------------------
# The show
# ----------------------------------------------------------------------------
class Show:
    def __init__(self, pg, W, H, photo, args):
        self.pg, self.W, self.H, self.args = pg, W, H, args
        self.U = min(W, H * 9 / 16)  # world unit (screen width in portrait mode)
        self.rng = np.random.default_rng(args.seed)
        rng = self.rng

        pts, col, bri, spacing = build_portrait(photo, args.drones, args)
        K = len(pts)
        if args.text and args.text.strip():
            pts, col, bri = self.layout_with_text(pts, col, bri, args.text.strip(),
                                                  getattr(args, "text_side", "auto"))
        N = len(pts)
        self.N = N
        print(f"Drones: {N}")

        # --- order drones so the sphere->portrait morph looks coherent ---------------------
        nb = max(20, int(math.sqrt(N) * 0.8))
        band = np.floor((pts[:, 1].max() - pts[:, 1]) / (np.ptp(pts[:, 1]) + 1e-6) * (nb - 1e-3)).astype(int)
        order = np.lexsort((pts[:, 0], band))
        self.face, self.face_col, self.face_bri = pts[order], col[order], bri[order]
        self.is_text = (np.arange(N) >= K)[order]          # True for the drone-written letters
        i = np.arange(N) + 0.5
        phi = np.arccos(1 - 2 * i / N)
        th = math.pi * (1 + 5 ** 0.5) * i
        sph = np.stack([np.sin(phi) * np.cos(th), np.cos(phi), np.sin(phi) * np.sin(th)], 1)
        sband = np.floor((1 - sph[:, 1]) / 2 * (nb - 1e-3)).astype(int)
        az = np.arctan2(sph[:, 0], sph[:, 2])
        self.sph = sph[np.lexsort((az, sband))].astype(np.float32)

        # --- other formations ----------------------------------------------------------------
        self.ground = np.stack([rng.uniform(-0.5, 0.5, N), np.full(N, -0.80) + rng.uniform(0, 0.02, N),
                                rng.uniform(-0.25, 0.5, N)], 1).astype(np.float32)
        d = rng.normal(size=(N, 3))
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        v0 = d * (rng.random((N, 1)) ** (1 / 3)) * np.array([0.52, 0.50, 0.36])
        self.v_r = np.hypot(v0[:, 0], v0[:, 2]).astype(np.float32)
        self.v_th = np.arctan2(v0[:, 2], v0[:, 0]).astype(np.float32)
        self.v_y = v0[:, 1].astype(np.float32)
        self.phase = rng.uniform(0, 2 * np.pi, N).astype(np.float32)

        self.delay_launch = rng.random(N).astype(np.float32)
        self.delay_sphere = rng.random(N).astype(np.float32)
        ynorm = (self.face[:, 1].max() - self.face[:, 1]) / (np.ptp(self.face[:, 1]) + 1e-6)
        self.delay_face = (0.72 * ynorm + 0.28 * rng.random(N)).astype(np.float32)
        if self.is_text.any():   # letters write themselves in left -> right as part of the same morph
            trng = np.random.default_rng(args.seed + 2)     # separate RNG: nothing else changes
            tx = self.face[self.is_text, 0]
            xn = (tx - tx.min()) / (np.ptp(tx) + 1e-6)
            self.delay_face[self.is_text] = (0.30 + 0.62 * xn + 0.08 * trng.random(len(tx))).astype(np.float32)
        self.arc_launch = (rng.normal(size=(N, 3)) * 0.05).astype(np.float32)
        self.arc_sphere = (rng.normal(size=(N, 3)) * 0.18).astype(np.float32)
        self.arc_face = (rng.normal(size=(N, 3)) * 0.22).astype(np.float32)

        hue = rng.random(N)
        self.swarm_col = self.hsv(hue, 0.38, 1.0)
        self.swarm_col[rng.random(N) < 0.4] = np.array([0.80, 0.90, 1.0], np.float32)

        # --- rendering buffers ----------------------------------------------------------------
        self.rad = max(1, int(round(self.U / 720 * 1.1)))
        self.trail_d = np.zeros((W, H, 3), np.uint8)
        self.trail_f = np.zeros((W, H, 3), np.uint8)
        self.lut_d = (np.arange(256) * 0.70).astype(np.uint8)
        self.lut_f = (np.arange(256) * 0.60).astype(np.uint8)   # short fade: the sparks already carry streaks

        # fireworks keep clear of the portrait (+ name): project its resting positions to the screen
        kk = CAM_D / (CAM_D + pts[:, 2])
        psx = W * 0.5 + pts[:, 0] * kk * self.U
        psy = H * 0.47 - pts[:, 1] * kk * self.U
        pad = 0.1 * min(W, H)
        box = (psx.min() - pad, psy.min() - pad, psx.max() + pad, psy.max() + pad)
        self.fw = Fireworks(W, H, np.random.default_rng(args.seed + 1), H * 0.965, box)

        # soft round flash used when a firework bursts
        self.flash_r = max(8, int(0.32 * min(W, H)))
        gy, gx = np.mgrid[-self.flash_r:self.flash_r, -self.flash_r:self.flash_r].astype(np.float32)
        fall = np.clip(1 - np.hypot(gx, gy) / self.flash_r, 0, 1)
        spr = np.stack([fall * 255, fall * 230, fall * 200], -1).astype(np.uint8)   # (rows, cols, 3)
        self.flash_sprite = pg.surfarray.make_surface(np.ascontiguousarray(spr.transpose(1, 0, 2)))

        self.make_background()
        self.stars_t = rng.uniform(0, 6.28, len(self.stars)).astype(np.float32)

    # ---- layout: portrait + drone text side by side, responsive ----------------------------------
    def layout_with_text(self, pts, col, bri, text, side="auto"):
        """Place the drone-written text beside the portrait, vertically centred on it, with a clear gap.
        The portrait + text group is centred on screen; if the window is too narrow the letters shrink
        first and then the whole scene scales down so nothing overlaps or leaves the screen."""
        W = self.W
        yc = float((pts[:, 1].max() + pts[:, 1].min()) / 2)          # portrait's vertical centre
        px0, px1 = float(pts[:, 0].min()), float(pts[:, 0].max())
        pw = px1 - px0

        def build(height):
            return name_points(text, y_center=yc, max_w=99.0, height=height)

        tp = build(TEXT_HEIGHT)
        if len(tp) == 0:
            return pts, col, bri
        tw = float(np.ptp(tp[:, 0]))
        room = 0.96 * W / (self.U * LAYOUT_MARGIN) - pw - TEXT_GAP
        if tw > room:                                                # narrow window: shrink the letters first
            f = max(TEXT_MIN_SCALE, room / tw)
            tp = build(TEXT_HEIGHT * f)
            tw = float(np.ptp(tp[:, 0]))
        total = pw + TEXT_GAP + tw
        self.U = min(self.U, 0.96 * W / (total * LAYOUT_MARGIN))     # still too wide: scale the scene

        if side == "auto":      # text goes on the lighter side of the portrait for visual balance
            side = "right" if pts[:, 0].mean() <= (px0 + px1) / 2 + 1e-4 else "left"
        left = -total / 2
        if side == "right":
            dx_p = left - px0
            dx_t = left + pw + TEXT_GAP - float(tp[:, 0].min())
        else:
            dx_t = left - float(tp[:, 0].min())
            dx_p = left + tw + TEXT_GAP - px0
        pts = pts.copy()
        pts[:, 0] += dx_p                    # portrait is only translated sideways - never altered
        tp[:, 0] += dx_t
        tp[:, 2] = TEXT_Z
        col = np.concatenate([col, np.tile(NAME_COLOR, (len(tp), 1))])
        bri = np.concatenate([bri, np.full(len(tp), 1.0, np.float32)])
        return np.concatenate([pts, tp]).astype(np.float32), col.astype(np.float32), bri.astype(np.float32)

    # ---- helpers -------------------------------------------------------------------------------
    @staticmethod
    def hsv(h, s, v):
        h6 = (h % 1.0) * 6
        i = h6.astype(int) % 6
        f = h6 - np.floor(h6)
        p, q, t_ = v * (1 - s), v * (1 - s * f), v * (1 - s * (1 - f))
        out = np.zeros((len(h), 3), np.float32)
        for k, (r, g, b) in enumerate([(v, t_, p), (q, v, p), (p, v, t_), (p, q, v), (t_, p, v), (v, p, q)]):
            sel = i == k
            out[sel, 0] = np.broadcast_to(r, h.shape)[sel]
            out[sel, 1] = np.broadcast_to(g, h.shape)[sel]
            out[sel, 2] = np.broadcast_to(b, h.shape)[sel]
        return out

    def make_background(self):
        pg, W, H, rng = self.pg, self.W, self.H, self.rng
        y = np.linspace(0, 1, H, dtype=np.float32)[None, :, None]
        top, mid, low = np.array([3, 4, 12]), np.array([8, 7, 24]), np.array([34, 14, 58])
        g = np.where(y < 0.6, top + (mid - top) * (y / 0.6), mid + (low - mid) * np.clip((y - 0.6) / 0.4, 0, 1) ** 1.6)
        bg = np.broadcast_to(g, (W, H, 3)).astype(np.float32).copy()
        xx = np.linspace(-1, 1, W, dtype=np.float32)[:, None, None]
        yy = np.linspace(-1, 1, H, dtype=np.float32)[None, :, None]
        bg *= (1 - 0.35 * np.clip(xx ** 2 + yy ** 2 - 0.4, 0, 1))  # vignette
        self.bg = pg.surfarray.make_surface(np.clip(bg, 0, 255).astype(np.uint8))
        # skyline (drawn on top of the drones so they launch from "behind" the city)
        sky = pg.Surface((W, H), pg.SRCALPHA)
        x, base = 0, int(H * 0.965)
        while x < W:
            bw = int(rng.uniform(0.035, 0.09) * W)
            bh = int(rng.uniform(0.012, 0.055) * H)
            pg.draw.rect(sky, (2, 2, 6, 255), (x, base - bh, bw, H - base + bh))
            for wy in range(base - bh + 6, base - 4, max(6, int(H * 0.008))):
                for wx in range(x + 4, x + bw - 4, max(6, int(W * 0.012))):
                    if rng.random() < 0.12:
                        pg.draw.rect(sky, (255, 200, 120, 190), (wx, wy, max(1, W // 360), max(1, W // 360)))
            x += bw + int(rng.uniform(0, 0.01) * W)
        pg.draw.rect(sky, (2, 2, 6, 255), (0, base + int(H * 0.012), W, H))
        self.skyline = sky
        n = int(W * H / 5200)
        self.stars = np.stack([rng.uniform(2, W - 2, n), rng.uniform(2, H * 0.78, n)], 1).astype(int)
        self.star_b = rng.uniform(25, 120, n).astype(np.float32)

    # ---- drone motion -----------------------------------------------------------------------------
    def vortex(self, t):
        om = 0.55 / (0.22 + self.v_r)
        th = self.v_th + om * t
        c = np.array([0.12 * math.sin(0.5 * t), 0.06 * math.sin(0.37 * t) + 0.02, 0.0], np.float32)
        return np.stack([self.v_r * np.cos(th), self.v_y + 0.04 * np.sin(1.7 * t + self.phase),
                         self.v_r * np.sin(th)], 1) + c

    def sphere(self, t):
        R = 0.355 * (1 + 0.012 * math.sin(2.2 * t))
        a, tl = 0.75 * t, 0.32
        ca, sa, ct, st = math.cos(a), math.sin(a), math.cos(tl), math.sin(tl)
        p = self.sph
        x, z = p[:, 0] * ca + p[:, 2] * sa, -p[:, 0] * sa + p[:, 2] * ca
        y = p[:, 1]
        y2, z2 = y * ct - z * st, y * st + z * ct
        return np.stack([x, y2, z2], 1) * R + np.array([0, 0.03, 0], np.float32)

    @staticmethod
    def blend(A, B, u, delay, arc, span=0.6):
        e = sstep((u - delay * span) / (1 - span))
        return A + (B - A) * e[:, None] + arc * np.sin(np.pi * e)[:, None], e

    def positions(self, t):
        if t < T_LAUNCH:
            P, _ = self.blend(self.ground, self.vortex(t), t / T_LAUNCH, self.delay_launch, self.arc_launch, 0.7)
        elif t < T_SPHERE_START:
            P = self.vortex(t)
        elif t < T_SPHERE_FORMED:
            P, _ = self.blend(self.vortex(t), self.sphere(t), (t - T_SPHERE_START) / (T_SPHERE_FORMED - T_SPHERE_START),
                              self.delay_sphere, self.arc_sphere)
        elif t < T_FACE_START:
            P = self.sphere(t)
        elif t < T_FACE_FORMED:
            P, _ = self.blend(self.sphere(t), self.face, (t - T_FACE_START) / (T_FACE_FORMED - T_FACE_START),
                              self.delay_face, self.arc_face, 0.65)
        else:
            P = self.face + 0.0015 * np.stack([np.sin(2 * t + self.phase), np.cos(2.3 * t + self.phase * 2),
                                              np.zeros(self.N)], 1)
        return P

    # ---- one frame ------------------------------------------------------------------------------------
    def render(self, t, dt):
        pg, W, H, U = self.pg, self.W, self.H, self.U
        P = self.positions(t)

        # camera sway once the portrait is forming
        sway = sstep((t - T_FACE_START - 1.0) / 3.0)
        yaw = 0.17 * math.sin(0.55 * (t - T_FACE_START)) * sway + 0.05 * math.sin(0.4 * t)
        pitch = 0.04 * math.sin(0.43 * t) * sway
        cy_, sy_ = math.cos(yaw), math.sin(yaw)
        x = P[:, 0] * cy_ + P[:, 2] * sy_
        z = -P[:, 0] * sy_ + P[:, 2] * cy_
        y = P[:, 1] * math.cos(pitch) - z * math.sin(pitch)
        z = P[:, 1] * math.sin(pitch) + z * math.cos(pitch)
        k = CAM_D / (CAM_D + z)
        sx, sy = W * 0.5 + x * k * U, H * 0.47 - y * k * U

        # colour / brightness
        ww = sstep((t - 4.6) / 1.8)
        tw = sstep((t - T_FACE_START - 1.0) / (T_FACE_FORMED - T_FACE_START))
        c = self.swarm_col + (WARM - self.swarm_col) * ww
        c = c + (self.face_col - c) * tw
        bri = 1.0 + (self.face_bri - 1.0) * tw
        amp = np.where(self.is_text, 0.04, 0.14)                       # text lights shimmer only subtly
        bri = bri * (1 - amp + amp * np.sin(t * 6.0 + self.phase * 3))
        if t > T_FACE_FORMED - 1.0:                                    # soft glint as the letters lock in
            bri = bri * (1 + 0.45 * self.is_text * np.exp(-((t - T_FACE_FORMED - 0.3) / 0.7) ** 2))
        bri = bri * (1 - 0.40 * np.clip((z + 0.4) / 0.8, 0, 1))        # far = dimmer
        launch_fade = np.clip(t / 0.6, 0, 1)
        if t > T_FACE_FORMED:
            wy = 0.75 - ((t - T_FACE_FORMED) % 3.5) * 0.66              # shimmer sweeping down the face
            bri = bri * (1 + 0.32 * np.exp(-((P[:, 1] - wy) / 0.09) ** 2))
        col = np.clip(c * bri[:, None] * 255 * launch_fade, 0, 255).astype(np.uint8)

        # draw drones (far first so near ones win)
        ix, iy = sx.astype(np.int32), sy.astype(np.int32)
        r = self.rad
        ok = (ix > r) & (ix < W - r - 1) & (iy > r) & (iy < H - r - 1)
        idx = np.nonzero(ok)[0]
        idx = idx[np.argsort(-z[idx])]                                  # far first
        txt = self.is_text[idx]
        pi_, ti_ = idx[~txt], idx[txt]
        dots = np.zeros((W, H, 3), np.uint8)
        stamp(dots, ix[pi_], iy[pi_], col[pi_], r)
        if len(ti_):                                                    # letters: bigger glowing drone lights
            rt = r + 1
            m = rt + 4
            ti_ = ti_[(ix[ti_] > m) & (ix[ti_] < W - m - 1) & (iy[ti_] > m) & (iy[ti_] < H - m - 1)]
            glow_stamp(dots, ix[ti_], iy[ti_], col[ti_], rt)

        # fireworks + stars
        self.fw.update(t, dt)
        fwb = np.zeros((W, H, 3), np.uint8)
        self.fw.draw(fwb, r)
        tw_s = (0.55 + 0.45 * np.sin(t * 2.0 + self.stars_t)) * self.star_b
        sc = np.stack([tw_s, tw_s, tw_s * 1.1], 1).clip(0, 255).astype(np.uint8)
        fwb[self.stars[:, 0], self.stars[:, 1]] = np.maximum(fwb[self.stars[:, 0], self.stars[:, 1]], sc)

        self.trail_d = np.maximum(self.lut_d[self.trail_d], dots)
        self.trail_f = np.maximum(self.lut_f[self.trail_f], fwb)
        comp = np.maximum(self.trail_d, self.trail_f)

        # compose with bloom
        layer = pg.surfarray.make_surface(comp)
        out = self.bg.copy()
        out.blit(layer, (0, 0), special_flags=pg.BLEND_RGB_ADD)
        for div, gain in ((5, 125), (14, 150)):
            sm = pg.transform.smoothscale(layer, (max(2, W // div), max(2, H // div)))
            bg_ = pg.transform.smoothscale(sm, (W, H))
            bg_.fill((gain, gain, gain), special_flags=pg.BLEND_RGB_MULT)
            out.blit(bg_, (0, 0), special_flags=pg.BLEND_RGB_ADD)

        # soft light flash where a firework just burst
        fr = self.flash_r
        for fx, fy, age in self.fw.flash:
            g = int(255 * 0.22 * (1 - age / 0.6))
            if g < 2:
                continue
            spr = self.flash_sprite.copy()
            spr.fill((g, g, g), special_flags=pg.BLEND_RGB_MULT)
            out.blit(spr, (int(fx) - fr, int(fy) - fr), special_flags=pg.BLEND_RGB_ADD)

        out.blit(self.skyline, (0, 0))
        return out


# ----------------------------------------------------------------------------
# Run modes
# ----------------------------------------------------------------------------
def run_export(show, args, audio):
    ff = find_ffmpeg()
    if not ff:
        sys.exit("Video export needs ffmpeg.  Run:  pip install imageio-ffmpeg   (or install ffmpeg)")
    W, H, fps = show.W, show.H, args.fps
    cmd = [ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(fps), "-i", "-"]
    if audio:
        cmd += ["-i", audio, "-map", "0:v", "-map", "1:a", "-af", "apad", "-c:a", "aac", "-b:a", "192k"]
    cmd += ["-t", str(args.duration), "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", args.export]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    n = int(args.duration * fps)
    for f in range(n):
        surf = show.render(f / fps, 1 / fps)
        proc.stdin.write(show.pg.image.tostring(surf, "RGB"))
        if f % 30 == 0:
            print(f"\r  rendering {f * 100 // n:3d}%", end="", flush=True)
    proc.stdin.close()
    proc.wait()
    print(f"\r  done -> {args.export}          ")


def run_live(pg, show, args, audio):
    W, H = show.W, show.H
    screen = pg.display.set_mode((W, H), pg.SCALED | pg.RESIZABLE)
    pg.display.set_caption("Drone Show  -  SPACE pause | R restart | F fullscreen | S screenshot | ESC quit")
    clock = pg.time.Clock()
    music = False
    if audio:
        try:
            pg.mixer.init()
            pg.mixer.music.load(audio)
            pg.mixer.music.play(-1)
            music = True
        except Exception as e:
            print(f"[!] could not play audio: {e}")
    t, paused, shot = 0.0, False, 0
    while True:
        dt = min(clock.tick(60) / 1000.0, 0.05)
        for e in pg.event.get():
            if e.type == pg.QUIT or (e.type == pg.KEYDOWN and e.key == pg.K_ESCAPE):
                return
            if e.type == pg.KEYDOWN:
                if e.key == pg.K_SPACE:
                    paused = not paused
                    if music:
                        (pg.mixer.music.pause if paused else pg.mixer.music.unpause)()
                elif e.key == pg.K_r:
                    t = 0.0
                    show.fw.reset()
                    show.trail_d[:] = 0
                    show.trail_f[:] = 0
                    if music:
                        pg.mixer.music.play(-1)
                elif e.key == pg.K_f:
                    pg.display.toggle_fullscreen()
                elif e.key == pg.K_s:
                    name = os.path.join(HERE, f"screenshot_{shot:02d}.png")
                    pg.image.save(screen, name)
                    shot += 1
                    print("saved", name)
        if not paused:
            t += dt
            if args.loop and t > args.loop_after:
                t = 0.0
                show.fw.reset()
        surf = show.render(t, 0 if paused else dt)
        screen.blit(surf, (0, 0))
        pg.display.flip()


def main():
    ap = argparse.ArgumentParser(description="Photo -> drone light show animation")
    ap.add_argument("--photo", help="path to your photo (default: newest image in this folder)")
    ap.add_argument("--drones", type=int, default=7000, help="number of drones/dots (default 7000)")
    ap.add_argument("--export", metavar="OUT.mp4", help="render to a video file instead of a live window")
    ap.add_argument("--duration", type=float, default=SHOW_DURATION, help="seconds to render when exporting (default 16)")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--size", default=None, help="WxH, e.g. 1280x720 (wide) or 720x1280 (tall)")
    ap.add_argument("--name", "--text", dest="text", default=DEFAULT_TEXT,
                    help='name written in drone letters beside the portrait (max 24 chars), e.g. --name "VEDANT"')
    ap.add_argument("--text-side", choices=["auto", "left", "right"], default="auto",
                    help="which side of the portrait the text goes on (auto = whichever balances best)")
    ap.add_argument("--color", choices=["warm", "photo", "white"], default="warm", help="drone colours on the portrait")
    ap.add_argument("--bg", choices=["auto", "ai", "keep"], default="auto",
                    help="background removal: auto (simple), ai (needs 'pip install rembg'), keep (use whole photo)")
    ap.add_argument("--dark-cut", type=float, default=16, help="%% of darkest pixels left empty (0-60). Higher = more contrast")
    ap.add_argument("--invert", action="store_true", help="use if your photo has a bright background / dark subject looks wrong")
    ap.add_argument("--music", help="audio file to play (default: any mp3/wav in this folder)")
    ap.add_argument("--no-music", action="store_true")
    ap.add_argument("--loop", action="store_true", help="restart automatically (live mode)")
    ap.add_argument("--loop-after", type=float, default=SHOW_DURATION)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    if args.export:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
        os.environ["SDL_AUDIODRIVER"] = "dummy"
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    try:
        import pygame as pg
    except ImportError:
        sys.exit("pygame is missing.  Run:  pip install pygame numpy pillow")
    pg.init()

    if args.size:
        W, H = (int(v) for v in args.size.lower().split("x"))
    elif args.export:
        W, H = 1080, 1920
    else:
        try:
            dh = pg.display.get_desktop_sizes()[0][1]
        except Exception:
            dh = 1000
        H = min(1280, int(dh * 0.88))
        if WINDOW_ASPECT > 1:
            H = min(H, 720)
        W = int(H * WINDOW_ASPECT)
    W, H = W // 2 * 2, H // 2 * 2
    if args.export:
        pg.display.set_mode((1, 1))

    photo = find_photo(args.photo)
    print("Photo:", os.path.basename(photo))
    show = Show(pg, W, H, photo, args)
    audio = None if args.no_music else find_audio(args.music)
    if audio:
        print("Music:", os.path.basename(audio))

    if args.export:
        run_export(show, args, audio)
    else:
        run_live(pg, show, args, audio)
    pg.quit()


if __name__ == "__main__":
    main()