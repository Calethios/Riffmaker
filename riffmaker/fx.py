"""Render-time looks, no AI needed: an old film look (flicker, gate weave, dust, scratches, crushed blacks,
heavy vignette) and atmosphere overlays (drifting smoke, rising embers, falling ash) that grow with the
song's intensity. Everything is prepared once per video, so each frame stays cheap."""
import math
import random

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter

FILM_LOOKS = {
    "Off": None,
    "Light film (subtle flicker and dust)": dict(flicker=0.025, weave=0.6, dust=0.35, scratch=0.04, black=10,
                                                 gain=1.03, vignette=0.0),
    "Old horror film (flicker, dust, scratches)": dict(flicker=0.06, weave=1.6, dust=0.8, scratch=0.18,
                                                       black=22, gain=1.10, vignette=0.35),
}
ATMOSPHERES = ["Off", "Smoke", "Embers", "Smoke + embers", "Falling ash"]


def _noise_texture(w, h, seed, octaves=4):
    """Soft cloudy noise (0..1), a few octaves of blurred random noise."""
    rng = np.random.default_rng(seed)
    out = np.zeros((h, w), np.float32)
    amp, total = 1.0, 0.0
    for o in range(octaves):
        cell = max(4, 2 ** (7 - o))
        small = rng.random((h // cell + 2, w // cell + 2)).astype(np.float32)
        im = Image.fromarray((small * 255).astype(np.uint8)).resize((w + 2 * cell, h + 2 * cell), Image.BICUBIC)
        arr = np.asarray(im.filter(ImageFilter.GaussianBlur(cell * 0.6)), np.float32)[cell:cell + h, cell:cell + w]
        out += arr / 255 * amp
        total += amp
        amp *= 0.5
    out /= total
    out = (out - out.min()) / max(out.max() - out.min(), 1e-6)
    return out


class FilmLook:
    def __init__(self, W, H, style, seed=7):
        self.p = FILM_LOOKS.get(style)
        self.W, self.H = W, H
        self.seed = seed
        if not self.p:
            return
        r = np.random.default_rng(seed)
        self.dust = []
        for _ in range(16):  # dust and hair frames (multiplied: dark specks)
            im = Image.new("L", (W, H), 255)
            d = ImageDraw.Draw(im)
            for _ in range(int(r.integers(2, 10) * self.p["dust"] * 2)):
                x, y = r.integers(0, W), r.integers(0, H)
                s = r.integers(1, max(2, W // 400))
                d.ellipse((x - s, y - s, x + s, y + s), fill=int(r.integers(40, 150)))
            if r.random() < 0.3 * self.p["dust"]:  # a hair
                x, y = r.integers(0, W), r.integers(0, H)
                pts = [(x + 30 * math.sin(i / 3) + i * 3, y + i * 4) for i in range(int(r.integers(10, 40)))]
                d.line(pts, fill=60, width=max(1, W // 1200))
            self.dust.append(im.filter(ImageFilter.GaussianBlur(0.6)).convert("RGB"))
        self.scratches = []
        for _ in range(6):  # thin vertical scratches (light)
            im = Image.new("L", (W, H), 0)
            d = ImageDraw.Draw(im)
            for _ in range(int(r.integers(1, 3))):
                x = int(r.integers(int(W * 0.1), int(W * 0.9)))
                d.line([(x + int(r.integers(-3, 4)), 0), (x, H)], fill=int(r.integers(60, 130)), width=max(1, W // 900))
            self.scratches.append(im.filter(ImageFilter.GaussianBlur(0.8)).convert("RGB"))
        if self.p["vignette"]:
            yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
            rr = np.sqrt(((xx / W) - 0.5) ** 2 + ((yy / H) - 0.5) ** 2) / 0.707
            v = np.clip(1.0 - self.p["vignette"] * rr ** 1.6, 0, 1)
            self.vig = Image.fromarray((v * 255).astype(np.uint8)).convert("RGB")
        else:
            self.vig = None

    def apply(self, img, frame_no):
        p = self.p
        if not p:
            return img
        rng = random.Random(self.seed * 1000003 + frame_no)  # the same frame always looks the same
        # flicker + crushed blacks in one lookup table
        flick = 1.0 + rng.uniform(-p["flicker"], p["flicker"])
        lut = [min(255, max(0, int((v - p["black"]) * p["gain"] * flick * 255 / (255 - p["black"]))))
               for v in range(256)] * 3
        img = img.point(lut)
        if p["weave"]:
            dx = int(round(rng.gauss(0, p["weave"] * 0.4)))
            dy = int(round(rng.gauss(0, p["weave"])))
            if dx or dy:
                img = ImageChops.offset(img, dx, dy)
        if rng.random() < 0.55 * p["dust"]:
            img = ImageChops.multiply(img, self.dust[rng.randrange(len(self.dust))])
        if rng.random() < p["scratch"]:
            img = ImageChops.add(img, self.scratches[(frame_no // 4) % len(self.scratches)])
        if self.vig is not None:
            img = ImageChops.multiply(img, self.vig)
        return img


class Atmosphere:
    """Smoke drifting across, embers rising, ash falling. Strength follows the song's intensity."""

    def __init__(self, W, H, kind, strength=1.0, seed=11):
        self.kind = kind or "Off"
        self.W, self.H = W, H
        self.s = strength
        if self.kind == "Off" or strength <= 0:
            self.kind = "Off"
            return
        self.smoke = None
        if "Smoke" in self.kind:
            # one wide cloud texture at half size; frames crop a slowly moving window from it
            # half-size cloud texture, twice the frame width, made seamless left-right (blended with itself
            # shifted by half), so the drifting window can wrap around without a visible edge
            w2, h2 = W, H // 2 + 16
            tex = _noise_texture(w2, h2, seed)
            ramp = np.sin(np.pi * np.arange(w2) / w2)[None, :] ** 2
            tex = tex * ramp + np.roll(tex, w2 // 2, axis=1) * (1 - ramp)
            tex = (tex - tex.min()) / max(tex.max() - tex.min(), 1e-6)
            tex = np.clip((tex - 0.35) / 0.65, 0, 1) ** 1.6
            self.smoke = (tex * 255).astype(np.uint8)
        self.particles = []
        if "mbers" in self.kind or "ash" in self.kind:
            r = random.Random(seed)
            n = 160 if "mbers" in self.kind else 220
            for _ in range(n):
                self.particles.append((r.random(), r.random(), r.uniform(0.04, 0.16), r.uniform(1.0, 3.2),
                                       r.uniform(0, 6.28), r.uniform(0.3, 1.2)))

    def _smoke_layer(self, t, inten):
        h2, w2 = self.smoke.shape
        w, h = self.W // 2, h2 - 16
        off = int((t * 9) % w2)
        dy = 8 + int(round(6 * math.sin(t * 0.2)))
        band = np.roll(self.smoke, -off, axis=1)[dy:dy + h, :w]
        a = (0.22 + 0.35 * inten) * self.s
        band = Image.fromarray(band).point([int(v * a) for v in range(256)])
        layer = band.resize((self.W, self.H), Image.BILINEAR)
        return Image.merge("RGB", (layer, layer, layer))

    def _particle_layer(self, t, inten):
        sw, sh = self.W // 2, self.H // 2
        layer = Image.new("RGB", (sw, sh), (0, 0, 0))
        d = ImageDraw.Draw(layer)
        embers = "mbers" in self.kind
        n = int(len(self.particles) * min(1.0, (0.25 + 0.9 * inten) * self.s))
        for (x0, y0, sp, size, ph, fr) in self.particles[:n]:
            if embers:  # rise and sway
                y = (y0 - sp * t * 0.9) % 1.0
                x = (x0 + 0.02 * math.sin(t * fr * 2 + ph)) % 1.0
                glow = 0.55 + 0.45 * math.sin(t * fr * 9 + ph)
                col = (int(255 * glow), int(120 * glow), int(30 * glow))
            else:  # ash falls slowly and drifts
                y = (y0 + sp * t * 0.35) % 1.0
                x = (x0 + 0.03 * math.sin(t * fr + ph) + 0.01 * t) % 1.0
                g = int(150 + 60 * math.sin(ph))
                col = (g, g, g)
            r = size * (sw / 960)
            d.ellipse((x * sw - r, y * sh - r, x * sw + r, y * sh + r), fill=col)
        layer = layer.filter(ImageFilter.GaussianBlur(1.2 if embers else 0.7))
        return layer.resize((self.W, self.H), Image.BILINEAR)

    def apply(self, img, t, inten):
        if self.kind == "Off":
            return img
        if self.smoke is not None:
            img = ImageChops.screen(img, self._smoke_layer(t, inten))
        if self.particles:
            img = ImageChops.screen(img, self._particle_layer(t, inten))
        return img
