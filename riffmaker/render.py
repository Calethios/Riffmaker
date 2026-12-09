"""Renders a shot list + song into an MP4, synced to the music.

Effects (all scaled by the 'effects' strength and the song's intensity):
  - slow camera moves per shot (push in, pull out, pans, drifts)
  - zoom pulse on beats, stronger on bar downbeats
  - camera shake in heavy parts
  - white flash on big hits
  - crossfades in quiet parts, hard cuts in heavy parts
  - color grade, vignette, film grain
"""
import bisect
import hashlib
import json
import math
import os
import random
import subprocess
from functools import lru_cache

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageEnhance, ImageFilter, ImageFont

from pathlib import Path

from . import fx, stopper
from .analysis import intensity_at

FONTS = r"C:\Windows\Fonts"
LYRIC_STYLES = {
    "Off": None,
    "Blackletter (doom)": dict(font="OLDENGL.TTF", size=0.085, color=(232, 226, 214), stroke=(20, 6, 6),
                               glow=(150, 20, 10), upper=False),
    "Engraved (epic)": dict(font="ENGR.TTF", size=0.05, color=(225, 215, 190), stroke=(10, 10, 10),
                            glow=(0, 0, 0), upper=True),
    "70s Bookman (proto)": dict(font="BOOKOSB.TTF", size=0.06, color=(245, 205, 130), stroke=(40, 15, 5),
                                glow=(120, 50, 10), upper=False),
    "Clean": dict(font="segoeuib.ttf", size=0.055, color=(245, 245, 245), stroke=(0, 0, 0),
                  glow=(0, 0, 0), upper=False),
}
LYRIC_MODES = ["Word by word", "Whole line"]


class LyricLayer:
    """Draws timed lyric lines on frames, with fades and optional word-by-word reveal."""

    def __init__(self, lyrics, style_name, mode, W, H):
        self.lines = sorted(lyrics or [], key=lambda l: l["start"])
        self.starts = [l["start"] for l in self.lines]
        self.style = LYRIC_STYLES.get(style_name)
        self.word_mode = mode == "Word by word"
        self.W, self.H = W, H
        self._cache = {}
        if self.style:
            ref = min(W, H) if H > W else H  # vertical: size off the width
            size = int(self.style["size"] * ref * (1.25 if H > W else 1.0))
            try:
                self.font = ImageFont.truetype(f"{FONTS}\\{self.style['font']}", size)
            except OSError:
                self.font = ImageFont.truetype(f"{FONTS}\\segoeuib.ttf", size)
            self.stroke = max(2, size // 18)

    def _wrap(self, words, draw):
        full = draw.textlength(" ".join(words), font=self.font)
        n_rows = max(1, math.ceil(full / (self.W * 0.86)))
        rows = []
        for f in (1.12, 1.25, 1.4, 99):  # balanced rows, no lonely last word
            max_w = min(self.W * 0.86, full / n_rows * f)
            rows, cur = [], []
            for w in words:
                test = " ".join(cur + [w])
                if cur and draw.textlength(test, font=self.font) > max_w:
                    rows.append(cur)
                    cur = [w]
                else:
                    cur.append(w)
            if cur:
                rows.append(cur)
            if len(rows) <= n_rows:
                break
        return rows

    def _render(self, idx, n_shown):
        key = (idx, n_shown)
        if key in self._cache:
            return self._cache[key]
        st = self.style
        text = self.lines[idx]["text"]
        words = (text.upper() if st["upper"] else text).split()
        tmp = ImageDraw.Draw(Image.new("L", (1, 1)))
        rows = self._wrap(words, tmp)
        asc, desc = self.font.getmetrics()
        lh = int((asc + desc) * 1.15)
        pad = self.stroke * 6
        h = lh * len(rows) + pad * 2
        img = Image.new("RGBA", (self.W, h), (0, 0, 0, 0))
        glow = Image.new("RGBA", (self.W, h), (0, 0, 0, 0))
        d, g = ImageDraw.Draw(img), ImageDraw.Draw(glow)
        k = 0
        for r, row in enumerate(rows):
            line_w = tmp.textlength(" ".join(row), font=self.font)
            x = (self.W - line_w) / 2
            y = pad + r * lh
            for w in row:
                shown = (not self.word_mode) or k < n_shown
                alpha = 255 if shown else 70
                d.text((x, y), w, font=self.font, fill=(*st["color"], alpha),
                       stroke_width=self.stroke, stroke_fill=(*st["stroke"], alpha))
                if shown:
                    g.text((x, y), w, font=self.font, fill=(*st["glow"], 200),
                           stroke_width=self.stroke * 3, stroke_fill=(*st["glow"], 200))
                x += tmp.textlength(w + " ", font=self.font)
                k += 1
        glow = glow.filter(ImageFilter.GaussianBlur(self.stroke * 3))
        out = Image.alpha_composite(glow, img)
        if len(self._cache) > 64:
            self._cache.pop(next(iter(self._cache)))
        self._cache[key] = out
        return out

    def apply(self, frame, t):
        if not self.style or not self.lines:
            return frame
        i = bisect.bisect_right(self.starts, t + 0.15) - 1
        if i < 0:
            return frame
        line = self.lines[i]
        fade_in, fade_out = 0.15, 0.4
        if t > line["end"] + fade_out:
            return frame
        a = min(1.0, (t - line["start"] + fade_in) / fade_in)
        if t > line["end"]:
            a = min(a, 1 - (t - line["end"]) / fade_out)
        a = max(0.0, min(1.0, a))
        if a <= 0.01:
            return frame
        n_shown = sum(1 for w in line.get("words", []) if w["start"] <= t + 0.05) if self.word_mode else 0
        if self.word_mode and not line.get("words"):
            n_shown = 999
        layer = self._render(i, n_shown)
        if a < 0.99:
            r, g, b, al = layer.split()
            layer = Image.merge("RGBA", (r, g, b, al.point(lambda v: int(v * a))))
        y_center = 0.83 if self.W > self.H else 0.72
        y = int(self.H * y_center - layer.height / 2 + (1 - a) * 8)
        frame.paste(layer, (0, y), layer)
        return frame

class TitleLayer:
    """Song title (and band name) as an opening and closing card, faded in and out."""

    def __init__(self, title, subtitle, style_name, W, H, start_win=None, end_win=None):
        self.title, self.subtitle = (title or "").strip(), (subtitle or "").strip()
        self.wins = [w for w in (start_win, end_win) if w]
        self.W, self.H = W, H
        self._img = None
        st = LYRIC_STYLES.get(style_name) or LYRIC_STYLES["Blackletter (doom)"]
        self.st = st
        base = min(W, H)
        self.big = self._font(st["font"], int(base * (0.17 if W > H else 0.12)))
        self.small = self._font(st["font"], int(base * 0.05))

    @staticmethod
    def _font(name, size):
        try:
            return ImageFont.truetype(f"{FONTS}\\{name}", size)
        except OSError:
            return ImageFont.truetype(f"{FONTS}\\segoeuib.ttf", size)

    def _fit(self, text, font, max_w):
        d = ImageDraw.Draw(Image.new("L", (1, 1)))
        while d.textlength(text, font=font) > max_w and font.size > 12:
            font = self._font(self.st["font"], int(font.size * 0.9))
        return font

    def _render(self):
        st = self.st
        img = Image.new("RGBA", (self.W, self.H), (0, 0, 0, 0))
        glow = Image.new("RGBA", (self.W, self.H), (0, 0, 0, 0))
        d, g = ImageDraw.Draw(img), ImageDraw.Draw(glow)
        title = self.title.upper() if st["upper"] else self.title
        big = self._fit(title, self.big, self.W * 0.88)
        small = self._fit(self.subtitle, self.small, self.W * 0.8) if self.subtitle else None
        stroke = max(2, big.size // 16)
        th = sum(big.getmetrics())
        sh = sum(small.getmetrics()) if small else 0
        y = self.H * 0.5 - (th + sh * 1.3) / 2
        for text, font, yy in ((title, big, y), (self.subtitle, small, y + th * 1.1)):
            if not text or not font:
                continue
            w = d.textlength(text, font=font)
            x = (self.W - w) / 2
            g.text((x, yy), text, font=font, fill=(*st["glow"], 220), stroke_width=stroke * 3,
                   stroke_fill=(*st["glow"], 220))
            d.text((x, yy), text, font=font, fill=(*st["color"], 255), stroke_width=stroke,
                   stroke_fill=(*st["stroke"], 255))
        glow = glow.filter(ImageFilter.GaussianBlur(stroke * 4))
        return Image.alpha_composite(glow, img)

    def apply(self, frame, t):
        if not self.title or not self.wins:
            return frame
        for a, b in self.wins:
            if a <= t <= b:
                fade = min(1.2, (b - a) / 3)
                alpha = min(1.0, (t - a) / fade, (b - t) / fade)
                if alpha <= 0.01:
                    return frame
                if self._img is None:
                    self._img = self._render()
                layer = self._img
                # darken the picture a little behind the title so it reads well
                frame = Image.blend(frame, Image.new("RGB", frame.size, (0, 0, 0)), 0.35 * alpha)
                if alpha < 0.99:
                    r, g, bb, al = layer.split()
                    layer = Image.merge("RGBA", (r, g, bb, al.point(lambda v: int(v * alpha))))
                frame.paste(layer, (0, 0), layer)
                return frame
        return frame


MARGIN = 1.25  # source images are prepared this much larger than the frame
CLIP_FPS = 30  # FramePack clips are 30 fps

GRADES = {
    "Doom (dark, cold, desaturated)": dict(color=0.65, contrast=1.18, brightness=0.88, tint=(0.95, 1.0, 1.08)),
    "Proto (warm 70s film)": dict(color=0.85, contrast=1.08, brightness=0.95, tint=(1.10, 1.0, 0.85)),
    "70s music video (warm, soft colour)": dict(color=0.95, contrast=0.96, brightness=1.0, tint=(1.07, 1.0, 0.88)),
    "Hellfire (red, high contrast)": dict(color=0.9, contrast=1.3, brightness=0.9, tint=(1.18, 0.92, 0.85)),
    "None": None,
}

FORMATS = {
    "16:9 (YouTube)": (1920, 1080),
    "9:16 (Shorts)": (1080, 1920),
}
DRAFT_SCALE = 0.5


def ffmpeg_exe():
    return imageio_ffmpeg.get_ffmpeg_exe()


@lru_cache(maxsize=1)
def has_nvenc():
    try:
        r = subprocess.run(
            [ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
             "color=black:s=256x256:d=0.2", "-c:v", "h264_nvenc", "-f", "null", "-"],
            capture_output=True, timeout=30)
        return r.returncode == 0
    except Exception:
        return False


def _ease(u):
    u = min(max(u, 0.0), 1.0)
    return u * u * (3 - 2 * u)


def _placeholder(label, w, h):
    """Dark smoky gradient used when no image is given for a shot."""
    rng = np.random.default_rng(ord(label[0]))
    hue = np.array([rng.uniform(90, 200), rng.uniform(40, 130), rng.uniform(60, 170)])
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    g = 1 - np.sqrt(((xx - w * 0.5) / w) ** 2 + ((yy - h * 0.6) / h) ** 2) * 1.4
    base = np.clip(g, 0, 1)[..., None] * hue[None, None, :]
    small = rng.random((h // 32 + 1, w // 32 + 1)).astype(np.float32)
    fog = np.array(Image.fromarray((small * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC)
                   .filter(ImageFilter.GaussianBlur(40)), dtype=np.float32) / 255
    img = np.clip(base * (0.6 + 0.8 * fog[..., None]), 0, 255).astype(np.uint8)
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    d.text((w * 0.05, h * 0.05), f"section {label}", fill=(120, 120, 120))
    return im


class Renderer:
    def __init__(self, analysis, shots, width, height, fps=30, effects=1.0,
                 grade="Doom (dark, cold, desaturated)", grain=1.0, seed=1,
                 lyrics=None, lyric_style="Off", lyric_mode="Word by word", film="Off", atmosphere="Off"):
        self.a = analysis
        self.film = fx.FilmLook(width, height, film)
        self.atmo = fx.Atmosphere(width, height, atmosphere)
        self.lyrics = LyricLayer(lyrics, lyric_style, lyric_mode, width, height)
        self.title_layer = None
        self.shots = shots
        self.W, self.H = width, height
        self.fps = fps
        self.fx = effects
        self.grade = GRADES.get(grade)
        self.grain = grain
        self.seed = seed
        self.rng = random.Random(seed)
        self.beats = analysis["beats"]
        self.bars = set(round(b, 3) for b in analysis["bars"])
        self.hits = analysis["hits"]
        self.starts = [s["start"] for s in shots]
        self.src_w, self.src_h = int(width * MARGIN * 1.12), int(height * MARGIN * 1.12)
        self._cache = {}
        self._clips = {}
        self.hq = False
        self._vignette = self._make_vignette()
        self._grain_frames = self._make_grain()
        self._black = Image.new("RGB", (width, height), (0, 0, 0))
        self._white = Image.new("RGB", (width, height), (255, 255, 255))

    def _prism(self, prev, img, u):
        """Prism echo: copies of the new picture fanned out sideways, fading and closing in on it."""
        e = _ease(u)
        out = Image.blend(prev, img, e)
        spread = (1 - e) * 0.14 * self.W
        for k in (-2, -1, 1, 2):
            dx = k * spread / 2
            echo = img.transform(img.size, Image.AFFINE, (1, 0, -dx, 0, 1, 0), Image.BILINEAR)
            w = (1 - e) * 0.55 / abs(k)
            out = ImageChops.screen(out, echo.point(lambda v, w=w: int(v * w)))
        return out

    # ---------- flowing scenes ----------
    def _flow_out(self, k):
        """Shot k's clip runs into the next shot's picture (made with the next picture as its end)."""
        if not (0 <= k < len(self.shots) - 1) or not self.shots[k].get("flow"):
            return False
        p = self._clip_path(self.shots[k])
        return bool(p) and "_flow" in Path(p).name

    def _flow_ids(self):
        if getattr(self, "_fl", None) is None:
            out, inn = set(), set()
            for k in range(len(self.shots)):
                if self._flow_out(k):
                    out.add(self.shots[k].get("id", k))
                    inn.add(self.shots[k + 1].get("id", k + 1))
            self._fl = (out, inn)
        return self._fl

    # ---------- preparation ----------
    def _make_vignette(self):
        yy, xx = np.mgrid[0:self.H, 0:self.W].astype(np.float32)
        r = np.sqrt(((xx / self.W) - 0.5) ** 2 * 1.0 + ((yy / self.H) - 0.5) ** 2 * 1.0) / 0.707
        v = np.clip(1.0 - 0.75 * r ** 2.2, 0.2, 1.0)
        return Image.fromarray((v * 255).astype(np.uint8)).convert("RGB")

    def _make_grain(self):
        if self.grain <= 0:
            return []
        rng = np.random.default_rng(3)
        frames = []
        for _ in range(8):
            n = rng.normal(0, 7 * self.grain, (self.H // 2, self.W // 2))
            n = np.clip(n + 32, 0, 64).astype(np.uint8)
            frames.append(Image.fromarray(n).resize((self.W, self.H), Image.NEAREST).convert("RGB"))
        return frames

    def _source(self, shot):
        tall = self.H > self.W
        picture = (shot.get("image_tall") if tall else None) or shot.get("image")
        return self._fit(picture, shot)

    def _change_source(self, shot):
        """The picture a change-over-time shot turns into (None: no change). It must match the picture used
        for the shot itself (the 9:16 one has its own layout)."""
        if not (shot.get("change_to") or "").strip():
            return None
        tall = self.H > self.W
        after = shot.get("change_image_tall") if (tall and shot.get("image_tall")) else shot.get("change_image")
        return self._fit(after, shot) if after and os.path.exists(after) else None

    def _change_alpha(self, shot, t):
        """How far the change has spread at time t: 0..1 per pixel. It grows in organic patches over the shot."""
        dur = max(shot["end"] - shot["start"], 0.01)
        u = (t - shot["start"]) / dur
        p = _ease(min(max((u - 0.12) / 0.7, 0.0), 1.0))
        if p <= 0:
            return None
        if p >= 1:
            return 1.0
        key = ("change", shot["start"], shot.get("seed", 0), self.W, self.H)
        field = self._cache.get(key)
        if field is None:
            rng = np.random.default_rng(int(shot.get("seed", 0)) % (2**32))
            w, h = (160, 90) if self.W >= self.H else (90, 160)
            def layer(n):
                g = rng.random((max(2, h * n // 160), max(2, w * n // 160))).astype(np.float32)
                return np.asarray(Image.fromarray(g, "F").resize((w, h), Image.BICUBIC))
            f = 0.65 * layer(6) + 0.25 * layer(16) + 0.10 * layer(48)
            ranks = np.empty(f.size, np.float32)
            ranks[np.argsort(f, axis=None)] = np.linspace(0, 1, f.size, dtype=np.float32)  # even spread
            field = np.asarray(Image.fromarray(ranks.reshape(h, w), "F").resize((self.W, self.H), Image.BICUBIC))
            self._cache[key] = field
        edge = 0.18
        a = np.clip((p * (1 + edge) - field) / edge, 0, 1)
        return Image.fromarray((a * 255).astype(np.uint8), "L")

    def _fit(self, picture, shot):
        key = picture or f"__placeholder_{shot['section_label']}"
        if key in self._cache:
            return self._cache[key]
        if picture:
            im = Image.open(picture).convert("RGB")
        else:
            im = _placeholder(shot["section_label"], self.src_w, self.src_h)
        # cover-fit to source size
        scale = max(self.src_w / im.width, self.src_h / im.height)
        im = im.resize((max(1, round(im.width * scale)), max(1, round(im.height * scale))), Image.LANCZOS)
        left, top = (im.width - self.src_w) // 2, (im.height - self.src_h) // 2
        im = im.crop((left, top, left + self.src_w, top + self.src_h))
        im = self._grade(im)
        if len(self._cache) > 40:
            self._cache.pop(next(iter(self._cache)))
        self._cache[key] = im
        return im

    def _grade(self, im):
        if not self.grade:
            return im
        g = self.grade
        im = ImageEnhance.Color(im).enhance(g["color"])
        im = ImageEnhance.Contrast(im).enhance(g["contrast"])
        im = ImageEnhance.Brightness(im).enhance(g["brightness"])
        r, gg, b = im.split()
        tr, tg, tb = g["tint"]
        return Image.merge("RGB", (r.point(lambda v: min(255, int(v * tr))),
                                   gg.point(lambda v: min(255, int(v * tg))),
                                   b.point(lambda v: min(255, int(v * tb)))))

    # ---------- motion clips (Stage 4) ----------
    def _clip_path(self, shot):
        key = "clip_tall" if self.H > self.W else "clip"
        for p in ((shot.get(key + "_hq") if self.hq else None), shot.get(key)):  # enhanced clip first
            if p and os.path.exists(p):
                return p
        return None

    def _clip_frames(self, path):
        """All frames of a clip, graded and lightly sharpened (they get upscaled ~2x)."""
        if path in self._clips:
            return self._clips[path]
        gen = imageio_ffmpeg.read_frames(path)
        meta = gen.__next__()
        w, h = meta["size"]
        frames = []
        for raw in gen:
            im = Image.frombytes("RGB", (w, h), raw)
            if min(w, h) < 400:  # "Quick" clips are small: enlarge smoothly first, then sharpen
                im = im.resize((w * 2, h * 2), Image.LANCZOS)
            frames.append(self._grade(im).filter(ImageFilter.UnsharpMask(radius=1.4, percent=60, threshold=2)))
        if not frames:
            frames = [Image.new("RGB", (w, h))]
        while len(self._clips) >= 3:  # current + previous (crossfades) is all we need
            self._clips.pop(next(iter(self._clips)))
        self._clips[path] = frames
        return frames

    def _clip_shot_frame(self, shot, path, t, inten, pulse):
        frames = self._clip_frames(path)
        n = len(frames)
        dur = max(shot["end"] - shot["start"], 0.01)
        since = min(max(t - shot["start"], 0.0), dur)
        clip_len = n / CLIP_FPS
        fl_out, fl_in = self._flow_ids()
        sid = shot.get("id")
        flowing = sid in fl_out or sid in fl_in
        if sid in fl_out:
            pos = since / dur * (n - 1)     # flowing: the whole clip exactly over the shot, ending on the next one
        elif dur <= clip_len + 0.05:
            pos = since * CLIP_FPS          # real speed
        elif dur <= clip_len * 2:
            pos = since / dur * (n - 1)     # a bit longer shot: the clip plays in slow motion to fill it
        else:
            # much longer shot (short clip, to save time): half speed, forwards then backwards
            raw = since * CLIP_FPS * 0.5
            period = 2 * max(n - 1, 1)
            m = raw % period
            pos = m if m <= n - 1 else period - m
        pos = min(max(pos, 0), n - 1)
        i = int(pos)
        f = pos - i
        img = frames[i] if (f < 0.04 or i + 1 >= n) else Image.blend(frames[i], frames[i + 1], f)

        fw, fh = img.size
        aspect = self.W / self.H
        bw, bh = (fh * aspect, fh) if fw / fh > aspect else (fw, fw / aspect)
        # the clip moves by itself: only a slow, small push in, plus beat pulse and shake
        # (flowing scenes: a steady framing, so one clip hands over to the next without a jump)
        zoom = 1.04 if flowing else 1.02 + 0.04 * _ease(since / dur)
        zoom *= 1.0 + self.fx * 0.035 * pulse * (0.3 + 0.7 * inten)
        zoom *= 1.0 + self.fx * 0.09 * self._hit_punch(t)
        bw, bh = bw / zoom, bh / zoom
        cx, cy = fw / 2, fh / 2
        if inten > 0.6 and self.fx > 0:
            amp = self.fx * (inten - 0.6) / 0.4 * (0.004 + 0.012 * min(pulse, 1.5)) * fw
            cx += self.rng.uniform(-amp, amp)
            cy += self.rng.uniform(-amp, amp)
        cx = min(max(cx, bw / 2), fw - bw / 2)
        cy = min(max(cy, bh / 2), fh - bh / 2)
        return img.resize((self.W, self.H), Image.BICUBIC, box=(cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2))

    # ---------- per-frame maths ----------
    def _beat_pulse(self, t):
        i = bisect.bisect_right(self.beats, t) - 1
        if i < 0:
            return 0.0
        b = self.beats[i]
        strength = 1.6 if round(b, 3) in self.bars else 1.0
        return strength * math.exp(-(t - b) / 0.10)

    def _flash(self, t):
        i = bisect.bisect_right(self.hits, t) - 1
        if i < 0:
            return 0.0
        dt = t - self.hits[i]
        return 0.55 * math.exp(-dt / 0.15) if dt < 1.0 else 0.0

    def _hit_punch(self, t):
        """A hard, short zoom on the big hits."""
        i = bisect.bisect_right(self.hits, t) - 1
        if i < 0:
            return 0.0
        dt = t - self.hits[i]
        return math.exp(-dt / 0.18) if dt < 0.8 else 0.0

    def _shot_frame(self, shot, t, inten, pulse):
        clip = self._clip_path(shot)
        if clip:
            return self._clip_shot_frame(shot, clip, t, inten, pulse)
        src = self._source(shot)
        dur = max(shot["end"] - shot["start"], 0.01)
        u = _ease((t - shot["start"]) / dur)
        cam = shot.get("camera", "push_in")
        zoom, px, py = 1.0, 0.0, 0.0
        amount = 0.15 * (0.85 + 0.5 * float(shot.get("intensity", 0.5)))  # heavier shots move further
        if cam == "push_in":
            zoom = 1.0 + amount * u
        elif cam == "pull_out":
            zoom = 1.0 + amount * (1 - u)
        elif cam in ("pan_left", "pan_right"):
            zoom = 1.06
            px = (0.7 - 1.4 * u) * (1 if cam == "pan_left" else -1)
        elif cam in ("drift_up", "drift_down"):
            zoom = 1.06
            py = (0.7 - 1.4 * u) * (1 if cam == "drift_up" else -1)

        zoom *= 1.0 + self.fx * 0.035 * pulse * (0.3 + 0.7 * inten)
        zoom *= 1.0 + self.fx * 0.09 * self._hit_punch(t)

        cw = (self.src_w / MARGIN) / zoom
        ch = (self.src_h / MARGIN) / zoom
        slack_x, slack_y = (self.src_w - cw) / 2, (self.src_h - ch) / 2
        cx = self.src_w / 2 + px * slack_x * 0.8
        cy = self.src_h / 2 + py * slack_y * 0.8

        if inten > 0.6 and self.fx > 0:
            amp = self.fx * (inten - 0.6) / 0.4 * (0.004 + 0.012 * min(pulse, 1.5)) * self.src_w
            cx += self.rng.uniform(-amp, amp)
            cy += self.rng.uniform(-amp, amp)

        cx = min(max(cx, cw / 2), self.src_w - cw / 2)
        cy = min(max(cy, ch / 2), self.src_h - ch / 2)
        box = (cx - cw / 2, cy - ch / 2, cx + cw / 2, cy + ch / 2)
        frame = src.resize((self.W, self.H), Image.BILINEAR, box=box)
        after = self._change_source(shot)
        if after is not None:  # change over time: the "after" picture spreads in, same camera move
            a = self._change_alpha(shot, t)
            if a is not None:
                af = after.resize((self.W, self.H), Image.BILINEAR, box=box)
                frame = af if a == 1.0 else Image.composite(af, frame, a)
        return frame

    def frame_at(self, t, frame_no):
        # shake depends only on the frame number, so a part of the video rendered on its own looks the same
        self.rng = random.Random(self.seed * 1000003 + frame_no)
        k = max(bisect.bisect_right(self.starts, t) - 1, 0)
        shot = self.shots[k]
        inten = intensity_at(self.a, t)
        pulse = self._beat_pulse(t) if self.fx > 0 else 0.0
        img = self._shot_frame(shot, t, inten, pulse)

        since = t - shot["start"]
        dur = shot["end"] - shot["start"]
        if k > 0 and self.shots[k - 1].get("id", k - 1) in self._flow_ids()[0]:
            xf = min(0.25, 0.3 * dur)  # flowing scene: no cut, a tiny blend hides the last small difference
            if since < xf:
                prev = self._shot_frame(self.shots[k - 1], t, inten, pulse)
                img = Image.blend(prev, img, _ease(since / xf))
        elif shot["transition"] == "prism" and k > 0:
            xf = min(1.4, 0.5 * dur)  # the 70s prism lens: the new shot arrives as a fan of fading echoes
            if since < xf:
                prev = self._shot_frame(self.shots[k - 1], t, inten, pulse)
                img = self._prism(prev, img, since / xf)
        elif shot["transition"] == "crossfade" and k > 0:
            slow = bool(self.film.p and self.film.p.get("seventies"))  # 70s look: long, dreamy dissolves
            xf = min(2.0, 0.5 * dur) if slow else min(1.2, 0.4 * dur)
            if since < xf:
                prev = self._shot_frame(self.shots[k - 1], t, inten, pulse)
                img = Image.blend(prev, img, _ease(since / xf))
        elif shot["transition"] == "fade_in":
            xf = min(2.0, 0.5 * dur)
            if since < xf:
                img = Image.blend(self._black, img, _ease(since / xf))
        elif shot["transition"] == "cut" and k > 0 and self.fx > 0 and since < 0.12:
            img = Image.blend(img, self._white, 0.12 * self.fx * (1 - since / 0.12))

        img = self.atmo.apply(img, t, inten)

        flash = self._flash(t) * self.fx * (0.35 + 0.65 * inten)
        if flash > 0.01:
            img = Image.blend(img, self._white, min(flash, 0.8))

        end = self.a["duration"]
        if end - t < 3.0:
            img = Image.blend(self._black, img, _ease(max(end - t, 0) / 3.0))

        img = ImageChops.multiply(img, self._vignette)
        img = self.film.apply(img, frame_no)
        if self.title_layer:
            img = self.title_layer.apply(img, t)
        img = self.lyrics.apply(img, t)
        if self._grain_frames:
            img = ImageChops.add(img, self._grain_frames[frame_no % len(self._grain_frames)], 1.0, -32)
        return img


def render(analysis, shots, out_path, fmt="16:9 (YouTube)", draft=False, fps=30,
           effects=1.0, grade="Doom (dark, cold, desaturated)", grain=1.0,
           t_start=0.0, t_end=None, progress=None, lyrics=None, lyric_style="Off",
           lyric_mode="Word by word", title="", subtitle="", title_start=True, title_end=True, hq=False,
           film="Off", atmosphere="Off", parts_dir=None, stats=None):
    """Render the video to out_path. With parts_dir (full-length videos only) it is made in 10-second parts
    that are kept: the next render redraws only the parts where something changed and reuses the rest.
    stats (a dict) gets {"parts", "redrawn"} then."""
    t_end = analysis["duration"] if t_end is None else min(t_end, analysis["duration"])
    clip_len = t_end - t_start
    r, settings = renderer_for(analysis, shots, fmt, draft=draft, fps=fps, effects=effects, grade=grade,
                               grain=grain, t_start=t_start, t_end=t_end, lyrics=lyrics, lyric_style=lyric_style,
                               lyric_mode=lyric_mode, title=title, subtitle=subtitle, title_start=title_start,
                               title_end=title_end, hq=hq, film=film, atmosphere=atmosphere)
    W, H, fps, vcodec = settings["W"], settings["H"], settings["fps"], settings["vcodec"]
    if parts_dir and t_start <= 0.01 and t_end >= analysis["duration"] - 0.01:
        return _render_parts(r, analysis, shots, out_path, fmt, fps, vcodec, Path(parts_dir), progress, stats,
                             settings)

    afilter = []
    if t_start > 0.01 or t_end < analysis["duration"] - 0.01:  # a clip (e.g. for Shorts)
        afilter = ["-af", f"afade=t=in:d=0.5,afade=t=out:st={max(clip_len - 1.5, 0):.3f}:d=1.5"]

    cmd = [ffmpeg_exe(), "-y", "-hide_banner", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "-",
           "-ss", f"{t_start:.3f}", "-t", f"{clip_len:.3f}", "-i", analysis["audio_path"],
           "-map", "0:v", "-map", "1:a", *vcodec, "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-b:a", "320k", *afilter, "-shortest", "-movflags", "+faststart",
           str(out_path)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    n_frames = int(clip_len * fps)
    try:
        for f in range(n_frames):
            t = t_start + f / fps
            img = r.frame_at(t, f)
            # short clips fade from/to black too
            if t_start > 0.01 and f / fps < 0.5:
                img = Image.blend(r._black, img, (f / fps) / 0.5)
            proc.stdin.write(img.tobytes())
            if f % 15 == 0 and stopper.requested():
                proc.kill()
                proc.wait()
                Path(out_path).unlink(missing_ok=True)
                stopper.check()
            if progress and f % 15 == 0:
                progress(f / n_frames, desc=f"Rendering {fmt}: {f // fps // 60}:{f // fps % 60:02d} / "
                                             f"{int(clip_len) // 60}:{int(clip_len) % 60:02d}")
        proc.stdin.close()
    except (BrokenPipeError, OSError):  # the encoder stopped early; its own error is reported below
        pass
    err = proc.stderr.read().decode(errors="ignore")
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"Video encoder failed:\n{err[-2000:]}")
    return str(out_path)


# ---------- part-by-part rendering (post-render editing: only changed parts are drawn again) ----------
PART_SECS = 10
_CODE = None


def _code_stamp():
    """Changes when the drawing code changes (an update), so old parts aren't mixed with new ones."""
    global _CODE
    if _CODE is None:
        h = hashlib.md5()
        for f in ("render.py", "fx.py", "analysis.py"):
            h.update((Path(__file__).parent / f).read_bytes())
        _CODE = h.hexdigest()[:10]
    return _CODE


def _stamp(p):
    if p and os.path.exists(p):
        st = os.stat(p)
        return [str(p), st.st_size, int(st.st_mtime)]
    return None


def part_signature(r, analysis, shots, t0, t1, settings):
    """Everything that can change what frames t0..t1 look like. Same signature = same frames."""
    k0 = max(bisect.bisect_right(r.starts, t0) - 1, 0)
    k1 = max(bisect.bisect_right(r.starts, t1) - 1, 0)
    tall = r.H > r.W
    used = []
    for k in range(max(k0 - 1, 0), min(k1 + 1, len(shots) - 1) + 1):  # the shot before too: crossfades
        s = shots[k]
        pic = (s.get("image_tall") if tall else None) or s.get("image")
        after = [s.get("change_to"), _stamp(s.get("change_image_tall") if (tall and s.get("image_tall"))
                                            else s.get("change_image")), s.get("seed")] if s.get("change_to") else None
        # not the shot number: adding a shot renumbers later ones
        used.append([k == 0, s["start"], s["end"], s.get("transition"), s.get("camera"), s.get("intensity"),
                     s.get("section_label"), _stamp(pic) or pic, _stamp(r._clip_path(s)), after,
                     bool(s.get("flow"))])
    lyr = []
    lay = r.lyrics
    if lay.style and lay.lines:
        i0 = max(bisect.bisect_right(lay.starts, t0 + 0.15) - 1, 0)
        i1 = bisect.bisect_right(lay.starts, t1 + 0.15)  # lines that have started by the end of the part
        lyr = [ln for ln in lay.lines[i0:i1] if ln["end"] + 0.5 >= t0]  # ...and haven't faded out before it
    title = None
    tl = r.title_layer
    if tl and any(a < t1 and b > t0 for a, b in (tl.wins or [])):
        title = [tl.title, tl.subtitle, tl.wins]
    beats = [b for b in analysis["beats"] if t0 - 1 < b < t1]
    hits = [h for h in analysis["hits"] if t0 - 1 < h < t1]
    bars = sorted(round(b, 3) for b in analysis["bars"] if t0 - 1 < b < t1)
    inten = [round(intensity_at(analysis, t0 + i * 0.25), 4) for i in range(int((t1 - t0) * 4) + 1)]
    key = json.dumps([_code_stamp(), settings, round(t0, 4), round(t1, 4), analysis["duration"], used, lyr,
                      title, beats, hits, bars, inten], sort_keys=True, default=str)
    return hashlib.md5(key.encode()).hexdigest()[:16]


def _tag(settings):
    return f"{settings['W']}x{settings['H']}{'_draft' if settings['draft'] else ''}"


def plan_parts(r, analysis, shots, settings, parts_dir):
    """[(first frame, end frame, file, already made)] covering the whole song."""
    fps = settings["fps"]
    n_frames = int(analysis["duration"] * fps)
    step = PART_SECS * fps
    tag = _tag(settings)
    out = []
    for f0 in range(0, n_frames, step):
        f1 = min(f0 + step, n_frames)
        sig = part_signature(r, analysis, shots, f0 / fps, f1 / fps, settings)
        dst = Path(parts_dir) / f"{tag}_{f0 // step:03d}_{sig}.mp4"
        out.append((f0, f1, dst, dst.exists() and dst.stat().st_size > 0))
    return out


def _encode_part(r, f0, f1, settings, dst, done, total, progress, fmt, duration):
    fps, W, H = settings["fps"], settings["W"], settings["H"]
    tmp = dst.with_name(dst.stem + ".part.mp4")
    cmd = [ffmpeg_exe(), "-y", "-hide_banner", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "-",
           *settings["vcodec"], "-pix_fmt", "yuv420p", "-an", str(tmp)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for f in range(f0, f1):
            proc.stdin.write(r.frame_at(f / fps, f).tobytes())
            if f % 15 == 0 and stopper.requested():
                proc.kill()
                proc.wait()
                tmp.unlink(missing_ok=True)
                stopper.check()
            if progress and f % 15 == 0:
                sec = int(f / fps)
                progress((done + f - f0) / max(total, 1),
                         desc=f"Rendering {fmt}: the changed part at {sec // 60}:{sec % 60:02d} "
                              f"(of {int(duration) // 60}:{int(duration) % 60:02d})")
        proc.stdin.close()
    except (BrokenPipeError, OSError):  # the encoder stopped early; its own error is reported below
        pass
    err = proc.stderr.read().decode(errors="ignore")
    proc.wait()
    if proc.returncode != 0:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Video encoder failed:\n{err[-2000:]}")
    tmp.replace(dst)


def _render_parts(r, analysis, shots, out_path, fmt, fps, vcodec, parts_dir, progress, stats, settings):
    parts_dir.mkdir(parents=True, exist_ok=True)
    tag = _tag(settings)
    parts = plan_parts(r, analysis, shots, settings, parts_dir)
    todo = [p for p in parts if not p[3]]
    total = sum(f1 - f0 for f0, f1, _, _ in todo)
    done = 0
    for f0, f1, dst, _ in todo:
        _encode_part(r, f0, f1, settings, dst, done, total, progress, fmt, analysis["duration"])
        done += f1 - f0
    if progress:
        progress(1.0, desc=f"Joining the parts of the {fmt} video")
    lst = parts_dir / f"{tag}_list.txt"
    lst.write_text("".join(f"file '{p[2].as_posix()}'\n" for p in parts), encoding="utf-8")
    tmp = Path(out_path).with_name(Path(out_path).stem + ".part.mp4")
    cmd = [ffmpeg_exe(), "-y", "-hide_banner", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
           "-t", f"{analysis['duration']:.3f}", "-i", analysis["audio_path"], "-map", "0:v", "-map", "1:a",
           "-c:v", "copy", "-c:a", "aac", "-b:a", "320k", "-shortest", "-movflags", "+faststart", str(tmp)]
    res = subprocess.run(cmd, capture_output=True)
    lst.unlink(missing_ok=True)
    if res.returncode != 0:
        tmp.unlink(missing_ok=True)
        raise RuntimeError("Joining the video parts failed:\n" + res.stderr.decode(errors="ignore")[-2000:])
    tmp.replace(out_path)
    keep = {p[2].name for p in parts}
    for f in parts_dir.glob(f"{tag}_*.mp4"):  # parts of earlier versions of this video
        if f.name not in keep:
            f.unlink(missing_ok=True)
    if stats is not None:
        stats.update(parts=len(parts), redrawn=len(todo))
    return str(out_path)


def changed_share(analysis, shots, fmt, parts_dir, **kw):
    """How much of a full-length render must be drawn again (0..1), for time estimates."""
    try:
        r, settings = renderer_for(analysis, shots, fmt, **kw)
        parts = plan_parts(r, analysis, shots, settings, parts_dir)
        return sum(f1 - f0 for f0, f1, _, ok in parts if not ok) / max(sum(f1 - f0 for f0, f1, _, _ in parts), 1)
    except Exception:  # only an estimate
        return 1.0


def renderer_for(analysis, shots, fmt="16:9 (YouTube)", draft=False, fps=30, effects=1.0,
                 grade="Doom (dark, cold, desaturated)", grain=1.0, t_start=0.0, t_end=None, lyrics=None,
                 lyric_style="Off", lyric_mode="Word by word", title="", subtitle="", title_start=True,
                 title_end=True, hq=False, film="Off", atmosphere="Off", **_):
    """The Renderer (with title layer) and the settings render() uses: (renderer, settings dict)."""
    W, H = FORMATS[fmt]
    if hq and not draft:  # Enhance: 1440p (YouTube also streams 1440p uploads at a much higher quality)
        W, H = W * 4 // 3, H * 4 // 3
    if draft:
        W, H, fps = int(W * DRAFT_SCALE) // 2 * 2, int(H * DRAFT_SCALE) // 2 * 2, 24
    t_end = analysis["duration"] if t_end is None else min(t_end, analysis["duration"])
    clip_len = t_end - t_start
    r = Renderer(analysis, shots, W, H, fps=fps, effects=effects, grade=grade, grain=grain,
                 lyrics=lyrics, lyric_style=lyric_style, lyric_mode=lyric_mode, film=film, atmosphere=atmosphere)
    r.hq = hq
    if title and (title_start or title_end):
        short = clip_len < analysis["duration"] - 0.5
        start_win = (t_start + 0.6, t_start + (3.5 if short else 6.0)) if title_start else None
        end_win = (max(t_start, t_end - (4.0 if short else 7.0)), t_end) if title_end else None
        if lyrics:  # keep the lyrics and the title apart
            first = min((l["start"] for l in lyrics if l["start"] >= t_start), default=None)
            if start_win and first is not None and first < start_win[1]:
                start_win = (start_win[0], max(start_win[0] + 2.0, first - 0.3))
        r.title_layer = TitleLayer(title, subtitle, lyric_style, W, H, start_win, end_win)
    if has_nvenc():
        vcodec = ["-c:v", "h264_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", "19", "-b:v", "0"]
    else:
        vcodec = ["-c:v", "libx264", "-preset", "medium", "-crf", "18"]
    return r, dict(W=W, H=H, fps=fps, draft=draft, effects=effects, grade=grade, grain=grain, hq=hq, film=film,
                   atmosphere=atmosphere, lyric_style=lyric_style, lyric_mode=lyric_mode, vcodec=vcodec)
