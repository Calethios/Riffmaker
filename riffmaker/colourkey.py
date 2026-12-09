"""Keep chosen characters in colour while the rest of the picture is grey.

A character with "keep in colour" ticked stays in colour in grey-world shots (black & white art styles, or a
shot set to "Grey world"). The picture is drawn in colour, then a person-outline finder (YOLO segmentation,
models/yolo11n-seg.pt, runs on the CPU) finds the people in it; the person whose colours best match the
character's own pictures keeps its colour, everything else turns grey. Moving clips get the same treatment
frame by frame (cached as a separate clip file next to the original)."""
import hashlib
import os
import threading
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
from scipy.ndimage import binary_fill_holes, distance_transform_edt, label

MODEL = Path(__file__).resolve().parent.parent / "models" / "yolo11n-seg.pt"
VERSION = 2            # bump when the keying changes: keyed clips are made again
MIN_CONF = 0.3
_yolo = None
_lock = threading.Lock()
_ref_cache = {}


def available():
    return MODEL.exists()


def _model():
    global _yolo
    if _yolo is None:
        from ultralytics import YOLO
        _yolo = YOLO(str(MODEL))
    return _yolo


def people(img, imgsz=960):
    """Person outlines in a PIL picture: list of float masks (H x W, 0..1) at the picture's size, biggest first."""
    if not available():
        return []
    with _lock:
        res = _model().predict(img, conf=MIN_CONF, classes=[0], device="cpu", imgsz=imgsz, retina_masks=True,
                               verbose=False)[0]
    if res.masks is None:
        return []
    masks = res.masks.data.cpu().numpy().astype(np.float32)
    w, h = img.size
    out = []
    for m in masks:
        if m.shape != (h, w):
            m = np.asarray(Image.fromarray((m * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR),
                           np.float32) / 255
        if m.sum() > 0.001 * w * h:  # ignore specks; holes inside a person are part of them
            out.append(np.maximum(m, binary_fill_holes(m > 0.5).astype(np.float32)))
    out.sort(key=lambda m: -m.sum())
    return out


def _hist(arr, mask):
    """Colour fingerprint of the masked pixels: hue x saturation histogram (dark pixels left out)."""
    hsv = np.asarray(Image.fromarray(arr).convert("HSV"))
    sel = (mask > 0.5) & (hsv[..., 2] > 40)
    if sel.sum() < 50:
        return None
    h = hsv[..., 0][sel] // 15            # 18 hue bins
    s = np.minimum(hsv[..., 1][sel] // 32, 7)  # 8 saturation bins
    hist = np.bincount(h.astype(np.int64) * 8 + s, minlength=18 * 8).astype(np.float64)
    return hist / hist.sum()


def _similar(a, b):
    return float(np.sum(np.sqrt(a * b))) if a is not None and b is not None else 0.0


def ref_hist(pictures):
    """Colour fingerprint of a character from its pictures (sheet pictures or the band's own pictures)."""
    pics = [p for p in pictures or [] if p and os.path.exists(p)][:6]
    key = tuple((p, os.path.getmtime(p)) for p in pics)
    if key in _ref_cache:
        return _ref_cache[key]
    total = None
    for p in pics:
        im = Image.open(p).convert("RGB")
        im.thumbnail((768, 768))
        arr = np.asarray(im)
        found = people(im)
        mask = found[0] if found else np.ones(arr.shape[:2], np.float32)
        h = _hist(arr, mask)
        if h is not None:
            total = h if total is None else total + h
    if total is not None:
        total = total / total.sum()
    _ref_cache[key] = total
    return total


def _soften(mask, size):
    m = Image.fromarray((np.clip(mask, 0, 1) * 255).astype(np.uint8))
    m = m.filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.GaussianBlur(max(1.5, size[0] / 900)))
    return np.asarray(m, np.float32)[..., None] / 255


def choose(arr, masks, refs, only_one_listed=False):
    """For each character fingerprint in refs, the person outline that matches it best (each person used once).
    Returns the combined mask (or None when nobody fits)."""
    if not masks or not refs:
        return None
    hists = [_hist(arr, m) for m in masks]
    if only_one_listed and len(masks) == 1 and len(refs) == 1 and _similar(hists[0], refs[0]) >= 0.15:
        return masks[0]  # the only person in a shot with only her: hers, unless the colours are far off
    area = np.array([m.sum() for m in masks], np.float64)
    area = area / area.max()
    used, out = set(), None
    for ref in refs:
        if ref is None:
            continue
        scores = [(_similar(h, ref) + 0.1 * a, i) for i, (h, a) in enumerate(zip(hists, area)) if i not in used]
        if not scores:
            break
        best, i = max(scores)
        if best < 0.3:  # nobody looks like them (the character isn't in the picture)
            continue
        used.add(i)
        out = masks[i] if out is None else np.maximum(out, masks[i])
    return out


def extend(arr, mask, refs=None, work=640):
    """The outline finder's outline is coarse: it often stops short of thin or edge parts (ankles, feet, fingers,
    the top of the head). Refine it with GrabCut: the outline is "surely her", a band around it is "maybe", the rest
    is background; GrabCut then learns her colours and the background's and moves the edge to where she really
    ends. Only parts that touch the outline are added."""
    if mask is None:
        return mask
    import cv2
    inside = mask > 0.5
    if not inside.any():
        return mask
    H, W = inside.shape
    f = min(1.0, work / max(H, W))
    small = cv2.resize(arr, (max(1, int(W * f)), max(1, int(H * f))), interpolation=cv2.INTER_AREA) if f < 1 else arr
    ins = cv2.resize(inside.astype(np.uint8), (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    rows = np.where(ins.any(1))[0]
    reach = max(4, int(0.07 * (rows[-1] - rows[0] + 1)))  # how far her edge may lie outside the outline
    dist_out = distance_transform_edt(~ins)
    dist_in = distance_transform_edt(ins)
    gc = np.full(ins.shape, cv2.GC_BGD, np.uint8)
    gc[dist_out <= reach] = cv2.GC_PR_BGD
    # the finder often clips a standing figure with a straight line above the feet (its box is too short):
    # let GrabCut also look below the outline, under the legs, for the rest of her
    tall = rows[-1] - rows[0] + 1
    low = ins[max(rows[0], rows[-1] - max(2, tall // 20)): rows[-1] + 1].any(0)
    cols = np.where(low)[0]
    if len(cols):
        y1 = min(ins.shape[0], rows[-1] + 1 + int(0.25 * tall))
        x0, x1 = max(0, cols[0] - reach), min(ins.shape[1], cols[-1] + 1 + reach)
        zone = gc[rows[-1] + 1: y1, x0: x1]
        zone[zone == cv2.GC_BGD] = cv2.GC_PR_BGD
    gc[ins] = cv2.GC_PR_FGD
    gc[dist_in > max(2, reach // 3)] = cv2.GC_FGD
    try:
        cv2.grabCut(np.ascontiguousarray(small[..., ::-1]), gc, None, np.zeros((1, 65), np.float64),
                    np.zeros((1, 65), np.float64), 3, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return mask
    fg = (gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)
    lab, _ = label(fg | ins)
    touching = np.unique(lab[ins])
    grown = binary_fill_holes(np.isin(lab, touching[touching > 0]) & (fg | ins))
    if f < 1:
        grown = cv2.resize(grown.astype(np.uint8), (W, H), interpolation=cv2.INTER_LINEAR) > 0
    return np.maximum(mask, (grown & ~inside).astype(np.float32))


def key_picture(img, refs, only_one_listed=False):
    """img (PIL RGB) with everything grey except the people matching refs. Returns (picture, found)."""
    arr = np.asarray(img.convert("RGB"))
    mask = extend(arr, choose(arr, people(img), refs, only_one_listed), refs)
    grey = np.asarray(img.convert("L").convert("RGB"), np.float32)
    if mask is None:
        return Image.fromarray(grey.astype(np.uint8)), False
    a = _soften(mask, img.size)
    out = arr.astype(np.float32) * a + grey * (1 - a)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)), True


def _sat_mask(arr):
    """Fallback for a clip frame where nobody was found: keep only clearly coloured pixels (the picture the clip
    started from was already grey except the character)."""
    s = np.asarray(Image.fromarray(arr).convert("HSV"))[..., 1].astype(np.float32) / 255
    return np.clip((s - 0.12) / 0.15, 0, 1)


def key_clip(src, dst, refs, only_one_listed=False, progress=None, should_stop=None):
    """Write a copy of clip src where only the matching people keep their colour. Frame-to-frame: when nobody is
    found in a frame, the last outline is held for a moment, then clearly coloured pixels are kept."""
    import imageio_ffmpeg
    gen = imageio_ffmpeg.read_frames(str(src))
    meta = gen.__next__()
    w, h = meta["size"]
    fps = meta.get("fps") or 30
    tmp = Path(str(dst) + ".part.mp4")
    writer = imageio_ffmpeg.write_frames(str(tmp), (w, h), fps=fps, codec="libx264", quality=None,
                                         output_params=["-crf", "15"], macro_block_size=1)
    writer.send(None)
    size = 960  # also for small clips: enlarged, the finder misses far fewer people (tested on 832x480 clips)
    last, held, n = None, 0, 0
    try:
        for raw in gen:
            if should_stop:
                should_stop()
            arr = np.frombuffer(raw, np.uint8).reshape(h, w, 3)
            im = Image.fromarray(arr)
            mask = extend(arr, choose(arr, people(im, imgsz=size), refs, only_one_listed), refs, work=416)
            if mask is None and last is not None and held < 8:
                mask, held = last, held + 1
            elif mask is not None:
                last, held = mask, 0
            if mask is None:
                mask = _sat_mask(arr)
            a = _soften(mask, (w, h))
            grey = np.asarray(im.convert("L").convert("RGB"), np.float32)
            out = arr.astype(np.float32) * a + grey * (1 - a)
            writer.send(np.clip(out, 0, 255).astype(np.uint8).tobytes())
            n += 1
            if progress and n % 10 == 0:
                progress(n)
        writer.close()
    except BaseException:
        writer.close()
        tmp.unlink(missing_ok=True)
        raise
    os.replace(tmp, dst)
    return dst


def keyed_name(clip, ref_pictures):
    """Name of the keyed copy of a clip: changes when the clip or the character's pictures change."""
    st = os.stat(clip)
    sig = hashlib.md5(repr([VERSION, str(clip), st.st_size, int(st.st_mtime),
                            [(p, int(os.path.getmtime(p))) for p in ref_pictures if os.path.exists(p)]])
                      .encode()).hexdigest()[:8]
    p = Path(clip)
    return p.with_name(f"{p.stem}_key{sig}{p.suffix}")
