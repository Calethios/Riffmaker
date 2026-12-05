"""Face fixing for final pictures: finds faces (YOLO face detector, models/face_yolov8n.pt) and redraws each
one at high resolution with the picture AI (inpainting only the face), steered by the character's approved
face picture. Makes faces sharper and more like the character, like ADetailer does."""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

from . import forge

MODEL = Path(__file__).resolve().parent.parent / "models" / "face_yolov8n.pt"
_yolo = None


def available():
    return MODEL.exists()


def detect(img, min_conf=0.35, min_size=40, max_faces=4):
    """Face boxes (x0, y0, x1, y1), biggest first. Runs on the CPU (the GPU belongs to the picture AI)."""
    global _yolo
    if not available():
        return []
    if _yolo is None:
        from ultralytics import YOLO
        _yolo = YOLO(str(MODEL))
    res = _yolo.predict(img, conf=min_conf, device="cpu", verbose=False)[0]
    boxes = []
    for b in res.boxes.xyxy.tolist():
        x0, y0, x1, y1 = b
        if min(x1 - x0, y1 - y0) >= min_size:
            boxes.append((x0, y0, x1, y1))
    boxes.sort(key=lambda b: -(b[2] - b[0]) * (b[3] - b[1]))
    return boxes[:max_faces]


def _mask(size, box, grow=0.25):
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    m = Image.new("L", size, 0)
    ImageDraw.Draw(m).ellipse((x0 - w * grow, y0 - h * grow * 1.2, x1 + w * grow, y1 + h * grow * 0.8), fill=255)
    return m.filter(ImageFilter.GaussianBlur(4))


def fix(img, prompt, face_ref=None, seed=-1, model_title="", denoise=0.38, mono=False):
    """Returns (picture with faces redrawn, number of faces fixed)."""
    boxes = detect(img)
    if not boxes:
        return img, 0
    refs = [(face_ref, "face", 0.5)] if face_ref else None
    for i, box in enumerate(boxes):
        size = 768 if forge.is_turbo(model_title) else 1024
        img = forge.inpaint(img, _mask(img.size, box), "detailed face, sharp eyes, " + prompt,
                            seed=(seed + i) if seed and seed > 0 else -1, refs=refs, denoise=denoise,
                            size=(size, size), model_title=model_title, mono=mono)
    return img, len(boxes)
