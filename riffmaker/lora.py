"""Character LoRA training: teaches the picture AI one character (face + outfit) from the approved sheet
pictures, so every storyboard shot shows the same person. Uses kohya sd-scripts in its own Python
(tools/lora-trainer). The LoRA is saved in <Riffmaker>\\loras (Riffmaker's Forge reads that folder) and
is called up in prompts by its trigger word.
"""
import hashlib
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

from PIL import Image

from . import characters as chars
from . import childkill, forge, jobstatus, llm, pictureai, stopper

ROOT = Path(__file__).resolve().parent.parent
TRAINER = ROOT / "tools" / "lora-trainer"
PY = TRAINER / "venv" / "Scripts" / "python.exe"
SCRIPTS = TRAINER / "sd-scripts"
SCRIPT = SCRIPTS / "sdxl_train_network.py"
LOG = ROOT / "logs" / "lora.log"
MIN_PICTURES = 8

_proc = None


def available():
    return PY.exists() and SCRIPT.exists()


def steps_for(n_pictures, more=False):
    steps = min(max(n_pictures * 90, 900), 1600)
    return int(min(steps * 1.5, 2400) if more else steps)


def estimate(n_pictures, more=False):
    t = jobstatus.speed("lora_prep") + steps_for(n_pictures, more) * jobstatus.speed("lora_step")
    if more:  # + the test sheet (picture AI start, 6 pictures, the likeness check)
        t += jobstatus.speed("forge_start") + len(TEST_POSES) * (jobstatus.speed("sheet") + jobstatus.speed("check")) + 60
    return t


# "Train more": after training, 6 pictures in poses and places the sheet didn't have, so the band can see
# whether the LoRA really learned the character (and each gets a "looks like" score).
TEST_POSES = [
    ("close-up portrait, looking at the camera, soft side light", (1024, 1024), "plain dark background"),
    ("medium shot, walking through a dark forest at night", (1216, 832), "dark forest, moonlight"),
    ("full body shot, standing on a cliff in strong wind, seen from below", (832, 1216), "stormy sky"),
    ("medium shot, three-quarter view, sitting by a campfire", (1216, 832), "campfire light, night"),
    ("close-up portrait, side profile, dramatic rim light", (1024, 1024), "dark background"),
    ("wide shot, the whole figure standing in a ruined cathedral", (1216, 832), "ruined gothic cathedral, dust in the light"),
]


def _names(project, slot):
    h = hashlib.md5(str(Path(project).resolve()).encode()).hexdigest()[:4]
    safe = re.sub(r"[^A-Za-z0-9]", "", Path(project).name)[:20]
    return f"rm_{safe}_{h}_c{slot}", f"rfm{h}c{slot}"   # file name, trigger word


def _kill():
    global _proc
    if _proc is not None and _proc.poll() is None:
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(_proc.pid)], capture_output=True)
    _proc = None


stopper.on_stop(_kill)


MIN_SIDE = 1024  # the trainer learns at 1024: smaller own pictures are enlarged first, so it doesn't learn blur


def _small_own(pics):
    out = []
    for p in pics:
        if chars.is_own(p):
            try:
                with Image.open(p) as im:
                    if min(im.size) < MIN_SIDE:
                        out.append(p)
            except OSError:
                pass
    return out


def _enlarge(pics, progress=None):
    """{picture: enlarged PIL image}. Real-ESRGAN through Forge (sharp), or plain resizing when that fails."""
    ims = {p: Image.open(p).convert("RGB") for p in pics}
    out = {}
    try:
        if progress:
            progress(0, desc=f"Enlarging {len(pics)} small picture(s) of your own sharply")
        if forge.upscaler_available():
            if not forge.is_running():
                forge.start()
            for p, im in ims.items():
                scale = min(4.0, MIN_SIDE / min(im.size))
                out[p] = forge.upscale([im], scale)[0]
    except Exception:
        out = {}
    for p, im in ims.items():
        im = out.get(p, im)  # very small pictures: the AI enlarges at most 4x, plain resizing does the rest
        if min(im.size) < MIN_SIDE:
            f = MIN_SIDE / min(im.size)
            out[p] = im.resize((round(im.width * f), round(im.height * f)), Image.LANCZOS)
    return out


def train(project, slot, progress=None, more=False):
    """Trains the LoRA for character `slot` on its approved pictures. Caller holds storyboard.GPU_LOCK.
    more = "Train more": 1.5x the steps and twice the detail (network size), then a test sheet.
    Returns the lora dict saved in characters.json."""
    global _proc
    project = Path(project).resolve()
    c = chars.get(project, slot)
    pics = [p for p in c.get("approved", []) if Path(p).exists()]
    if len(pics) < MIN_PICTURES:
        raise RuntimeError(f"Tick at least {MIN_PICTURES} good pictures first (now {len(pics)}).")
    name, trigger = _names(project, slot)
    steps = steps_for(len(pics), more)
    dim, alpha = ("32", "16") if more else ("16", "8")

    # the training pictures + captions. Things that stay the same (face, outfit) are NOT in the caption,
    # so they are learned into the trigger word; what changes (pose, background) is.
    work = project / "characters" / str(slot) / "lora_train"
    shutil.rmtree(work, ignore_errors=True)
    img_dir = work / "img" / f"1_{trigger}"
    img_dir.mkdir(parents=True)
    small = _small_own(pics)
    big = _enlarge(small, progress) if small else {}
    for i, p in enumerate(pics):
        if p in big:
            dst = img_dir / f"{i:02d}.png"
            big[p].save(dst)
        else:
            dst = img_dir / f"{i:02d}{Path(p).suffix}"
            shutil.copy(p, dst)
        words = chars.pose_words(p)
        bg = next((b for (pw, _, _, _, b) in chars.POSES if pw == words), "")
        dst.with_suffix(".txt").write_text(", ".join(x for x in [trigger, words, bg.split(",")[0]] if x))
    out_dir = work / "out"
    out_dir.mkdir()

    # the trainer needs the whole graphics card
    llm.unload()
    forge.free_vram()
    forge.stop()
    key = pictureai.for_project(project)  # train on the model this project draws with
    model = pictureai.path(key)
    cmd = [str(PY), str(SCRIPT),
           "--pretrained_model_name_or_path", str(model),
           "--train_data_dir", str(work / "img"), "--output_dir", str(out_dir), "--output_name", name,
           "--save_model_as", "safetensors", "--caption_extension", ".txt",
           "--resolution", "1024,1024", "--enable_bucket", "--min_bucket_reso", "640", "--max_bucket_reso", "1536",
           "--network_module", "networks.lora", "--network_dim", dim, "--network_alpha", alpha,
           "--network_train_unet_only", "--cache_text_encoder_outputs", "--cache_latents",
           "--learning_rate", "1.5e-4", "--lr_scheduler", "cosine", "--lr_warmup_steps", "60",
           "--optimizer_type", "AdamW8bit", "--max_train_steps", str(steps), "--train_batch_size", "1",
           "--mixed_precision", "bf16", "--save_precision", "fp16", "--gradient_checkpointing", "--sdpa",
           "--no_half_vae", "--max_data_loader_n_workers", "0", "--seed", "42",
           # text tokenizers copied from Forge (tools/lora-trainer/tokenizers): no internet needed
           "--tokenizer_cache_dir", str(TRAINER / "tokenizers")]
    env = {k: v for k, v in os.environ.items()
           if k.upper() not in ("VIRTUAL_ENV", "PYTHONHOME", "PYTHONPATH", "NODEFAULTCURRENTDIRECTORYINEXEPATH")}
    env.update(PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    LOG.parent.mkdir(exist_ok=True)
    log = open(LOG, "a", encoding="utf-8", errors="ignore")
    log.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')}  LoRA {name}: {len(pics)} pictures, {steps} steps\n")
    if progress:
        progress(0, desc="Starting the trainer and preparing the pictures (2-3 min)")
    t0 = time.time()
    t_steps = None
    _proc = subprocess.Popen(cmd, cwd=str(SCRIPTS), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             stdin=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW)
    childkill.adopt(_proc.pid)
    buf = b""
    try:
        while True:
            ch = _proc.stdout.read(256)
            if not ch:
                break
            log.write(ch.decode("utf-8", "ignore"))
            buf = (buf + ch)[-600:]
            m = re.findall(rb"steps:\s+\d+%\|[^|]*\|\s*(\d+)/(\d+)", buf)
            if m and progress:
                done, total = int(m[-1][0]), int(m[-1][1])
                if done and t_steps is None:
                    t_steps = (time.time(), done)
                left = ""
                if t_steps and done > t_steps[1] + 5:
                    per = (time.time() - t_steps[0]) / (done - t_steps[1])
                    left = f", about {jobstatus.fmt(per * (total - done))} left"
                progress(done / max(total, 1), desc=f"Learning the character: step {done}/{total}{left}")
            stopper.check()
        _proc.wait()
    finally:
        log.close()
        rc = _proc.returncode if _proc else -1
        _proc = None
    stopper.check()
    made = out_dir / f"{name}.safetensors"
    if rc != 0 or not made.exists():
        raise RuntimeError(f"The LoRA training failed (see {LOG}).")
    if t_steps:
        jobstatus.learn("lora_step", (time.time() - t_steps[0]) / max(steps - t_steps[1], 1))
        jobstatus.learn("lora_prep", t_steps[0] - t0)
    chars.LORA_DIR.mkdir(exist_ok=True)
    shutil.copy(made, chars.LORA_DIR / made.name)
    shutil.rmtree(work, ignore_errors=True)
    lora = {"name": name, "trigger": trigger, "weight": 0.85, "steps": steps, "trained_on": pics,
            "made": time.strftime("%Y-%m-%d %H:%M"), "outdated": False, "model": key, "more": bool(more)}
    for f in (project / "characters" / str(slot)).glob("lora_test_*.png"):
        f.unlink(missing_ok=True)  # an earlier test sheet belongs to the old LoRA
    chars.update(project, slot, lora=lora)
    if more:
        lora = test_sheet(project, slot, progress=progress)
    return lora


def test_sheet(project, slot, progress=None):
    """Draws the character with its new LoRA in 6 new poses/places and scores how alike each one is.
    Caller holds storyboard.GPU_LOCK. Saves lora["test"] = [{"path", "score", "diff"}]."""
    from .storyboard import _ensure_forge, ART_STYLES, is_mono, colour_words
    project = Path(project)
    c = chars.get(project, slot)
    L = c["lora"]
    style = pictureai.project_art_style(project)
    words = ART_STYLES.get(style) or "highly detailed"
    mono = is_mono(style) and not c.get("keep_colour")  # 'keep in colour' characters: colour test pictures
    if not mono:
        words = colour_words(words)
    forge.refresh_loras()
    model = _ensure_forge(progress, project, style)
    forge.refresh_loras()
    test = []
    seed = 1234 + int(slot)
    for n, (pose, size, bg) in enumerate(TEST_POSES):
        stopper.check()
        if progress:
            progress(n / len(TEST_POSES), desc=f"Test picture {n + 1}/{len(TEST_POSES)} with the new LoRA")
        parts = [pose, f"{L['trigger']} {chars.label(c)}"]
        if (c.get("outfit") or "").strip():
            parts.append(f"({c['outfit'].strip()}:1.15)")
        parts += [bg, words, "highly detailed, sharp focus", f"<lora:{L['name']}:{L.get('weight', 0.85)}>"]
        img, _ = forge.txt2img(", ".join(parts), *size, seed=seed + n, model_title=model, mono=mono)
        p = project / "characters" / str(slot) / f"lora_test_{n}.png"
        img.save(p)
        test.append({"path": str(p), "score": None, "diff": ""})
    # how alike: the story AI compares each test picture with the approved pictures
    forge.free_vram()
    forge.stop()
    llm.start()
    for n, t in enumerate(test):
        stopper.check()
        if progress:
            progress(n / len(test), desc=f"Checking how alike test picture {n + 1}/{len(test)} is")
        try:
            t["score"], t["diff"] = chars.likeness(c, t["path"])
        except Exception as e:  # a check that fails doesn't spoil the LoRA
            t["diff"] = f"(check failed: {str(e)[:60]})"
    llm.unload()
    L = dict(L, test=test)
    chars.update(project, slot, lora=L)
    return L


def remove(project, slot):
    c = chars.get(project, slot)
    if c.get("lora"):
        (chars.LORA_DIR / f"{c['lora']['name']}.safetensors").unlink(missing_ok=True)
    chars.update(project, slot, lora=None)
