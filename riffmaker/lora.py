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


def steps_for(n_pictures):
    return int(min(max(n_pictures * 90, 900), 1600))


def estimate(n_pictures):
    return jobstatus.speed("lora_prep") + steps_for(n_pictures) * jobstatus.speed("lora_step")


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


def train(project, slot, progress=None):
    """Trains the LoRA for character `slot` on its approved pictures. Caller holds storyboard.GPU_LOCK.
    Returns the lora dict saved in characters.json."""
    global _proc
    project = Path(project).resolve()
    c = chars.get(project, slot)
    pics = [p for p in c.get("approved", []) if Path(p).exists()]
    if len(pics) < MIN_PICTURES:
        raise RuntimeError(f"Tick at least {MIN_PICTURES} good pictures first (now {len(pics)}).")
    name, trigger = _names(project, slot)
    steps = steps_for(len(pics))

    # the training pictures + captions. Things that stay the same (face, outfit) are NOT in the caption,
    # so they are learned into the trigger word; what changes (pose, background) is.
    work = project / "characters" / str(slot) / "lora_train"
    shutil.rmtree(work, ignore_errors=True)
    img_dir = work / "img" / f"1_{trigger}"
    img_dir.mkdir(parents=True)
    for i, p in enumerate(pics):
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
           "--network_module", "networks.lora", "--network_dim", "16", "--network_alpha", "8",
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
            "made": time.strftime("%Y-%m-%d %H:%M"), "outdated": False, "model": key}
    chars.update(project, slot, lora=lora)
    return lora


def remove(project, slot):
    c = chars.get(project, slot)
    if c.get("lora"):
        (chars.LORA_DIR / f"{c['lora']['name']}.safetensors").unlink(missing_ok=True)
    chars.update(project, slot, lora=None)
