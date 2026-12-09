"""Riffmaker's FramePack worker: turns still pictures into short video clips.

Runs with FramePack's OWN Python (<FramePack folder>\\system\\python\\python.exe), started by
riffmaker/motion.py. Usage:  python framepack_worker.py <jobs.json>

jobs.json = {"webui": "<FramePack webui dir>", "steps": 25, "teacache": true, "keep_gb": 6,
             "jobs": [{"id": "...", "image": "...", "prompt": "...", "seconds": 4.0, "seed": 1, "out": "...mp4",
                       "res": 640  (optional: 640 = 832x480, 384 = 496x288 and much faster)}]}

Prints one line per event, starting with "@@ " followed by JSON, for Riffmaker to read.
Done clips are skipped, so a stopped batch simply continues next time.
"""
import gc
import json
import os
import sys
import time
import traceback


def say(**kw):
    print("@@ " + json.dumps(kw), flush=True)


cfg = json.load(open(sys.argv[1], encoding="utf-8"))
WEBUI = cfg["webui"]
os.chdir(WEBUI)
sys.path.insert(0, WEBUI)
os.environ["HF_HOME"] = os.path.join(WEBUI, "hf_download")
os.environ["HF_HUB_OFFLINE"] = "1"  # models are already downloaded; don't touch the internet

def _watch_parent(pid):
    """Quit when Riffmaker is closed (otherwise this keeps the graphics card busy in the background)."""
    import ctypes
    import threading
    k32 = ctypes.windll.kernel32
    h = k32.OpenProcess(0x00100000, False, int(pid))  # SYNCHRONIZE
    if not h:
        os._exit(3)  # Riffmaker is already gone

    def wait():
        k32.WaitForSingleObject(h, 0xFFFFFFFF)
        os._exit(3)
    threading.Thread(target=wait, daemon=True).start()


if cfg.get("parent_pid"):
    _watch_parent(cfg["parent_pid"])

jobs = [j for j in cfg["jobs"] if not os.path.exists(j["out"])]
if not jobs:
    say(event="finished", made=0)
    sys.exit(0)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from diffusers import AutoencoderKLHunyuanVideo  # noqa: E402
from transformers import (CLIPTextModel, CLIPTokenizer, LlamaModel, LlamaTokenizerFast,  # noqa: E402
                          SiglipImageProcessor, SiglipVisionModel)

from diffusers_helper.bucket_tools import find_nearest_bucket  # noqa: E402
from diffusers_helper.clip_vision import hf_clip_vision_encode  # noqa: E402
from diffusers_helper.hunyuan import encode_prompt_conds, vae_decode, vae_encode  # noqa: E402
from diffusers_helper.memory import (DynamicSwapInstaller, fake_diffusers_current_device, gpu,  # noqa: E402
                                     load_model_as_complete, move_model_to_device_with_memory_preservation,
                                     offload_model_from_device_for_memory_preservation, unload_complete_models)
from diffusers_helper.models.hunyuan_video_packed import HunyuanVideoTransformer3DModelPacked  # noqa: E402
from diffusers_helper.pipelines.k_diffusion_hunyuan import sample_hunyuan  # noqa: E402
from diffusers_helper.utils import (crop_or_pad_yield_mask, resize_and_center_crop, save_bcthw_as_mp4,  # noqa: E402
                                    soft_append_bcthw)

STEPS = int(cfg.get("steps", 25))
TEACACHE = bool(cfg.get("teacache", True))
KEEP_GB = float(cfg.get("keep_gb", 6))
WINDOW = 9  # FramePack's latent window (don't change)
HY = "hunyuanvideo-community/HunyuanVideo"

torch.set_grad_enabled(False)

# ---------- phase 1: text prompts (big 16 GB text model, then freed) ----------
say(event="status", msg="Loading the video AI's text model")
tokenizer = LlamaTokenizerFast.from_pretrained(HY, subfolder="tokenizer")
tokenizer_2 = CLIPTokenizer.from_pretrained(HY, subfolder="tokenizer_2")
text_encoder = LlamaModel.from_pretrained(HY, subfolder="text_encoder", torch_dtype=torch.float16).cpu().eval()
text_encoder_2 = CLIPTextModel.from_pretrained(HY, subfolder="text_encoder_2", torch_dtype=torch.float16).cpu().eval()
text_encoder.requires_grad_(False)
text_encoder_2.requires_grad_(False)
DynamicSwapInstaller.install_model(text_encoder, device=gpu)
fake_diffusers_current_device(text_encoder, gpu)
load_model_as_complete(text_encoder_2, target_device=gpu)

conds = {}
for n, j in enumerate(jobs):
    if j["prompt"] in conds:
        continue
    say(event="status", msg=f"Reading movement instructions {n + 1}/{len(jobs)}")
    lv, cp = encode_prompt_conds(j["prompt"], text_encoder, text_encoder_2, tokenizer, tokenizer_2)
    lv, mask = crop_or_pad_yield_mask(lv, length=512)
    conds[j["prompt"]] = (lv.cpu(), mask.cpu(), cp.cpu())

unload_complete_models(text_encoder, text_encoder_2)
del text_encoder, text_encoder_2
gc.collect()
torch.cuda.empty_cache()

# ---------- phase 2: the video model ----------
say(event="status", msg="Loading the video AI (takes a minute)")
vae = AutoencoderKLHunyuanVideo.from_pretrained(HY, subfolder="vae", torch_dtype=torch.float16).cpu().eval()
feature_extractor = SiglipImageProcessor.from_pretrained("lllyasviel/flux_redux_bfl", subfolder="feature_extractor")
image_encoder = SiglipVisionModel.from_pretrained("lllyasviel/flux_redux_bfl", subfolder="image_encoder",
                                                  torch_dtype=torch.float16).cpu().eval()
# (load from the local folder: this diffusers version asks the internet about sharded models even offline)
from huggingface_hub import snapshot_download  # noqa: E402
transformer = HunyuanVideoTransformer3DModelPacked.from_pretrained(
    snapshot_download("lllyasviel/FramePackI2V_HY", local_files_only=True),
    torch_dtype=torch.bfloat16).cpu().eval()
vae.enable_slicing()
vae.enable_tiling()
transformer.high_quality_fp32_output_for_inference = True
for m in (vae, image_encoder, transformer):
    m.requires_grad_(False)
DynamicSwapInstaller.install_model(transformer, device=gpu)


def make_clip(j, n, total):
    lv, mask, cp = (x.to(gpu) for x in conds[j["prompt"]])
    lv_n, cp_n = torch.zeros_like(lv), torch.zeros_like(cp)
    lv_n, mask_n = crop_or_pad_yield_mask(lv_n, length=512)

    img = np.array(Image.open(j["image"]).convert("RGB"))
    H, W, _ = img.shape
    height, width = find_nearest_bucket(H, W, resolution=640)
    res = int(j.get("res", 640))  # smaller = much faster (Riffmaker upscales it again when rendering)
    if res != 640:
        height, width = (max(16, round(x * res / 640 / 16) * 16) for x in (height, width))
    img = resize_and_center_crop(img, target_width=width, target_height=height)
    pt = (torch.from_numpy(img).float() / 127.5 - 1).permute(2, 0, 1)[None, :, None]

    unload_complete_models()
    load_model_as_complete(vae, target_device=gpu)
    start_latent = vae_encode(pt, vae)
    end_latent = None
    if j.get("end_image"):  # flowing scenes: the clip ends exactly on the next shot's picture
        end = np.array(Image.open(j["end_image"]).convert("RGB"))
        end = resize_and_center_crop(end, target_width=width, target_height=height)
        end_latent = vae_encode((torch.from_numpy(end).float() / 127.5 - 1).permute(2, 0, 1)[None, :, None], vae)
    load_model_as_complete(image_encoder, target_device=gpu)
    img_hidden = hf_clip_vision_encode(img, feature_extractor, image_encoder).last_hidden_state

    dt = transformer.dtype
    lv, lv_n, cp, cp_n, img_hidden = (x.to(dt) for x in (lv, lv_n, cp, cp_n, img_hidden))

    sections = max(round(j["seconds"] * 30 / (WINDOW * 4)), 1)
    paddings = list(reversed(range(sections)))
    if sections > 4:
        paddings = [3] + [2] * (sections - 3) + [1, 0]
    rnd = torch.Generator("cpu").manual_seed(int(j["seed"]))
    history = torch.zeros(size=(1, 16, 1 + 2 + 16, height // 8, width // 8), dtype=torch.float32).cpu()
    pixels = None
    generated = 0
    total_steps = len(paddings) * STEPS
    done_steps = [0]

    for si, pad in enumerate(paddings):
        last = pad == 0
        pad_size = pad * WINDOW
        idx = torch.arange(0, sum([1, pad_size, WINDOW, 1, 2, 16])).unsqueeze(0)
        pre_i, _blank, lat_i, post_i, i2x, i4x = idx.split([1, pad_size, WINDOW, 1, 2, 16], dim=1)
        clean_i = torch.cat([pre_i, post_i], dim=1)
        post, c2x, c4x = history[:, :, :1 + 2 + 16, :, :].split([1, 2, 16], dim=2)
        if si == 0 and end_latent is not None:
            post = end_latent.to(history)  # the first window made is the END of the clip: anchor it there
        clean = torch.cat([start_latent.to(history), post], dim=2)

        unload_complete_models()
        move_model_to_device_with_memory_preservation(transformer, target_device=gpu, preserved_memory_gb=KEEP_GB)
        transformer.initialize_teacache(enable_teacache=TEACACHE, num_steps=STEPS)

        def cb(d):
            done_steps[0] += 1
            say(event="progress", n=n, total=total, frac=done_steps[0] / total_steps)

        lat = sample_hunyuan(
            transformer=transformer, sampler="unipc", width=width, height=height, frames=WINDOW * 4 - 3,
            real_guidance_scale=1.0, distilled_guidance_scale=10.0, guidance_rescale=0.0,
            num_inference_steps=STEPS, generator=rnd,
            prompt_embeds=lv, prompt_embeds_mask=mask, prompt_poolers=cp,
            negative_prompt_embeds=lv_n, negative_prompt_embeds_mask=mask_n, negative_prompt_poolers=cp_n,
            device=gpu, dtype=torch.bfloat16, image_embeddings=img_hidden,
            latent_indices=lat_i, clean_latents=clean, clean_latent_indices=clean_i,
            clean_latents_2x=c2x, clean_latent_2x_indices=i2x, clean_latents_4x=c4x, clean_latent_4x_indices=i4x,
            callback=cb)
        if last:
            lat = torch.cat([start_latent.to(lat), lat], dim=2)
        generated += int(lat.shape[2])
        history = torch.cat([lat.to(history), history], dim=2)

        offload_model_from_device_for_memory_preservation(transformer, target_device=gpu, preserved_memory_gb=8)
        load_model_as_complete(vae, target_device=gpu)
        real = history[:, :, :generated, :, :]
        if pixels is None:
            pixels = vae_decode(real, vae).cpu()
        else:
            sec_frames = (WINDOW * 2 + 1) if last else (WINDOW * 2)
            pixels = soft_append_bcthw(vae_decode(real[:, :, :sec_frames], vae).cpu(), pixels, WINDOW * 4 - 3)
        unload_complete_models()
        if last:
            break

    tmp = j["out"] + ".part.mp4"
    save_bcthw_as_mp4(pixels, tmp, fps=30, crf=16)
    os.replace(tmp, j["out"])


made = 0
for n, j in enumerate(jobs):
    t0 = time.time()
    say(event="start", n=n, total=len(jobs), id=j["id"])
    try:
        make_clip(j, n, len(jobs))
        made += 1
        say(event="done", n=n, total=len(jobs), id=j["id"], out=j["out"], secs=round(time.time() - t0, 1))
    except Exception as e:
        traceback.print_exc()
        say(event="failed", n=n, id=j["id"], error=str(e)[:300])
        unload_complete_models(vae, image_encoder, transformer)
        if "out of memory" in str(e).lower():
            torch.cuda.empty_cache()
say(event="finished", made=made)
