# Riffmaker

Makes music videos for your own songs, on your own PC, for free. Built for epic heavy, doom and
proto-metal, but works for any song.

- Listens to the song: tempo, bars, quiet and heavy parts, big hits. Cuts land on the bars.
- A local story AI interviews you about the song and plans the video, part by part.
- Draws every shot with Stable Diffusion (Forge), keeps your characters consistent
  (character sheets + LoRA training), checks each picture and redraws bad ones.
- Optional moving shots (FramePack), on-screen lyrics synced to the vocals, film looks, smoke, embers.
- Exports 16:9 for YouTube and 9:16 for Shorts.

Everything runs locally. No paid services, no uploads.

## Install

1. Download `Riffmaker-Setup-<version>.exe` from [Releases](https://github.com/Calethios/Riffmaker/releases)
   (about 16 MB).
2. Run it. Windows may say "Windows protected your PC" (the installer isn't signed): click
   **More info → Run anyway**.
3. Choose the parts. For Forge, Ollama and FramePack you can pick **"I already have it"** and
   point to its folder, or let the installer download it.
4. A console window downloads and installs everything (an hour or more; keep the internet on).
   If it stops, start **Repair Riffmaker** from the Start menu: it continues where it stopped.

Riffmaker checks for updates itself (box "Updates and parts" at the top of the app), for itself
and for its parts (only versions tested with Riffmaker).

## What you need

- Windows 10/11, NVIDIA graphics card with 12 GB (RTX 4070 or better), 32 GB RAM
- About 40 GB free disk space (more with moving shots)
- [Stable Diffusion WebUI Forge](https://github.com/lllyasviel/stable-diffusion-webui-forge),
  [Ollama](https://ollama.com) with `gemma3:12b`, optionally
  [FramePack](https://github.com/lllyasviel/FramePack): the installer downloads them, or uses the
  ones you already have
- The installer brings Python 3.10 and the packages in `requirements.txt`

## How to use

Double-click the Riffmaker shortcut on the desktop (or `Start Riffmaker.bat`); the app opens in your browser.

📖 **[Riffmaker Manual.pdf](Riffmaker%20Manual.pdf)**: the full manual with screenshots of every step (also in the
Start menu after installing). A short version is in `HOW TO USE.txt`.

## Licence

Free for non-commercial use: [PolyForm Noncommercial 1.0.0](LICENSE.md). The picture and story AIs
that Riffmaker downloads have their own licences.
