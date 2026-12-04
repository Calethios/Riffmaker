"""Turns a song analysis into a shot list (the edit), cutting on bars.

Quiet parts -> long shots with slow crossfades.
Heavy parts -> short shots with hard cuts.
Shots never cross a section boundary.
Later stages attach an AI prompt / generated image to each shot.
"""
import random

from .analysis import intensity_at

MIN_SHOT = 1.5    # seconds
MAX_SHOT = 12.0   # seconds


def _bars_for(intensity, pace):
    # pace: 0.5 = calmer edit, 1 = normal, 2 = frantic
    i = min(1.0, intensity * pace)
    if i < 0.30:
        return 4
    if i < 0.65:
        return 2
    return 1


def plan_shots(analysis, pace=1.0, seed=7):
    rng = random.Random(seed)
    bars = analysis["bars"]
    duration = analysis["duration"]
    shots = []

    for sec_i, sec in enumerate(analysis["sections"]):
        s0, s1 = sec["start"], sec["end"]
        raw = [s0] + [b for b in bars if s0 + 0.5 < b < s1 - 0.5] + [s1]
        # subdivide any stretch with no bar lines that is longer than a max shot
        grid = [raw[0]]
        for a, b in zip(raw[:-1], raw[1:]):
            n = int((b - a) // MAX_SHOT) + 1 if b - a > MAX_SHOT else 1
            grid.extend(a + (b - a) * k / n for k in range(1, n + 1))
        i = 0
        while i < len(grid) - 1:
            t0 = grid[i]
            n = _bars_for(intensity_at(analysis, t0 + 0.5), pace)
            j = min(i + n, len(grid) - 1)
            # respect min / max shot length
            while j < len(grid) - 1 and grid[j] - t0 < MIN_SHOT:
                j += 1
            while j > i + 1 and grid[j] - t0 > MAX_SHOT:
                j -= 1
            # don't leave a sliver at the end of the section
            if len(grid) - 1 - j == 1 and grid[-1] - grid[j] < MIN_SHOT:
                j = len(grid) - 1
            t1 = grid[j]
            inten = intensity_at(analysis, (t0 + t1) / 2)
            shots.append({
                "id": len(shots),
                "start": round(t0, 3),
                "end": round(t1, 3),
                "section": sec_i,
                "section_label": sec["label"],
                "energy": sec["energy"],
                "intensity": round(inten, 3),
                # transition INTO this shot
                "transition": "crossfade" if inten < 0.4 * (1 / max(pace, 0.5)) else "cut",
                "camera": rng.choice(["push_in", "pull_out", "pan_left", "pan_right", "drift_up", "drift_down"]),
                "prompt": "",
                "image": None,
            })
            i = j

    if shots:
        shots[0]["transition"] = "fade_in"
        shots[-1]["end"] = round(duration, 3)
    return shots


def assign_images(shots, image_paths, sections):
    """Give each shot an image. Sections with the same letter share a pool,
    so a repeating chorus keeps its look."""
    if not image_paths:
        return shots
    labels = sorted({s["label"] for s in sections})
    pools = {lab: [] for lab in labels}
    if len(image_paths) >= len(labels):
        for k, p in enumerate(image_paths):
            pools[labels[k % len(labels)]].append(p)
    else:
        for lab in labels:
            pools[lab] = list(image_paths)
    counters = {lab: 0 for lab in labels}
    last = None
    for shot in shots:
        pool = pools[shot["section_label"]]
        img = pool[counters[shot["section_label"]] % len(pool)]
        counters[shot["section_label"]] += 1
        if img == last and len(pool) > 1:
            img = pool[counters[shot["section_label"]] % len(pool)]
            counters[shot["section_label"]] += 1
        shot["image"] = img
        last = img
    return shots
