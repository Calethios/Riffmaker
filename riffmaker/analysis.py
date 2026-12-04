"""Song analysis: tempo, beats, bars, sections, intensity curve and big hits.

Tuned for slow, heavy music (doom / proto-metal): cuts are planned on bars,
not every beat, and an "intensity" curve drives how busy the video gets.
"""
import json
from pathlib import Path

import librosa
import numpy as np
from sklearn.cluster import AgglomerativeClustering

SR = 22050
HOP = 512
FPS_FEAT = SR / HOP  # feature frames per second (~43)


def _norm(x, lo_pct=5, hi_pct=95):
    lo, hi = np.percentile(x, lo_pct), np.percentile(x, hi_pct)
    if hi - lo < 1e-9:
        return np.zeros_like(x)
    return np.clip((x - lo) / (hi - lo), 0, 1)


def _smooth(x, seconds):
    n = max(1, int(seconds * FPS_FEAT))
    k = np.hanning(n * 2 + 1)
    k /= k.sum()
    return np.convolve(np.pad(x, n, mode="edge"), k, mode="valid")


def analyze(audio_path, beats_per_bar=4, tempo_feel="auto", progress=None):
    """Analyze a song and return a dict (also JSON-serialisable)."""
    def step(frac, msg):
        if progress:
            progress(frac, desc=msg)

    step(0.05, "Loading song")
    y, sr = librosa.load(str(audio_path), sr=SR, mono=True)
    duration = len(y) / sr

    step(0.15, "Separating drums from melody")
    y_harm, y_perc = librosa.effects.hpss(y)

    step(0.30, "Finding the beat")
    onset_env = librosa.onset.onset_strength(y=y_perc, sr=sr, hop_length=HOP)
    tempo, beat_frames = librosa.beat.beat_track(
        onset_envelope=onset_env, sr=sr, hop_length=HOP, start_bpm=90, tightness=120
    )
    tempo = float(np.atleast_1d(tempo)[0])
    beat_times = librosa.frames_to_time(beat_frames, sr=sr, hop_length=HOP)
    if len(beat_times) > 2:
        tempo = 60.0 / float(np.median(np.diff(beat_times)))

    # Octave sanity: trackers often lock to half/double speed on slow heavy music.
    if tempo_feel == "auto" and len(beat_times) > 2:
        while tempo < 55:
            mids = (beat_times[:-1] + beat_times[1:]) / 2
            beat_times = np.sort(np.concatenate([beat_times, mids]))
            tempo *= 2
        while tempo > 170:
            beat_times = beat_times[::2]
            tempo /= 2

    # Quiet parts (no drums) often get no beats at all: fill gaps on the grid.
    beat_times = _fill_beat_grid(beat_times, 60.0 / max(tempo, 1), duration)

    if tempo_feel == "half-time" and len(beat_times) > 2:
        beat_times = beat_times[::2]
        tempo /= 2
    elif tempo_feel == "double-time" and len(beat_times) > 2:
        mids = (beat_times[:-1] + beat_times[1:]) / 2
        beat_times = np.sort(np.concatenate([beat_times, mids]))
        tempo *= 2

    # Downbeats: pick the beat phase whose beats carry the most low-end punch.
    step(0.40, "Finding bars")
    S_low = np.abs(librosa.stft(y_perc, hop_length=HOP))[:40]  # below ~430 Hz
    low_env = S_low.mean(axis=0)
    beat_idx = librosa.time_to_frames(beat_times, sr=sr, hop_length=HOP)
    beat_idx = np.clip(beat_idx, 0, len(low_env) - 1)
    best_phase, best_score = 0, -1
    for p in range(beats_per_bar):
        score = low_env[beat_idx[p::beats_per_bar]].mean() if len(beat_idx[p::beats_per_bar]) else 0
        if score > best_score:
            best_phase, best_score = p, score
    bar_times = beat_times[best_phase::beats_per_bar]

    # Intensity: loudness + brightness/distortion + onset density, smoothed.
    step(0.55, "Measuring intensity")
    rms = librosa.feature.rms(y=y, hop_length=HOP)[0]
    rms_db = librosa.amplitude_to_db(rms + 1e-9)
    flux = librosa.onset.onset_strength(y=y, sr=sr, hop_length=HOP)
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr, hop_length=HOP)[0]
    n = min(len(rms_db), len(flux), len(centroid))
    raw = 0.55 * _norm(rms_db[:n]) + 0.30 * _norm(_smooth(flux[:n], 1.0)) + 0.15 * _norm(centroid[:n])
    intensity = _norm(_smooth(raw, 1.5), 2, 98)

    # Big hits: strong onsets well above their surroundings, at most one per bar.
    step(0.65, "Finding the big hits")
    bar_len = (60.0 / max(tempo, 1)) * beats_per_bar
    env = onset_env[:n]
    local_mean = _smooth(env, 4.0)
    novelty = env - local_mean
    thresh = novelty.mean() + 3.0 * novelty.std()
    cand = np.where(novelty > thresh)[0]
    hits = []
    for f in cand[np.argsort(-novelty[cand])]:
        t = f / FPS_FEAT
        if all(abs(t - h) > bar_len for h in hits):
            hits.append(t)
    # Sudden jumps in intensity (e.g. the riff kicking in) also count as hits.
    jump = np.diff(_smooth(raw, 0.5), prepend=raw[0])
    jcand = np.where(jump > jump.mean() + 4 * jump.std())[0]
    for f in jcand:
        t = f / FPS_FEAT
        if all(abs(t - h) > bar_len for h in hits):
            hits.append(t)
    hits = sorted(hits)

    # Sections: segment on bar-synchronous timbre + harmony features.
    step(0.75, "Finding song sections")
    sections = _find_sections(y_harm, y, sr, bar_times, duration, intensity)

    step(0.95, "Done")
    return {
        "audio_path": str(audio_path),
        "duration": duration,
        "tempo": tempo,
        "beats_per_bar": beats_per_bar,
        "beats": [float(t) for t in beat_times],
        "bars": [float(t) for t in bar_times],
        "hits": [float(t) for t in hits],
        "sections": sections,
        "intensity_fps": FPS_FEAT,
        "intensity": [round(float(v), 4) for v in intensity],
    }


def _fill_beat_grid(beats, period, duration):
    beats = list(np.asarray(beats, dtype=float))
    if not beats:
        return np.arange(0, duration, period)
    out = []
    t = beats[0]
    while t - period > 0:
        t -= period
    while t < beats[0] - period * 0.5:
        out.append(t)
        t += period
    for a, b in zip(beats[:-1], beats[1:]):
        out.append(a)
        gap = b - a
        if gap > 1.5 * period:
            n = int(round(gap / period))
            out.extend(a + gap * k / n for k in range(1, n))
    out.append(beats[-1])
    t = beats[-1] + period
    while t < duration - 0.1:
        out.append(t)
        t += period
    return np.array(out)


def _find_sections(y_harm, y, sr, bar_times, duration, intensity):
    if len(bar_times) < 8:
        return [{"start": 0.0, "end": duration, "label": "A", "energy": "medium", "mean_intensity": 0.5}]

    chroma = librosa.feature.chroma_cqt(y=y_harm, sr=sr, hop_length=HOP)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, hop_length=HOP, n_mfcc=13)
    n = min(chroma.shape[1], mfcc.shape[1], len(intensity))
    # Energy matters a lot in metal (quiet passage vs full riff), so weight it heavily.
    energy_rows = np.repeat(intensity[None, :n], 8, axis=0) * 2.0
    feats = np.vstack([librosa.util.normalize(chroma[:, :n], axis=1),
                       mfcc[:, :n] / (np.abs(mfcc).max() + 1e-9), energy_rows])
    bar_frames = librosa.time_to_frames(bar_times, sr=sr, hop_length=HOP)
    bar_frames = np.unique(np.clip(bar_frames, 0, feats.shape[1] - 1))
    sync = librosa.util.sync(feats, bar_frames, aggregate=np.median)

    # Roughly one section per ~22 seconds, between 4 and 16 sections.
    k = int(np.clip(round(duration / 22), 4, 16))
    k = min(k, sync.shape[1] - 1)
    bounds = librosa.segment.agglomerative(sync, k)  # indices into bar_frames (+ the pad bar)
    edges_t = [0.0]
    for b in bounds[1:]:
        if b - 1 < len(bar_times):
            edges_t.append(float(bar_times[max(b - 1, 0)]))
    edges_t.append(duration)
    edges_t = sorted(set(round(t, 3) for t in edges_t))

    # Merge tiny sections (< 8 s) into their neighbour.
    merged = [edges_t[0]]
    for t in edges_t[1:-1]:
        if t - merged[-1] >= 8:
            merged.append(t)
    if duration - merged[-1] < 8 and len(merged) > 1:
        merged.pop()
    merged.append(duration)

    # Describe each section by mean features and energy, then group similar ones.
    seg_feats, energies = [], []
    for a, b in zip(merged[:-1], merged[1:]):
        fa, fb = int(a * FPS_FEAT), max(int(b * FPS_FEAT), int(a * FPS_FEAT) + 1)
        seg_feats.append(feats[:, fa:fb].mean(axis=1))
        energies.append(float(np.mean(intensity[fa:min(fb, len(intensity))] if fa < len(intensity) else 0)))
    seg_feats = np.array(seg_feats)

    if len(seg_feats) >= 3:
        n_groups = int(np.clip(round(len(seg_feats) / 2), 2, 5))
        labels = AgglomerativeClustering(n_clusters=n_groups).fit_predict(seg_feats)
    else:
        labels = np.arange(len(seg_feats))

    # Letter labels in order of first appearance (A, B, C...).
    order = {}
    for lab in labels:
        if lab not in order:
            order[lab] = chr(ord("A") + len(order))

    out = []
    for (a, b), lab, e in zip(zip(merged[:-1], merged[1:]), labels, energies):
        energy = "quiet" if e < 0.33 else "medium" if e < 0.62 else "heavy"
        out.append({"start": float(a), "end": float(b), "label": order[lab], "energy": energy,
                    "mean_intensity": round(e, 3)})
    return out


def intensity_at(analysis, t):
    arr = analysis["intensity"]
    i = int(t * analysis["intensity_fps"])
    return arr[min(max(i, 0), len(arr) - 1)]


def save(analysis, path):
    Path(path).write_text(json.dumps(analysis, indent=1))


def load(path):
    return json.loads(Path(path).read_text())
