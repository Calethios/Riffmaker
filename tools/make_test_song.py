"""Makes a 90 s synthetic doom-ish test track: quiet intro, heavy riff, quiet, heavy."""
import numpy as np, soundfile as sf, sys
sr = 44100; bpm = 72; beat = 60 / bpm
dur = 90; t = np.arange(int(sr * dur)) / sr
out = np.zeros_like(t)
rng = np.random.default_rng(0)
def env(n, d): return np.exp(-np.arange(n) / (sr * d))
heavy = lambda x: (20 <= x < 50) or (65 <= x < 90)
for k in range(int(dur / beat)):
    s = int(k * beat * sr)
    tt = k * beat
    n = int(0.4 * sr)
    seg = slice(s, min(s + n, len(t)))
    m = seg.stop - seg.start
    if heavy(tt) and k % 2 == 0:  # kick
        out[seg] += 0.9 * np.sin(2 * np.pi * 55 * np.arange(m) / sr * (1 + env(m, 0.03))) * env(m, 0.15)
    if heavy(tt) and k % 4 == 2:  # snare
        out[seg] += 0.5 * rng.normal(0, 1, m) * env(m, 0.08)
    if heavy(tt) and k % 16 == 0:  # crash
        out[seg] += 0.4 * rng.normal(0, 1, m) * env(m, 0.3)
# riff: distorted low E / F / D, bar pattern
notes = [41.2, 41.2, 43.65, 36.7]
for b in range(int(dur / (4 * beat))):
    f = notes[b % 4]; s = int(b * 4 * beat * sr); e = min(int((b + 1) * 4 * beat * sr), len(t))
    x = np.arange(e - s) / sr
    tone = np.sin(2 * np.pi * f * x) + 0.5 * np.sin(2 * np.pi * f * 2 * x) + 0.3 * np.sin(2 * np.pi * f * 3.01 * x)
    if heavy(b * 4 * beat):
        out[s:e] += 0.45 * np.tanh(4 * tone)
    else:
        out[s:e] += 0.12 * tone * np.exp(-x / 2.5)
out /= np.abs(out).max() * 1.1
sf.write(sys.argv[1], out, sr)
print("written", sys.argv[1])
