"""Stage 3: lyrics .txt -> timed lines and words.

1. Demucs pulls the vocals away from the band (saved as vocals.wav in the project).
2. stable-ts (Whisper large-v3-turbo) lines the lyrics up with the vocals, word by word.
3. The user fixes anything wrong in the timing editor, or taps along with the spacebar.

Saved as <project>/lyrics.json:
  [{"text", "start", "end", "words": [{"w", "start", "end"}], "conf", "source"}]
"""
import difflib
import gc
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import soundfile as sf

WHISPER_MODEL = "large-v3-turbo"
LANGUAGES = {"English": "en", "Dutch": "nl", "German": "de", "French": "fr", "Spanish": "es",
             "Swedish": "sv", "Norwegian": "no", "Finnish": "fi", "Italian": "it", "Portuguese": "pt"}


# ---------------- text ----------------
def parse_txt(text):
    """One sung line per text line. Blank lines and [Chorus]-style tags are skipped."""
    lines = []
    for raw in text.replace("\r", "").split("\n"):
        line = raw.strip()
        if not line or re.fullmatch(r"[\[\(].*[\]\)]", line):
            continue
        lines.append(line)
    return lines


def path(project):
    return Path(project) / "lyrics.json"


def load(project):
    p = path(project)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def save(project, lines):
    lines = sorted(lines, key=lambda l: l["start"])
    path(project).write_text(json.dumps(lines, indent=1, ensure_ascii=False), encoding="utf-8")
    return lines


# ---------------- GPU helpers ----------------
def _free_gpu():
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass


# ---------------- 1. vocals ----------------
def separate_vocals(project, song_path, progress=None):
    out = Path(project) / "vocals.wav"
    if out.exists():
        return str(out)
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    if progress:
        progress(0.05, desc="Loading the vocal separator")
    model = get_model("htdemucs")
    model.eval()
    import librosa
    wav, sr = librosa.load(str(song_path), sr=model.samplerate, mono=False)
    if wav.ndim == 1:
        wav = np.stack([wav, wav])
    mix = torch.tensor(wav, dtype=torch.float32)
    ref = mix.mean(0)
    mix = (mix - ref.mean()) / (ref.std() + 1e-8)
    if progress:
        progress(0.15, desc="Separating vocals from the band (1-3 minutes)")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with torch.no_grad():
        sources = apply_model(model, mix[None], device=device, split=True, overlap=0.25, progress=False)[0]
    vocals = sources[model.sources.index("vocals")] * (ref.std() + 1e-8) + ref.mean()
    sf.write(out, vocals.cpu().numpy().T, model.samplerate)
    del model, sources, mix
    _free_gpu()
    return str(out)


# ---------------- 2. alignment ----------------
SURE = 0.6  # lines at or above this were really heard in the vocals (or set by hand)


def is_sure(line):
    return line.get("source") in ("tapped", "edited") or (line.get("source") == "heard" and line.get("conf", 0) >= SURE)


def _norm(s):
    s = unicodedata.normalize("NFKD", s.lower())
    return "".join(c for c in s if c.isalnum())


def _match_transcript(lines, heard):
    """Match the lyric lines to what Whisper heard, letter by letter (so 'night fall' = 'Nightfall').
    heard = [(word, start, end)]. Returns timed lines; conf = share of the line's letters that were heard."""
    L, l_word = [], []          # lyric letters and (line, word) they belong to
    for i, line in enumerate(lines):
        for j, w in enumerate(line.split()):
            for c in _norm(w):
                L.append(c)
                l_word.append((i, j))
    T, t_word = [], []
    for k, (w, _, _) in enumerate(heard):
        for c in _norm(w):
            T.append(c)
            t_word.append(k)
    sm = difflib.SequenceMatcher(None, "".join(L), "".join(T), autojunk=False)
    hits = {}  # (line, word) -> set of heard word indexes ; plus matched letter counts per line
    got = [0] * len(lines)
    for a, b, size in sm.get_matching_blocks():
        if size < 3:  # tiny matches are coincidence
            continue
        for d in range(size):
            i, j = l_word[a + d]
            hits.setdefault((i, j), set()).add(t_word[b + d])
            got[i] += 1
    total = [max(1, sum(len(_norm(w)) for w in line.split())) for line in lines]

    out = []
    for i, text in enumerate(lines):
        words = text.split()
        times = []
        for j, w in enumerate(words):
            ks = hits.get((i, j))
            times.append((min(heard[k][1] for k in ks), max(heard[k][2] for k in ks)) if ks else None)
        known = [t for t in times if t]
        conf = got[i] / total[i]
        if known:  # drop stray words that landed far from the rest of the line
            before = len(known)
            mid = float(np.median([t[0] for t in known]))
            span = 2.0 + len(words) * 1.2
            times = [t if t and abs(t[0] - mid) <= span else None for t in times]
            known = [t for t in times if t]
            conf *= len(known) / before
        if not known:
            out.append({"text": text, "start": None, "end": None, "words": [], "conf": 0.0, "source": "heard"})
            continue
        start, end = known[0][0], max(t[1] for t in known)
        line = {"text": text, "start": round(start, 3), "end": round(max(end, start + 0.3), 3),
                "conf": round(min(conf, 1.0), 2), "source": "heard"}
        # words that weren't heard: spread them between their heard neighbours
        spread_words(line)
        for j, t in enumerate(times):
            if t:
                line["words"][j].update(start=round(t[0], 3), end=round(t[1], 3))
        for j in range(1, len(line["words"])):  # keep word times in order
            pw, w = line["words"][j - 1], line["words"][j]
            w["start"] = max(w["start"], pw["start"])
            w["end"] = max(w["end"], w["start"] + 0.05)
        out.append(line)
    # a line can't start before the previous sure line: otherwise it's a wrong match
    last = 0.0
    for line in out:
        if line["start"] is None:
            continue
        if line["start"] < last - 0.3:
            line.update(start=None, end=None, conf=0.0, words=[])
        elif line["conf"] >= 0.5:
            last = line["start"]
    return out


def _fill_gaps(model, audio16k, out, lang, sr=16000):
    """Lines that weren't heard: force-align them, but only inside the gap between heard lines.
    These stay marked as 'not sure'."""
    total = len(audio16k) / sr
    i = 0
    while i < len(out):
        if out[i]["start"] is not None and out[i]["conf"] >= 0.5:
            i += 1
            continue
        j = i
        while j < len(out) and not (out[j]["start"] is not None and out[j]["conf"] >= 0.5):
            j += 1
        a = out[i - 1]["end"] if i > 0 else 0.0
        b = out[j]["start"] if j < len(out) else total
        group = out[i:j]
        texts = [l["text"] for l in group]
        placed = False
        if b - a >= 0.8 * len(group):
            try:
                res = model.align(audio16k[int(a * sr):int(b * sr)], "\n".join(texts), language=lang,
                                  original_split=True, verbose=None)
                segs = res.segments
                if len(segs) == len(group):
                    for line, s in zip(group, segs):
                        ws = [w for w in s.words if w.end > w.start]
                        if not ws:
                            continue
                        line.update(start=round(a + ws[0].start, 3), end=round(a + ws[-1].end, 3),
                                    words=[{"w": w.word.strip(), "start": round(a + w.start, 3),
                                            "end": round(a + w.end, 3)} for w in ws],
                                    conf=0.3, source="guessed")
                        if len(line["words"]) != len(line["text"].split()):
                            spread_words(line)
                    placed = all(l["start"] is not None for l in group)
            except Exception:
                placed = False
        if not placed:  # last resort: spread evenly over the gap
            step = (b - a) / max(len(group), 1)
            for k, line in enumerate(group):
                if line["start"] is None or line["source"] != "guessed":
                    line.update(start=round(a + k * step, 3), end=round(a + (k + 1) * step - 0.1, 3),
                                conf=0.1, source="guessed")
                    spread_words(line)
        i = j
    return out


def align(project, song_path, lyrics_text, language="English", progress=None):
    """Whisper writes down what it hears in the vocals; the lyrics are matched to that.
    (Forcing the lyrics onto the audio failed badly on real songs: whole verses shifted by many seconds.)"""
    lines = parse_txt(lyrics_text)
    if not lines:
        raise ValueError("The lyrics file has no lines.")
    (Path(project) / "lyrics.txt").write_text("\n".join(lines), encoding="utf-8")
    vocals = separate_vocals(project, song_path, progress)

    import librosa
    import stable_whisper
    if progress:
        progress(0.45, desc="Loading the lyric listener (first time downloads ~1.6 GB)")
    model = stable_whisper.load_model(WHISPER_MODEL, device="cuda")
    lang = LANGUAGES.get(language, "en")
    audio16k, _ = librosa.load(vocals, sr=16000, mono=True)  # in memory: no external ffmpeg needed
    if progress:
        progress(0.6, desc="Listening to the vocals")
    res = model.transcribe(audio16k, language=lang, vad=False, word_timestamps=True, regroup=False,
                           condition_on_previous_text=False, verbose=None)
    heard = [(w.word, float(w.start), float(w.end)) for s in res.segments for w in s.words if w.end > w.start]
    if progress:
        progress(0.8, desc="Matching your lyrics to what was heard")
    out = _match_transcript(lines, heard)
    _fill_gaps(model, audio16k, out, lang)
    del model
    _free_gpu()
    out = [l for l in out if l["start"] is not None]
    _fix_overlaps(out)
    return save(project, out)


def align_old(project, song_path, lyrics_text, language="English", progress=None):
    """Previous method (forced alignment of the whole text). Kept for comparison."""
    lines = parse_txt(lyrics_text)
    vocals = separate_vocals(project, song_path, progress)
    import librosa
    import stable_whisper
    model = stable_whisper.load_model(WHISPER_MODEL, device="cuda")
    audio16k, _ = librosa.load(vocals, sr=16000, mono=True)
    result = model.align(audio16k, "\n".join(lines), language=LANGUAGES.get(language, "en"),
                         original_split=True, verbose=None)
    segs = result.segments
    out = []
    # original_split keeps one segment per lyric line; fall back to word-count matching if not
    if len(segs) == len(lines):
        groups = [(lines[i], segs[i].words) for i in range(len(lines))]
    else:
        words = [w for s in segs for w in s.words]
        groups, k = [], 0
        for line in lines:
            n = len(line.split())
            groups.append((line, words[k:k + n]))
            k += n
    for text, ws in groups:
        ws = [w for w in ws if w.end > w.start] or ws
        if not ws:
            continue
        probs = [getattr(w, "probability", 0.5) or 0.0 for w in ws]
        out.append({
            "text": text,
            "start": round(float(ws[0].start), 3),
            "end": round(float(ws[-1].end), 3),
            "words": [{"w": w.word.strip(), "start": round(float(w.start), 3), "end": round(float(w.end), 3)}
                      for w in ws],
            "conf": round(float(np.mean(probs)), 2),
            "source": "auto",
        })
    if progress:
        progress(0.85, desc="Double-checking lines that look wrong")
    _repair(model, audio16k, out, LANGUAGES.get(language, "en"))
    del model
    _free_gpu()
    _fix_overlaps(out)
    return save(project, out)


def _looks_wrong(line, prev_end):
    n = len(line["text"].split())
    dur = line["end"] - line["start"]
    return (line["conf"] < 0.35 or dur > max(4.0, n * 1.0) or line["start"] < prev_end - 0.5)


def _repair(model, audio16k, out, lang, sr=16000):
    """Re-align suspicious lines one at a time, only searching between their trusted neighbours."""
    total = len(audio16k) / sr
    for i, line in enumerate(out):
        prev_end = out[i - 1]["end"] if i > 0 else 0.0
        if not _looks_wrong(line, prev_end):
            continue
        nxt = next((o["start"] for o in out[i + 1:] if not _looks_wrong(o, 0) and o["start"] > prev_end + 0.5), total)
        a, b = prev_end, min(total, nxt)
        if b - a < 1.0:
            continue
        clip = audio16k[int(a * sr):int(b * sr)]
        try:
            res = model.align(clip, line["text"], language=lang, verbose=None)
        except Exception:
            continue
        ws = [w for s in res.segments for w in s.words if w.end > w.start]
        if not ws:
            continue
        # keep only the first run of words (the line is sung once in this window)
        start = a + float(ws[0].start)
        n = len(line["text"].split())
        ws = ws[:n]
        end = a + float(ws[-1].end)
        conf = float(np.mean([getattr(w, "probability", 0.5) or 0.0 for w in ws]))
        if end - start > max(4.0, n * 1.0):
            end = start + max(2.0, n * 0.6)
        line.update(start=round(start, 3), end=round(end, 3), conf=round(max(conf, 0.3), 2),
                    words=[{"w": w.word.strip(), "start": round(a + float(w.start), 3),
                            "end": round(a + float(w.end), 3)} for w in ws], source="auto-repaired")
        if len(line["words"]) < n:
            spread_words(line)


def _fix_overlaps(lines):
    lines.sort(key=lambda l: l["start"])
    for a, b in zip(lines[:-1], lines[1:]):
        if a["end"] > b["start"] - 0.05:
            a["end"] = max(a["start"] + 0.3, b["start"] - 0.05)
            for w in a["words"]:
                w["end"] = min(w["end"], a["end"])
                w["start"] = min(w["start"], w["end"])
    return lines


def spread_words(line):
    """Evenly spread a line's words over its time (used after manual timing)."""
    words = line["text"].split()
    dur = max(line["end"] - line["start"], 0.1)
    weights = [len(w) + 2 for w in words]
    tot = sum(weights)
    t = line["start"]
    out = []
    for w, wt in zip(words, weights):
        d = dur * wt / tot
        out.append({"w": w, "start": round(t, 3), "end": round(t + d, 3)})
        t += d
    line["words"] = out
    return line


# ---------------- 3. manual edits ----------------
def from_taps(project, texts, taps, duration):
    """taps[i] = start time of line i (tapped with the spacebar). Lines without a tap are dropped."""
    lines = []
    pairs = [(t, s) for t, s in zip(texts, taps) if s is not None]
    for k, (text, start) in enumerate(pairs):
        nxt = pairs[k + 1][1] if k + 1 < len(pairs) else duration
        n_words = len(text.split())
        end = min(nxt - 0.1, start + max(2.0, n_words * 0.55 + 0.8), duration)
        line = {"text": text, "start": round(start, 3), "end": round(max(end, start + 0.5), 3),
                "conf": 1.0, "source": "tapped"}
        lines.append(spread_words(line))
    return save(project, lines)


def refine_tapped(project, song_path, language="English"):
    """Keep the user's tapped start times, let the aligner find word timing and line ends near them."""
    lines = load(project)
    if not lines:
        return lines
    try:
        import librosa
        import stable_whisper
        vocals = separate_vocals(project, song_path)
        audio16k, _ = librosa.load(vocals, sr=16000, mono=True)
        model = stable_whisper.load_model(WHISPER_MODEL, device="cuda")
    except Exception:
        return lines
    sr, total = 16000, len(audio16k) / 16000
    for i, line in enumerate(lines):
        if line.get("source") != "tapped":
            continue
        a = max(0.0, line["start"] - 0.4)
        b = min(total, lines[i + 1]["start"] if i + 1 < len(lines) else total, line["start"] + 15)
        try:
            res = model.align(audio16k[int(a * sr):int(b * sr)], line["text"],
                              language=LANGUAGES.get(language, "en"), verbose=None)
        except Exception:
            continue
        ws = [w for s in res.segments for w in s.words if w.end > w.start][:len(line["text"].split())]
        if not ws:
            continue
        first, last = a + float(ws[0].start), a + float(ws[-1].end)
        if abs(first - line["start"]) > 1.5:   # aligner disagrees with the tap: trust the tap
            continue
        shift = line["start"] - first          # pin the first word to the tap
        line["words"] = [{"w": w.word.strip(), "start": round(a + float(w.start) + shift, 3),
                          "end": round(a + float(w.end) + shift, 3)} for w in ws]
        line["end"] = round(min(last + shift + 0.2, b), 3)
        if len(line["words"]) < len(line["text"].split()):
            spread_words(line)
    del model
    _free_gpu()
    return save(project, _fix_overlaps(lines))


def shift_line(project, idx, seconds, also_following=False):
    lines = load(project)
    for i, l in enumerate(lines):
        if i == idx or (also_following and i > idx):
            l["start"] = round(max(0, l["start"] + seconds), 3)
            l["end"] = round(max(l["start"] + 0.2, l["end"] + seconds), 3)
            for w in l["words"]:
                w["start"] = round(max(0, w["start"] + seconds), 3)
                w["end"] = round(max(0, w["end"] + seconds), 3)
    return save(project, lines)


def _parse_time(v):
    if isinstance(v, (int, float)):
        return float(v)
    v = str(v).strip()
    if ":" in v:
        m, s = v.split(":", 1)
        return int(m) * 60 + float(s)
    return float(v)


def fmt_time(t):
    return f"{int(t) // 60}:{t % 60:05.2f}"


def from_table(project, rows):
    """Apply edits from the timing table. Words are re-spread when a line's timing changed."""
    old = load(project) or []
    new = []
    for i, r in enumerate(rows):
        try:
            start, end, text = _parse_time(r[1]), _parse_time(r[2]), str(r[3]).strip()
        except (ValueError, IndexError):
            continue
        if not text:
            continue
        line = {"text": text, "start": round(start, 3), "end": round(max(end, start + 0.2), 3),
                "conf": 1.0, "source": "edited", "words": []}
        prev = old[i] if i < len(old) else None
        if prev and abs(prev["start"] - line["start"]) < 1e-3 and abs(prev["end"] - line["end"]) < 1e-3 \
                and prev["text"] == text:
            line = prev
        else:
            spread_words(line)
        new.append(line)
    return save(project, new)


def table_rows(lines):
    return [[i + 1, fmt_time(l["start"]), fmt_time(l["end"]), l["text"],
             "✔" if l.get("source") in ("tapped", "edited") else
             "sure" if is_sure(l) else ("check" if l.get("source") == "heard" else "guessed")]
            for i, l in enumerate(lines)]


def clip(project, song_path, start, end, pad=0.4):
    """Short audio clip of one line, for checking its timing."""
    data, sr = sf.read(str(song_path), always_2d=True)
    a, b = max(0, int((start - pad) * sr)), min(len(data), int((end + pad) * sr))
    out = Path(project) / "line_check.wav"
    sf.write(out, data[a:b], sr)
    return str(out)


def lines_between(lines, t0, t1):
    return [l["text"] for l in (lines or []) if l["start"] < t1 and l["end"] > t0]
