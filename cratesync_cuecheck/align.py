"""Audio alignment: does a new file hold the same audio as the old one, and how far is it
shifted? Used by the cue check, and by cratesync's ripper to line a take up with its original."""
import json
import os
import subprocess
from dataclasses import dataclass, fields

import numpy as np

RATE = 11025  # decode rate for the alignment: 0.09 ms steps, plenty for a 10 ms decision


FAR = 1.0  # seconds: slices this far from the rest are false matches, not skips


@dataclass(frozen=True)
class Thresholds:
    """Starting guesses from the build guide; tune in config.toml (cuecheck_<name>)."""
    max_duration_diff: float = 1.0  # seconds
    window: float = 10.0            # seconds per compared slice
    step: float = 5.0               # a slice starts every this many seconds, start to end
    agree_ms: float = 2.0           # every confident slice must be within this of the others
    keep_ms: float = 10.0           # offsets below this leave the cues alone
    min_confidence: float = 0.8     # normalized correlation for a slice to count (real matches: 0.98)

    @classmethod
    def from_config(cls, cfg: dict) -> "Thresholds":
        return cls(**{f.name: float(cfg[f"cuecheck_{f.name}"]) for f in fields(cls)
                      if f"cuecheck_{f.name}" in cfg})


@dataclass(frozen=True)
class Result:
    kind: str                 # "kept" | "shifted" | "no_match"
    offset: float = 0.0       # seconds the new audio starts later than the old
    confidence: float = 0.0
    reason: str = ""


def probe(path: str) -> tuple[float, int, int]:
    """(duration seconds, sample rate, channels) from ffprobe."""
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
                          "stream=sample_rate,channels:format=duration", "-of", "json", path],
                         capture_output=True, text=True, check=True).stdout
    info = json.loads(out)
    stream = info["streams"][0]
    return float(info["format"]["duration"]), int(stream["sample_rate"]), int(stream["channels"])


def decode(path: str, seconds: float, start: float = 0.0) -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(start), "-t", str(seconds), "-i", path, "-ac", "1",
                          "-ar", str(RATE), "-f", "f32le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32).astype(np.float64)


def find_offset(old: np.ndarray, new: np.ndarray) -> tuple[float, float]:
    """(seconds new lags old, normalized correlation 0-1) by FFT cross-correlation."""
    a, b = old - old.mean(), new - new.mean()
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    if norm == 0:
        return 0.0, 0.0  # silence on either side: nothing to align
    size = 1 << (len(a) + len(b) - 1).bit_length()
    corr = np.fft.irfft(np.fft.rfft(b, size) * np.conj(np.fft.rfft(a, size)), size)
    k = int(np.argmax(corr))
    lag = k - size if k > len(b) - 1 else k  # indices past the valid positive lags wrap round
    return lag / RATE, float(corr[k] / norm)


def slices(old_path: str, new_path: str, th: Thresholds, d_old: float | None = None,
           d_new: float | None = None) -> list[tuple[float, float, float]]:
    """[(slice start s, seconds new lags old, confidence)] for every confident slice."""
    d_old = d_old if d_old is not None else probe(old_path)[0]
    d_new = d_new if d_new is not None else probe(new_path)[0]
    span = max(0.0, min(d_old, d_new) - th.window)
    a, b = decode(old_path, d_old + 1), decode(new_path, d_new + 1)
    w, reach = int(th.window * RATE), int(3 * RATE)  # rippers trim up to ~2.2 s at the start
    found = []
    starts = sorted(set(np.arange(0.0, span, th.step).tolist()) | {span}) if span else [0.0]  # the last one ends at the end
    prev = None
    for start in starts:
        i = int(start * RATE)
        # After the first match, look only near the last offset: skips move it by < 0.5 s.
        r = reach if prev is None else int(0.5 * RATE)
        j = max(0, i + (0 if prev is None else round(prev * RATE)) - r)
        lag, _ = find_offset(a[i:i + w], b[j:j + w + 2 * r])
        k = j + round(lag * RATE)  # where a's slice sits in b: score it on exactly that much audio
        x = a[i:i + w]
        y = b[max(k, 0):max(k, 0) + len(x)]  # the decode can end a little short of probe's length
        if k < 0 or len(x) < w // 2 or len(y) < len(x):
            continue
        x, y = x - x.mean(), y - y.mean()
        norm = np.linalg.norm(x) * np.linalg.norm(y)
        off, conf = (k - i) / RATE, float(x @ y / norm) if norm else 0.0
        if conf >= th.min_confidence:
            found.append((float(start), off, conf))
            prev = off
    return found


def check(old_path: str | None, new_path: str, th: Thresholds) -> Result:
    if not old_path or not os.path.exists(old_path):
        return Result("no_match", reason="original not in _quarantine")
    d_old, _, _ = probe(old_path)
    d_new, _, _ = probe(new_path)
    if abs(d_new - d_old) > th.max_duration_diff:
        return Result("no_match", reason=f"lengths differ by {abs(d_new - d_old):.2f}s")
    # Every confident slice must agree: a rip that skips (Spotify's stream ran late and the
    # recorder dropped a chunk, 2026-11-26: Snogo, London Rain, Come and Go) moves the audio after
    # the skip, and one offset for the whole song then puts every later cue off. Slices every
    # `step` s, not 5 spread out: the old "2 of 5 agree" let a late skip through.
    found = slices(old_path, new_path, th, d_old, d_new)
    groups = [[f for f in found if abs(f[1] - o) * 1000 <= th.agree_ms] for _, o, _ in found]
    best = max(groups, key=len, default=[])
    if len(best) < min(2, len(found) or 2):
        seen = ", ".join(f"{o * 1000:+.1f}ms@{c:.2f}" for _, o, c in found[:8]) or "none"
        return Result("no_match", reason=f"no confident alignment (confident slices: {seen})")
    # A slice more than FAR s from the agreeing ones matched a repeat of the music elsewhere
    # (a looped intro, 2026-11-27 sweep: -5.5 s); skips are a fraction of a second.
    odd = [f for f in found if f not in best and abs(f[1] - best[0][1]) <= FAR]
    if odd:
        where = ", ".join(f"{s:.0f}s {o * 1000:+.1f}ms" for s, o, _ in odd[:5])
        return Result("no_match", reason=f"slices disagree: {len(best)} at {best[0][1] * 1000:+.1f}ms, "
                                         f"{len(odd)} elsewhere ({where}): audio skips in one of the files")
    best = [(o, c) for _, o, c in best]
    offset = float(np.median([o for o, _ in best]))
    conf = float(np.mean([c for _, c in best]))
    if abs(offset) * 1000 < th.keep_ms:
        return Result("kept", offset, conf)
    return Result("shifted", offset, conf)


class Piecewise:
    """Offsets at each point of the song between a file and another take of it, for an original
    that skips (or a take that does): positions move by the offset where they are, not by one
    offset for the whole song (2026-11-26: Snogo, London Rain, How Many Times by hand)."""

    def __init__(self, old_path: str, new_path: str, th: Thresholds = Thresholds(window=10.0, step=2.0)):
        self.a = decode(old_path, probe(old_path)[0] + 1)
        self.b = decode(new_path, probe(new_path)[0] + 1)
        self.prof = [(s + th.window / 2, o) for s, o, _ in slices(old_path, new_path, th)]
        if len(self.prof) < 2:
            raise ValueError("no confident alignment")

    def _corr(self, ta: float, tb: float, w: float = 1.5) -> float:
        i, j, n = int((ta - w) * RATE), int((tb - w) * RATE), int(2 * w * RATE)
        if i < 0 or j < 0 or i + n > len(self.a) or j + n > len(self.b):
            return -1.0
        x, y = self.a[i:i + n] - self.a[i:i + n].mean(), self.b[j:j + n] - self.b[j:j + n].mean()
        d = np.linalg.norm(x) * np.linalg.norm(y)
        return float(x @ y / d) if d else -1.0

    def offset(self, t: float) -> float:
        """Seconds the new take's audio lags the old file's at old time t."""
        near = {o for c, o in self.prof if abs(c - t) <= 12} or {min(self.prof, key=lambda p: abs(p[0] - t))[1]}
        return max(near, key=lambda o: self._corr(t, t + o))  # where the two jumps meet, the one that fits here

    def misfit(self, t: float) -> float:
        """How far (s) the audio around old time t sits from where offset() puts it; 0 when it lines up."""
        if t < 1.6:
            return 0.0  # too near the start to measure; the start's offset is the first slice's
        o = self.offset(t)
        i, j = int((t - 1.5) * RATE), int((t + o - 1.5) * RATE)
        lag, _ = find_offset(self.a[i:i + 3 * RATE], self.b[max(j, 0):max(j, 0) + 3 * RATE])
        return abs(lag)


def dropouts(path: str, min_ms: float = 1, edge_s: float = 0.1, ctx_ms: float = 20, loud: int = 1000,
             quiet: int = 2, smear: int = 64, smear_ms: float = 15, smeared_loud: int = 8000,
             start_s: float = 2.0, merge_s: float = 0.15, music_holes: int = 3) -> list[float]:
    """Seconds where a capture dropout starts: a run of exact digital zero (both channels,
    >= min_ms, not in the first/last edge_s) with loud audio right before and after. Music
    fades into its breaks; these cut off and resume mid-note. Spytify 2 rips from 2026-11-15
    on had one about every 13 s (Naibu - Achille: 26; its Spytify+ rip: none). Even one is a
    real dropout you can hear (Sir Spyro - Start & Stop: 80 ms). min_ms 1, not 5: reserve -
    One Of You had a 1.4 ms one at 2:15.41; 400 library rips scanned 2026-11-19: 0 of 68
    pre-Spytify 2 rips had a hit even at 1 ms, so it doesn't flag music. "Zero" is |sample| <= quiet:
    MP3 leaves +-1 in a short hole (One Of You's was 50 one-sample runs of exact zero).
    edge_s 0.1, not 2: dropouts cluster in a rip's first second, where Spotify's stream starts
    (118 of 1474 library files, 2026-11-23; every one compared against another take or heard
    was damage). The loud-on-both-sides check keeps song starts and endings out.
    The loud check is measured past the hole's MP3 smear (|sample| <= smear, at most smear_ms a side):
    JOYRYDE - I WARE HOUSE's 43 ms hole at 1:56.45 had a 28.8 ms zero core behind ~11 ms of +-69 smear,
    so 20 ms from the core reached only 557 (2026-12-11).
    Two tiers. A clean hole (loud within ctx_ms of its zero core) counts as before, however many there
    are. A smeared one (loud only past its smear) is less certain: runs within merge_s are one hole, it
    needs smeared_loud on both sides (loud is enough in the first start_s, where stream-start dropouts
    land in quiet intros), and a track with music_holes or more of them is the music's own cuts (Dr. Fresch
    - Stutter: 9) and none count. Tuned 2026-12-11 on 52 smeared-only library hits checked by ear:
    28 of 28 real ones kept, 17 of 24 false ones dropped."""
    rate = 48000
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-ac", "2", "-ar", str(rate), "-f", "s16le", "-"],
                         capture_output=True, check=True).stdout
    a = np.abs(np.frombuffer(raw, np.int16).reshape(-1, 2).astype(np.int32)).max(axis=1)
    zero = (a <= quiet).astype(np.int8)
    edges = np.diff(np.concatenate(([0], zero, [0])))
    ctx, first, last = int(rate * ctx_ms / 1000), edge_s * rate, len(a) - edge_s * rate
    reach = int(rate * smear_ms / 1000)

    def out(s, e):  # the hole's edges past its smear
        before = np.flatnonzero(a[max(s - reach, 0):s] > smear)
        after = np.flatnonzero(a[e:e + reach] > smear)
        return (max(s - reach, 0) + before[-1] + 1 if len(before) else max(s - reach, 0),
                e + after[0] if len(after) else e + reach)

    clean, smeared = [], []  # smeared: [start, last start, quieter side's loudest past the smear]
    for s, e in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        if e - s < rate * min_ms / 1000 or s < first or e > last:
            continue
        if a[max(s - ctx, 0):s].max(initial=0) > loud and a[e:e + ctx].max(initial=0) > loud:
            clean.append(s)
            continue
        s2, e2 = out(s, e)
        pre, post = a[max(s2 - ctx, 0):s2].max(initial=0), a[e2:e2 + ctx].max(initial=0)
        if pre > loud and post > loud:
            if smeared and s - smeared[-1][1] <= merge_s * rate:
                h = smeared[-1]
                h[1], h[2] = s, max(h[2], min(pre, post))
            else:
                smeared.append([s, s, min(pre, post)])
    if len(smeared) >= music_holes:
        smeared = []
    kept = clean + [h[0] for h in smeared if h[2] >= smeared_loud or h[0] < start_s * rate]
    return [round(s / rate, 2) for s in sorted(kept)]
