"""Phase 6: when a redownload arrives (a `check_cues` change), keep, shift or flag the
hot cues on the track's old Mixxx row.

1. Find the old row. A redownload usually lands at a new path (the ripper's naming), so
   point the old row at the new file, as Phase 3's relocation did: the row, its cues,
   crates, rating, comment, grid and history stay. If another row already holds the new
   path (a rescan's fresh row, or a hidden one), swap the two rows' files and hide that row.
   Copying cues onto the fresh row lost everything else (2026-11-14).
2. Lengths more than `max_duration_diff` apart: a different edit, no match.
3. Cross-correlate `window`-second slices every `step` s through the song (mono, 11 kHz).
   Every confident slice must agree (a disagreeing one means audio skips in a file); slices below
   `min_confidence` don't count: polyriddim's quiet intro aligned 104 ms off at 0.65 (2026-11-14).
4. Offset under `keep_ms`: keep the cues. Confident: shift every hot cue by the offset in
   samples across channels (findings, spike 1) and add the track to Needs Marking.
5. No match, original missing, or a different sample rate: leave the cues, Needs Marking.
Every cue change goes to actions.log with old and new positions. Beatgrids aren't touched;
the row's BPM is locked and it goes to _reanalyze, for a re-analysis that redraws the
stale waveform and ReplayGain but keeps the grid.
"""
import dataclasses
import datetime
import math
import os
import subprocess

from cratekeeper_replace import align
from cratekeeper_replace.align import Result, Thresholds, check, probe  # noqa: F401 (callers use cuecheck.X)
from mixxx_harness import db
from mixxx_harness.mods import log_action

NEEDS_MARKING = "_needs marked"  # your crate for new downloads (chosen 2026-11-10)
REANALYZE = "_reanalyze"  # analyse these in Mixxx: waveform and ReplayGain are stale (2026-11-14)
REDOWNLOADED = "_redownloaded"  # every checked redownload, for you to double-check; you empty it (2026-11-29)


def utc_now() -> str:
    """SQLite's CURRENT_TIMESTAMP format, so datetime() compares it with track_analysis.created."""
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def _log(ctx, message: str) -> None:
    # shortcut: cratesync's env var, so moving the code changes no log line; step 2's config replaces it
    if not ctx.dry_run:
        log_action(os.environ.get("CRATESYNC_ACTIONS_LOG", "actions.log"), "cuecheck", message)


def _grid_snap(con, tid, rate, new_rate, off_at):
    """For a constant grid made on a file that skips: the grid sat on the music only before the
    first skip, so a hot cue that sat on it (quantized) goes onto the new grid's nearest beat,
    not onto the same audio (How Many Times, 2026-11-26: 80 ms off the beat otherwise).
    Returns snap(old_t, new_t) -> new_t, or None for a beatmap or no grid."""
    version, beats, bpm = con.execute("SELECT beats_version, beats, bpm FROM library WHERE id = ?", (tid,)).fetchone()
    frames = db.beat_frames(beats, version)
    if not frames or not bpm or version != "BeatGrid-2.0":
        return None
    T, t0 = 60 / bpm, frames[0] / rate
    n0 = t0 + off_at(max(t0, 2.0))

    def snap(old_t, new_t):
        if abs(old_t - (t0 + round((old_t - t0) / T) * T)) > 0.015:
            return new_t  # not on the old grid: it marks the audio, so it follows the audio
        return n0 + round((new_t - n0) / T) * T
    return snap


def _move_the_rest(ctx, tid, sid, why, moved, off_at, rate, new_rate, channels, new_channels) -> None:
    """The grid and the main cue, loops, intro and outro go with the hot cues (findings,
    2026-11-19: frame and sample counts, slid on a rate change; never moved by the offset before).
    Type 8 is left: Mixxx's analysis recalculates it."""
    con = ctx.con
    version, beats, bpm = con.execute("SELECT beats_version, beats, bpm FROM library WHERE id = ?", (tid,)).fetchone()
    if db.beat_frames(beats, version):
        step = 60 / bpm * new_rate if bpm else 0

        def frame(f):  # a BeatGrid has one beat, its first: the start's offset; a BeatMap moves beat by beat
            t = f / rate
            g = (t + off_at(max(t, 2.0) if version == "BeatGrid-2.0" else t)) * new_rate
            if g < 0 and step and version == "BeatGrid-2.0":  # same grid, anchored on a beat after the start
                g += math.ceil(-g / step) * step
            return g
        ctx.set_beats(tid, db.map_beat_frames(beats, version, frame))
        _log(ctx, f"{sid}: grid first beat {db.beat_frames(beats, version)[0]} -> "
                  f"{db.beat_frames(db.map_beat_frames(beats, version, frame), version)[0]} frames ({why})")
    scale = (new_rate * new_channels) / (rate * channels)
    for cid, typ, pos, length in con.execute(
            "SELECT id, type, position, length FROM cues WHERE track_id = ? AND type IN (2, 4, 6, 7)", (tid,)).fetchall():
        if typ == 7 and pos == -1:  # an outro with no start keeps its end in `length`
            if length > 0:
                ctx.set_cue_length(cid, moved(length))
            continue
        if pos > 0:
            ctx.set_cue_position(cid, max(0.0, moved(pos)))
        if length > 0:  # the end moves by the offset where it is (the same as scaling, without a skip in between)
            ctx.set_cue_length(cid, moved(pos + length) - moved(pos) if pos > 0 else length * scale)


@dataclasses.dataclass
class Job:
    """What analyze() needs, read from the database by prepare() (the connection stays in
    the main thread; analyze() runs in a worker)."""
    sid: str
    new_path: str
    old_path: str | None  # the quarantined original
    quarantine: str | None
    new_version: bool
    old_tid: int | None
    at_new: int | None
    new_tid: int | None
    source: int
    stored_format: tuple  # Mixxx's (rate, channels) for the row, if the original can't say
    cue_positions: list[float]  # hot cues, then main cue, loops, intro and outro


@dataclasses.dataclass
class Analysis:
    result: Result
    piecewise: object | None
    rate: int
    channels: int
    new_rate: int
    new_channels: int


def handle(ctx, group: list[dict], music_root: str, th: Thresholds, locks: dict | None = None) -> dict | None:
    """Apply one track's check_cues changes (all of them: a redownload retried several
    times queues several). Call inside `with ctx.write():` (a mixxx-harness session).
    A BPM it locks goes into `locks` ({str(row id): UTC lock time}, state.json "bpm_locks"),
    so run.unlock_reanalysed can unlock it once Mixxx has re-analysed the track.
    Returns the report for pe1950, or None (the change stays pending) when Mixxx has no row
    for the track yet, or the new file is missing or unreadable.
    The same as prepare(), analyze() and apply(); run.apply_changes runs analyze() in parallel."""
    job = prepare(ctx.con, group, music_root)
    a = analyze(job, th) if job else None
    return apply(ctx, group, music_root, a, locks) if a else None


def prepare(con, group: list[dict], music_root: str) -> Job | None:
    """The database side of a check, before the audio work. None: nothing to check yet
    (no Mixxx row, or the new file isn't there)."""
    last = group[-1]
    sid, new_path = last["spotify_id"], os.path.join(music_root, last["rel_path"])
    payloads = [c.get("payload") or {} for c in group]
    # The first original is the file the row's cues were made for: with two redownloads before one
    # check, the second quarantines the first's take, and comparing against that skipped the
    # 48 -> 44.1 kHz conversion (Melinki - Here Comes, jobs 1991 and 2339, 2026-11-22).
    quarantines = [p["quarantine"] for p in payloads if p.get("quarantine")]
    quarantine = next((q for q in quarantines if os.path.isfile(os.path.join(music_root, q))),
                      quarantines[-1] if quarantines else None)
    olds = [os.path.join(music_root, p["old_rel_path"]) for p in payloads if p.get("old_rel_path")]
    old_tid = next((t for t in (db.track_id(con, o) for o in olds if o != new_path) if t), None)
    at_new = db.track_id(con, new_path, hidden=True)  # a hidden row still holds the path
    new_tid = db.track_id(con, new_path)
    if old_tid is None and new_tid is None:
        return None
    # Not synced yet, or gone: wait. An exception here would roll back every other change.
    if not os.path.isfile(new_path):
        return None
    source = old_tid or new_tid
    return Job(sid, new_path, os.path.join(music_root, quarantine) if quarantine else None, quarantine,
               any(p.get("new_version") for p in payloads), old_tid, at_new, new_tid, source,
               db.audio_format(con, source),
               [pos for _, pos in db.hot_cues(con, source)] +
               [pos for (pos,) in con.execute("SELECT position FROM cues WHERE track_id = ? AND type IN (2, 4, 6, 7) "
                                              "AND position > 0", (source,))])


def analyze(job: Job, th: Thresholds) -> Analysis | None:
    """The audio side of a check: no database, so it can run in a worker thread.
    None: a file can't be read (still arriving, or corrupt)."""
    new_path, old_path = job.new_path, job.old_path
    try:
        if job.new_version:  # another mix: nothing to line up, you set its cues
            probe(new_path)  # still readable, as check() would make sure
            result = Result("no_match", reason="new version asked for: cues left for you to set")
        else:
            result = check(old_path, new_path, th)
    except subprocess.CalledProcessError:  # ffprobe/ffmpeg can't read it (still arriving, or corrupt)
        return None
    # Cue positions count samples across channels, and Mixxx keeps the count when the file's
    # rate changes (findings, 2026-11-19: 48 kHz PC rips -> 44.1 kHz homeserver rips moved 303
    # tracks' cues to 1.088x their time). So convert them to the new file's format. The old
    # format comes from the original itself: Mixxx's stored one may already be the new file's.
    _, new_rate, new_channels = probe(new_path)
    try:
        _, rate, channels = probe(old_path) if old_path and os.path.isfile(old_path) else (None, None, None)
    except subprocess.CalledProcessError:
        rate = channels = None
    if not rate:
        rate, channels = job.stored_format
    if not rate or not channels:  # nothing known: leave the positions as they are
        rate, channels = new_rate, new_channels
    # The original skips (or the take does, though the worker only keeps a take that lines up with
    # another take everywhere): move each position by the offset where it is (2026-11-27).
    piecewise = None
    if result.kind == "no_match" and "slices disagree" in (result.reason or "") and old_path and os.path.isfile(old_path):
        try:
            pw = align.Piecewise(old_path, new_path)
            times = [p / (rate * channels) for p in job.cue_positions]
            off = [t for t in times if pw.misfit(t) > 0.002]
            if off:
                result = dataclasses.replace(result, reason=f"{result.reason}; mapping each cue didn't line up at "
                                                            f"{', '.join(f'{t:.1f}s' for t in off[:5])}")
            else:
                piecewise = pw
                levels = sorted({round(o * 1000, 1) for _, o in pw.prof})
                result = dataclasses.replace(result, kind="shifted", offset=pw.offset(2.0),
                                             reason=f"original skips: cues moved by the offset where each is "
                                                    f"({', '.join(f'{x:+.1f}' for x in levels[:8])} ms)")
        except (ValueError, subprocess.CalledProcessError) as e:
            result = dataclasses.replace(result, reason=f"{result.reason}; no piecewise map ({e})")
    return Analysis(result, piecewise, rate, channels, new_rate, new_channels)


def apply(ctx, group: list[dict], music_root: str, a: Analysis, locks: dict | None = None) -> dict | None:
    """The write side of a check, inside `with ctx.write():`. Reads the rows again, so other
    tracks' writes since prepare() count. None: the row or the new file is gone since."""
    con = ctx.con  # reads see this transaction's writes
    job = prepare(con, group, music_root)
    if job is None:
        return None
    sid, new_path, quarantine = job.sid, job.new_path, job.quarantine
    old_tid, at_new, new_tid, source = job.old_tid, job.at_new, job.new_tid, job.source
    result, piecewise = a.result, a.piecewise
    rate, channels, new_rate, new_channels = a.rate, a.channels, a.new_rate, a.new_channels
    offset = result.offset if result.kind == "shifted" and not piecewise else 0.0

    def off_at(t):
        return piecewise.offset(t) if piecewise else offset

    def moved(pos, off=None):
        t = pos / (rate * channels)
        return (t + (off_at(t) if piecewise or off is None else off)) * new_rate * new_channels
    if offset and any(moved(pos, offset) < 0 for _, pos in db.hot_cues(con, source)):
        result = dataclasses.replace(result, kind="no_match", reason=f"a cue would move before the start "
                                                                     f"({result.offset * 1000:+.1f} ms)")
        offset = 0.0
    converts = (rate, channels) != (new_rate, new_channels)
    shift = bool(offset) or converts or piecewise is not None

    target = source
    if old_tid and at_new and at_new != old_tid:
        ctx.swap_locations(old_tid, at_new)
        _log(ctx, f"{sid}: row {old_tid} now points at {new_path}; row {at_new} gets the old path")
        if new_tid:  # Mixxx already scanned the new file
            ctx.remove_track(new_tid, why=f"{sid}: a rescan's fresh row, merged back into row {old_tid}")
    elif old_tid and not at_new:
        ctx.move_track(old_tid, new_path)
        _log(ctx, f"{sid}: row {old_tid} now points at {new_path}")
    if shift:
        why = ("offset where each is" if piecewise else f"{offset * 1000:+.1f} ms") + (f", {rate}Hz/{channels}ch -> {new_rate}Hz/{new_channels}ch" if converts else "")
        snap = _grid_snap(con, target, rate, new_rate, off_at) if piecewise else None
        for cue_id, pos in db.hot_cues(con, target):
            want = moved(pos, offset)
            if snap:
                want = snap(pos / (rate * channels), want / (new_rate * new_channels)) * new_rate * new_channels
            ctx.set_cue_position(cue_id, max(0.0, want))
            _log(ctx, f"{sid}: cue {cue_id} {pos} -> {want} ({why})")
        _move_the_rest(ctx, target, sid, why, moved, off_at, rate, new_rate, channels, new_channels)
    # Mixxx keeps the old file's waveform and ReplayGain. Locked, a re-analysis redraws
    # those and leaves the grid alone (findings, 2026-11-14). A row with no BPM (a rescan's
    # fresh row, or never analysed) stays unlocked, or the analysis would leave it without one.
    has_bpm = (con.execute("SELECT bpm FROM library WHERE id = ?", (target,)).fetchone()[0] or 0) > 0
    if has_bpm:
        ctx.set_bpm_lock(target)
        if locks is not None:
            locks[str(target)] = utc_now()
    ctx.add_to_crate(REANALYZE, target)
    ctx.add_to_crate(REDOWNLOADED, target)
    _log(ctx, f"{sid}: row {target} {'BPM locked, ' if has_bpm else 'no BPM, left unlocked, '}added to {REANALYZE}")
    if result.kind != "kept":
        ctx.add_to_crate(NEEDS_MARKING, target)
    return {"result": result.kind, "offset_ms": round(result.offset * 1000, 1),
            "confidence": round(result.confidence, 3), "reason": result.reason or None,
            "hot_cue_count": len(db.hot_cues(con, target)), "quarantine": quarantine}
