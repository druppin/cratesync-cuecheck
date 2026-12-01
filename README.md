# cratesync-cuecheck

When a better file arrives for a track you've already prepared in [Mixxx](https://mixxx.org),
this points the track's existing row at the new file and keeps its hot cues, beatgrid, main
cue, loops, intro and outro. It lines the two files' audio up first: same position, kept;
shifted (leading silence, a different encoder), moved by the offset, also across a
sample-rate change; a different edit or a file that doesn't line up, left alone and flagged
for you. All Mixxx access goes through [Cratekeeper](https://github.com/druppin/cratekeeper).

**Status: 0.2.0, a library, not a mod yet.** The cue check from cratesync, and the inbox's
reading side (`inbox.py`). Next: an inbox folder that any source (a downloads folder, Soulseek, your own
scripts) drops files and a small JSON manifest into, and this as a Cratekeeper mod that
processes it. The plan: cratesync's `docs/split.md`.

Needs `ffmpeg` and `ffprobe` on the PATH.

Modules:
- `cratesync_cuecheck.align`: `check(old, new, thresholds)` returns kept, shifted (with the
  offset) or no_match (with the reason); `Piecewise` maps an original that skips; `dropouts`
  finds holes in a file. No Mixxx access.
- `cratesync_cuecheck.inbox`: `items(inbox_dir, music_root)` reads and checks the manifests;
  `plan(con, item, music_root)` finds the track an item replaces (by its tag) and builds the
  cue check's job. Writes and moves nothing yet. The manifest format: cratesync's `docs/split.md`.
- `cratesync_cuecheck.cuecheck`: `prepare`, `analyze` and `apply` (or `handle`, all three) for
  one track, inside a Cratekeeper session that owns `tracks`.

Tests: `uv run python -m unittest discover tests`

License: GPL-2.0-or-later.
