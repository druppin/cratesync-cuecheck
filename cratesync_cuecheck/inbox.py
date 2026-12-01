"""The inbox (cratesync docs/split.md): a source drops an audio file and a JSON manifest that
says which track it is. This reads and checks the manifests and finds the track each one
replaces, then builds the cue check's Job for it. It writes nothing to Mixxx and moves no
files: moving files in and applying come with the mod (split step 3).

A manifest `<name>.json` is complete once it exists (sources write `*.json.tmp` and rename).
Its audio is `<name>` beside it, or `file` (relative) when it's already in the music folder.
"""
import json
import os
from dataclasses import dataclass
from pathlib import Path

import mutagen
from mutagen.id3 import ID3
from mutagen.mp4 import MP4Tags

from cratesync_cuecheck import cuecheck


class Refused(ValueError):
    """A manifest or file that can't be used as it is; left in the inbox for the source to fix."""


@dataclass
class Item:
    manifest: Path
    audio: Path
    m: dict


def read_tag(path, tag: str) -> str | None:
    """A free-form text tag: ID3 TXXX, MP4 freeform (iTunes), or a Vorbis comment (FLAC, Ogg)."""
    audio = mutagen.File(path)
    tags = audio.tags if audio is not None else None
    if tags is None:
        return None
    if isinstance(tags, ID3):
        frame = tags.get(f"TXXX:{tag}")
        return str(frame.text[0]) if frame else None
    if isinstance(tags, MP4Tags):
        values = tags.get(f"----:com.apple.iTunes:{tag}")
        return bytes(values[0]).decode() if values else None
    values = tags.get(tag) or tags.get(tag.lower())
    return str(values[0]) if values else None


def _rel(m: dict, field: str) -> str | None:
    value = m.get(field)
    if value is None:
        return None
    if not isinstance(value, str) or not value or os.path.isabs(value):
        raise Refused(f"{field}: a path relative to the music folder, got {value!r}")
    norm = os.path.normpath(value)
    if norm == ".." or norm.startswith(".." + os.sep):
        raise Refused(f"{field}: leaves the music folder: {value!r}")
    return norm


def check(m) -> dict:
    """The manifest's fields (docs/split.md, "Manifest"), checked; it comes from any source."""
    if not isinstance(m, dict):
        raise Refused("not a JSON object")
    if not isinstance(m.get("source"), str) or not m["source"]:
        raise Refused("source: missing")
    match = m.get("match")
    if not (isinstance(match, dict) and isinstance(match.get("tag"), str) and match["tag"]
            and isinstance(match.get("value"), str) and match["value"]):
        raise Refused('match: needs {"tag": ..., "value": ...}')
    for field in ("dest", "replaces", "file"):
        _rel(m, field)
    if "original" in m and not (isinstance(m["original"], str) and os.path.isabs(m["original"])):
        raise Refused(f"original: an absolute path, got {m['original']!r}")
    if not isinstance(m.get("new_version", False), bool):
        raise Refused("new_version: true or false")
    return m


def items(inbox_dir, music_root: str) -> tuple[list[Item], list[tuple[Path, str]]]:
    """The complete items in the inbox, oldest first, and the refused manifests with why."""
    found, refused = [], []
    paths = sorted(Path(inbox_dir).glob("*.json"), key=lambda p: (p.stat().st_mtime, p.name))
    for p in paths:
        try:
            m = check(json.loads(p.read_text(encoding="utf-8")))
        except (Refused, ValueError, OSError) as e:  # bad JSON is a ValueError
            refused.append((p, str(e)))
            continue
        audio = Path(music_root, _rel(m, "file")) if "file" in m else p.with_suffix("")
        found.append(Item(p, audio, m))
    return found, refused


def library_index(con, tag: str, music_root: str) -> dict[str, str]:
    """{tag value: path} over the library's visible rows whose files are there; one read of
    every file, so build it once per run and only when a manifest has no usable `replaces`."""
    out = {}
    for (path,) in con.execute("SELECT t.location FROM library l JOIN track_locations t ON t.id = l.location "
                               "WHERE l.mixxx_deleted = 0"):
        if not path.startswith(os.path.join(music_root, "")) or not os.path.isfile(path):
            continue
        try:
            value = read_tag(path, tag)
        except Exception:  # an unreadable file can't be the match
            continue
        if value:
            out.setdefault(value, path)
    return out


def plan(con, item: Item, music_root: str, index=None) -> tuple[str, cuecheck.Job | None]:
    """("waiting", None): the audio isn't there yet. ("new", None): no track has the tag.
    ("replace", Job), or ("replace", None) when the cue check has nothing to do yet (no Mixxx
    row). `index`: a dict shared across one run's items, filled by library_index when needed.
    Raises Refused when the audio's tag isn't the manifest's."""
    tag, value = item.m["match"]["tag"], item.m["match"]["value"]
    if not item.audio.is_file():
        return "waiting", None
    try:
        have = read_tag(item.audio, tag)
    except Exception as e:
        raise Refused(f"can't read {tag} from {item.audio.name}: {e}") from e
    if have != value:
        raise Refused(f"{item.audio.name}: {tag} is {have!r}, the manifest says {value!r}")
    new = str(item.audio)
    old = None
    hint = _rel(item.m, "replaces")
    if hint:
        p = os.path.join(music_root, hint)
        # A hint whose file is gone still names the row (a source that moved the original aside);
        # one whose file says another track is wrong, so look it up instead.
        if not os.path.isfile(p) or read_tag(p, tag) == value:
            old = p
    if old is None:
        if index is None:
            index = {}
        if tag not in index:
            index[tag] = library_index(con, tag, music_root)
        found = index[tag].get(value)
        old = found if found != new else None
    if old is None:
        return "new", None
    if not new.startswith(os.path.join(music_root, "")):
        return "replace", None  # moving it in comes with step 3
    payload = {"old_rel_path": os.path.relpath(old, music_root) if old else None,
               "quarantine": item.m.get("original"), "new_version": item.m.get("new_version", False)}
    group = [{"spotify_id": value, "rel_path": os.path.relpath(new, music_root), "payload": payload}]
    return "replace", cuecheck.prepare(con, group, music_root)
