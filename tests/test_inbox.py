import json
import os
import shutil
import sqlite3
import subprocess
import tempfile
import unittest
from pathlib import Path

from mutagen.id3 import ID3, TXXX

from cratesync_cuecheck import inbox
from mixxx_harness import testing

ID, OTHER = "4uLU6hMCjMI75M1A2tKUQC", "19poZuON2Tkeo6Jp3A6hza"


def mp3(path: Path, tag_value: str | None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=d=1", "-b:a", "64k", str(path)], check=True)
    if tag_value:
        tags = ID3()
        tags.add(TXXX(encoding=3, desc="SPOTIFY_ID", text=[tag_value]))
        tags.save(path)
    return path


def write(inbox_dir: Path, name: str, m) -> Path:
    p = inbox_dir / f"{name}.json"
    p.write_text(json.dumps(m) if not isinstance(m, str) else m)
    return p


def manifest(**kw) -> dict:
    return {"source": "test", "match": {"tag": "SPOTIFY_ID", "value": ID}, **kw}


class Check(unittest.TestCase):
    def test_a_good_manifest_passes(self):
        inbox.check(manifest(dest="dnb/a.mp3", replaces="old/a.mp3", original="/x/a.mp3", new_version=True))

    def test_refusals(self):
        bad = [
            [], {"match": {"tag": "SPOTIFY_ID", "value": ID}},  # no source
            {"source": "t"}, {"source": "t", "match": {"tag": "SPOTIFY_ID"}},
            manifest(dest="/abs/a.mp3"), manifest(dest="../a.mp3"), manifest(file="a/../../b.mp3"),
            manifest(replaces=3), manifest(original="relative.mp3"), manifest(new_version="yes"),
        ]
        for m in bad:
            with self.subTest(m=m), self.assertRaises(inbox.Refused):
                inbox.check(m)


@unittest.skipUnless(shutil.which("ffmpeg"), "needs ffmpeg")
class Plan(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        self.root, self.box = self.tmp / "music", self.tmp / "inbox"
        self.box.mkdir()
        self.old = self.root / "A" / "old.mp3"  # the row's file, moved aside by the source
        self.new = mp3(self.root / "A" / "new.mp3", ID)
        self.quarantined = mp3(self.tmp / "aside" / "old.mp3", ID)
        self.db = self.tmp / "mixxxdb.sqlite"
        testing.make_db(self.db, [(str(self.old), 4)], str(self.root))
        self.con = sqlite3.connect(self.db)
        self.addCleanup(self.con.close)

    def one(self):
        found, refused = inbox.items(self.box, str(self.root))
        self.assertEqual(refused, [])
        self.assertEqual(len(found), 1)
        return found[0]

    def test_items_skips_unfinished_and_refuses_bad_json(self):
        write(self.box, "a.mp3", manifest())
        (self.box / "b.mp3.json.tmp").write_text("{}")
        (self.box / "c.mp3").write_bytes(b"")  # audio with no manifest yet
        bad = write(self.box, "d.mp3", "{not json")
        found, refused = inbox.items(self.box, str(self.root))
        self.assertEqual([i.manifest.name for i in found], ["a.mp3.json"])
        self.assertEqual(found[0].audio, self.box / "a.mp3")
        self.assertEqual([p for p, _ in refused], [bad])

    def test_replace_by_hint_whose_file_is_gone(self):
        write(self.box, "x", manifest(file="A/new.mp3", replaces="A/old.mp3", original=str(self.quarantined)))
        kind, job = inbox.plan(self.con, self.one(), str(self.root))
        self.assertEqual(kind, "replace")
        self.assertEqual((job.old_tid, job.new_path, job.old_path), (1, str(self.new), str(self.quarantined)))
        self.assertEqual(len(job.cue_positions), 4)

    def test_a_hint_naming_another_track_falls_back_to_the_tag(self):
        mp3(self.old, ID)
        wrong = mp3(self.root / "B" / "wrong.mp3", OTHER)
        write(self.box, "x", manifest(file="A/new.mp3", replaces=str(wrong.relative_to(self.root))))
        kind, job = inbox.plan(self.con, self.one(), str(self.root))
        self.assertEqual((kind, job.old_tid), ("replace", 1))

    def test_no_track_with_the_tag_is_new(self):
        write(self.box, "x", manifest(file="A/new.mp3"))  # the old row's file is gone: nothing to match
        self.assertEqual(inbox.plan(self.con, self.one(), str(self.root)), ("new", None))

    def test_waiting_for_the_audio(self):
        write(self.box, "late.mp3", manifest())
        self.assertEqual(inbox.plan(self.con, self.one(), str(self.root)), ("waiting", None))

    def test_the_file_must_carry_the_tag(self):
        mp3(self.box / "y.mp3", OTHER)
        write(self.box, "y.mp3", manifest())
        with self.assertRaisesRegex(inbox.Refused, "SPOTIFY_ID"):
            inbox.plan(self.con, self.one(), str(self.root))


if __name__ == "__main__":
    unittest.main()
