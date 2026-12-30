import os
import shutil
import sqlite3
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from cratekeeper import db, testing
from cratekeeper.mods import Owns
from cratesync_cuecheck import cuecheck


class Mod:
    name, version = "cuecheck-test", "0"
    owns = Owns(tracks=True, crates=frozenset({cuecheck.REANALYZE, cuecheck.REDOWNLOADED, cuecheck.NEEDS_MARKING}))


@unittest.skipUnless(shutil.which("ffmpeg"), "needs ffmpeg")
class MonoToStereo(unittest.TestCase):
    def test_the_cues_stay_when_a_mono_file_is_replaced_by_a_stereo_one(self):
        """Mixxx counts 2 samples per frame in both, so nothing is converted."""
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        old, new = tmp / "quarantined.wav", tmp / "new.wav"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "anoisesrc=d=40:c=pink:r=48000:seed=7",
                        "-ac", "1", str(old), "-ac", "2", str(new)], check=True)
        path = tmp / "mixxxdb.sqlite"
        testing.make_db(path, [(str(tmp / "old.wav"), 4)], str(tmp))
        con = sqlite3.connect(path)
        con.execute("UPDATE library SET samplerate = 48000, channels = 1")
        con.commit()
        con.close()
        group = [{"spotify_id": "x", "rel_path": "new.wav",
                  "payload": {"quarantine": old.name, "old_rel_path": "old.wav"}}]
        with mock.patch.dict(os.environ, CRATESYNC_ACTIONS_LOG=str(tmp / "actions.log")), \
                mock.patch.object(db, "mixxx_running", return_value=False), \
                testing.session(path, Mod, actions_log=tmp / "actions.log") as ctx:
            before = db.hot_cues(ctx.con, 1)
            with ctx.write():
                report = cuecheck.handle(ctx, group, str(tmp), cuecheck.Thresholds())
            self.assertEqual(report["result"], "kept")
            self.assertEqual(db.hot_cues(ctx.con, 1), before)
