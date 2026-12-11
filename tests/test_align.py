import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from cratesync_cuecheck import align

TH = align.Thresholds()


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args], check=True)


@unittest.skipUnless(shutil.which("ffmpeg"), "needs ffmpeg")
class Check(unittest.TestCase):
    """Made from one source: seeded noise aligns unambiguously."""

    @classmethod
    def setUpClass(cls):
        cls.dir = Path(tempfile.mkdtemp())
        src = cls.dir / "src.wav"
        ffmpeg("-f", "lavfi", "-i", "anoisesrc=d=40:c=pink:r=48000:seed=7", "-ac", "2", str(src))
        cls.old = cls.dir / "old.mp3"
        ffmpeg("-i", str(src), "-b:a", "320k", str(cls.old))
        cls.reencode = cls.dir / "reencode.mp3"
        ffmpeg("-i", str(cls.old), "-b:a", "192k", str(cls.reencode))
        cls.silence = cls.dir / "silence.mp3"
        ffmpeg("-i", str(src), "-af", "adelay=500|500", "-b:a", "320k", str(cls.silence))
        cls.edit = cls.dir / "edit.mp3"  # 5 s cut from the middle: a different edit
        ffmpeg("-i", str(src), "-af", "aselect='not(between(t,15,20))',asetpts=N/SR/TB", "-b:a", "320k", str(cls.edit))
        cls.skip = cls.dir / "skip.mp3"  # 50 ms dropped at 31 s
        ffmpeg("-i", str(src), "-filter_complex", "[0]atrim=0:31[a];[0]atrim=31.05,asetpts=PTS-STARTPTS[b];"
               "[a][b]concat=n=2:v=0:a=1", "-b:a", "320k", str(cls.skip))
        cls.other = cls.dir / "other.mp3"  # same length, different audio
        ffmpeg("-f", "lavfi", "-i", "anoisesrc=d=40:c=pink:r=48000:seed=8", "-ac", "2", "-b:a", "320k", str(cls.other))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir)

    def test_check(self):
        kept = align.check(str(self.old), str(self.reencode), TH)
        self.assertEqual(kept.kind, "kept", kept)
        shifted = align.check(str(self.old), str(self.silence), TH)
        self.assertEqual(shifted.kind, "shifted", shifted)
        self.assertAlmostEqual(shifted.offset, 0.5, delta=0.002)
        self.assertEqual(align.check(str(self.old), str(self.edit), TH).kind, "no_match")
        other = align.check(str(self.old), str(self.other), TH)
        self.assertEqual(other.kind, "no_match", other)
        self.assertIn("confident", other.reason)
        self.assertEqual(align.check(str(self.dir / "gone.mp3"), str(self.old), TH).kind, "no_match")

    def test_a_short_decode_at_the_end_is_fine(self):
        """A decode that ends before probe's length shortens the last slice."""
        real = align.decode
        short = lambda p, s, start=0.0: real(p, s, start)[:-5000] if p == str(self.old) else real(p, s, start)
        with mock.patch.object(align, "decode", short):
            r = align.check(str(self.old), str(self.reencode), TH)
        self.assertEqual(r.kind, "kept", r)

    def test_a_late_skip_is_no_match(self):
        r = align.check(str(self.old), str(self.skip), TH)
        self.assertEqual(r.kind, "no_match", r)
        self.assertIn("skips", r.reason)


if __name__ == "__main__":
    unittest.main()


class Dropouts(unittest.TestCase):
    def write(self, a):
        import wave
        import numpy as np
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d)
        p = d / "x.wav"
        with wave.open(str(p), "wb") as w:
            w.setnchannels(2), w.setsampwidth(2), w.setframerate(48000)
            w.writeframes(np.repeat(a.astype(np.int16)[:, None], 2, axis=1).tobytes())
        return str(p)

    def test_a_hole_behind_mp3_smear_is_found_and_a_fade_is_not(self):
        import numpy as np
        r = 48000
        t = np.arange(4 * r)
        loud = (20000 * np.sin(2 * np.pi * 220 * t / r))
        hole = loud.copy()
        s = 2 * r
        hole[s:s + 1008] = 60 * np.sin(np.arange(1008))  # 21 ms smear (past ctx_ms), 29 ms of zero, 3 ms smear
        hole[s + 1008:s + 2400] = 0
        hole[s + 2400:s + 2544] = 60 * np.sin(np.arange(144))
        self.assertEqual(align.dropouts(self.write(hole)), [2.02])
        self.assertEqual(align.dropouts(self.write(hole), smear=0), [])  # the old check missed it
        fade = loud * np.clip((3 * r - t) / r, 0, 1)  # fades out over a second into silence
        fade[int(3.1 * r):] = loud[int(3.1 * r):]
        self.assertEqual(align.dropouts(self.write(fade)), [])

    def song(self, secs=12, level=20000):
        import numpy as np
        t = np.arange(secs * 48000)
        return level * np.sin(2 * np.pi * 220 * t / 48000)

    @staticmethod
    def smeared_hole(a, at, split=False):
        import numpy as np
        s = int(at * 48000)
        a[s:s + 1008] = 60 * np.sin(np.arange(1008))  # 21 ms smear, then 29 ms of zero, 3 ms smear
        a[s + 1008:s + 2400] = 0
        if split:  # MP3 noise splits the zero core into pieces: still one hole
            a[s + 1500:s + 1504] = 40
        a[s + 2400:s + 2544] = 60 * np.sin(np.arange(144))

    def test_many_clean_holes_all_count(self):  # Naibu - Achille: one every 13 s; no cap on clean ones
        a = self.song()
        for at in (1, 3, 5, 7, 9, 11):
            a[at * 48000:at * 48000 + 960] = 0
        self.assertEqual(align.dropouts(self.write(a)), [1.0, 3.0, 5.0, 7.0, 9.0, 11.0])

    def test_a_split_smeared_hole_is_one(self):
        a = self.song()
        self.smeared_hole(a, 6, split=True)
        self.assertEqual(align.dropouts(self.write(a)), [6.02])

    def test_a_smeared_hole_by_quiet_music_needs_the_song_start(self):
        a = self.song(level=3000)  # below smeared_loud: a quiet passage, not a cut
        self.smeared_hole(a, 6)
        self.assertEqual(align.dropouts(self.write(a)), [])
        b = self.song(level=3000)
        self.smeared_hole(b, 1)  # where the stream starts, quiet intros too
        self.assertEqual(align.dropouts(self.write(b)), [1.02])

    def test_three_smeared_holes_are_the_music_but_clean_ones_still_count(self):
        a = self.song()
        for at in (3, 6, 9):
            self.smeared_hole(a, at)
        a[11 * 48000:11 * 48000 + 960] = 0  # one clean hole too
        self.assertEqual(align.dropouts(self.write(a)), [11.0])
