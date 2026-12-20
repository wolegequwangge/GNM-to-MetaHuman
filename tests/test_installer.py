"""Offline tests. None of these tests require Blender, CUDA, or network access."""

import hashlib
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
import weights


class Downloads(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.key = "test/model.tflite"
        self.dest = self.root / self.key
        self.dest.parent.mkdir()
        self.part = self.dest.with_name("model.tflite.part")
        self.data = b"verified"
        record = ("test/", len(self.data), hashlib.sha256(self.data).hexdigest())
        patcher = patch.dict(weights.FILES, {self.key: record})
        patcher.start()
        self.addCleanup(patcher.stop)

    @patch("weights.subprocess.run")
    def test_cache_and_offline(self, run):
        with self.assertRaises(RuntimeError):
            weights.fetch(self.root, self.key, offline=True)
        self.dest.write_bytes(self.data)
        weights.fetch(self.root, self.key)
        weights.fetch(self.root, self.key, offline=True)
        run.assert_not_called()

    @patch("weights.subprocess.run")
    def test_resume(self, run):
        self.part.write_bytes(self.data[:3])

        def append(cmd, check):
            self.assertIn("-C", cmd)
            self.assertTrue(cmd[-1].startswith("https://huggingface.co/google/"))
            self.assertEqual(cmd[cmd.index("-o") + 1], str(self.part))
            with self.part.open("ab") as f:
                f.write(self.data[3:])

        run.side_effect = append
        weights.fetch(self.root, self.key)
        run.assert_called_once()
        self.assertFalse(self.part.exists())
        self.assertEqual(self.data, self.dest.read_bytes())

    @patch("weights.subprocess.run")
    def test_bad_checksum_preserves_previous_file(self, run):
        self.dest.write_bytes(b"old copy")
        run.side_effect = lambda *a, **kw: self.part.write_bytes(b"corrupt!")
        with self.assertRaisesRegex(RuntimeError, "SHA-256"):
            weights.fetch(self.root, self.key)
        self.assertEqual(self.dest.read_bytes(), b"old copy")

    @patch("weights.subprocess.run")
    def test_fallback_to_full_download(self, run):
        self.part.write_bytes(b"trunc")

        def download(cmd, check):
            if "-C" not in cmd:
                self.part.write_bytes(self.data)

        run.side_effect = download
        weights.fetch(self.root, self.key)
        self.assertEqual(run.call_count, 2)
        self.assertEqual(self.data, self.dest.read_bytes())


class Package(unittest.TestCase):
    def test_archive(self):
        digest, name = (ROOT / "dist/SHA256SUMS").read_text().split()
        path = ROOT / "dist" / name
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest)
        with zipfile.ZipFile(path) as z:
            self.assertIsNone(z.testzip())
            self.assertIn("backend/install.py", z.namelist())
            for file in z.namelist():
                self.assertNotIn("..", Path(file).parts)
                self.assertFalse(Path(file).is_absolute())
                self.assertTrue(
                    file in ["LICENSE", "blender_manifest.toml"] or file.endswith((".py", ".txt"))
                )
                base = (
                    ROOT if file == "LICENSE" or file.startswith("backend/") else ROOT / "face_motion"
                )
                self.assertEqual((base / file).read_bytes(), z.read(file))
