"""File handling regressions. No physical drive probing or capacity tests."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import verify_ssd as ssd


class CleanupTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.work = self.root / ssd.FOLDER
        self.chunk = self.work / "chunk_00000.bin"

    def run_small_test(self, read=OSError):
        # Redirect even the drive root and cap the budget to a single 4 MiB block.
        with patch.object(ssd, "Path", return_value=self.root), \
             patch.object(ssd.shutil, "disk_usage", return_value=(0, 0, 5 << 20)), \
             patch.object(ssd, "Live"), patch.object(ssd, "console"), \
             patch.object(ssd, "read_direct", side_effect=read):
            return ssd.run_test(ssd.Device(letter="X"), "quick")

    def test_existing_directory_is_untouched(self):
        self.work.mkdir()
        self.chunk.write_bytes(b"not a test block")
        with self.assertRaises(FileExistsError):
            self.run_small_test()
        self.assertEqual(self.chunk.read_bytes(), b"not a test block")

    def test_normal_cleanup(self):
        result = self.run_small_test()
        self.assertEqual(result.written_bytes, 4 << 20)
        self.assertEqual(result.bad_blocks, [])
        self.assertFalse(self.work.exists())

    def test_cleanup_after_first_write_failure(self):
        with patch.object(os, "fsync", side_effect=OSError("disk full")):
            result = self.run_small_test()
        self.assertIn("disk full", result.aborted_reason)
        self.assertFalse(self.work.exists())

    def test_interrupt_preserves_unrelated_files(self):
        def interrupt(_):
            (self.work / "notes.txt").write_bytes(b"keep")
            raise KeyboardInterrupt

        with patch.object(os, "fsync", side_effect=interrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.run_small_test()
        self.assertEqual((self.work / "notes.txt").read_bytes(), b"keep")
        self.assertFalse(self.chunk.exists())

    def test_cleanup_preserves_replacement_at_same_path(self):
        def replace_chunk(path, _):
            data = path.read_bytes()
            path.rename(self.root / "original.bin")
            path.write_bytes(b"my replacement")
            return data

        self.run_small_test(read=replace_chunk)
        self.assertEqual(self.chunk.read_bytes(), b"my replacement")

    def test_cleanup_preserves_replaced_directory(self):
        def replace_directory(path, _):
            data = path.read_bytes()
            self.work.rename(self.root / "original")
            self.work.mkdir()
            return data

        self.run_small_test(read=replace_directory)
        self.assertTrue(self.work.is_dir())

    def test_manual_cleanup_checks_contents_and_name(self):
        self.work.mkdir()
        self.chunk.write_bytes(ssd.make_chunk(0, ssd.CHUNK_MIN))
        other = self.work / "chunk_00001.bin"
        other.write_bytes(b"private")
        nested = self.work / "other"
        nested.mkdir()
        with self.assertRaises(OSError):
            ssd.clean_test_files(self.work)
        self.assertFalse(self.chunk.exists())
        self.assertEqual(other.read_bytes(), b"private")
        self.assertTrue(nested.is_dir())

    def test_manual_cleanup_is_repeatable(self):
        self.work.mkdir()
        self.chunk.write_bytes(ssd.make_chunk(0, ssd.CHUNK_MIN))
        ssd.clean_test_files(self.work)
        ssd.clean_test_files(self.work)
        self.assertFalse(self.work.exists())

    def test_aborted_write_does_not_pass_at_high_coverage(self):
        result = ssd.Result(mode="full", written_bytes=95, aborted_reason="disk full")
        verdict, _, _ = ssd.build_advice(result, ssd.Device(fs_total=100))
        self.assertEqual(verdict, "WARN")
