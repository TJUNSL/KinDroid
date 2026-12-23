"""Small, offline tests. Run with python -m unittest discover -s tests."""
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from utils import inputs


class InputTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.output = self.folder / "runs"
        self.parts = [self.folder / name for name in inputs.INDEX["vs"]["new_archives"]]
        self.rows = [
            {"path": f"images/Virusshare/legacy/{s}/family/{s}.png",
             "split": s, "sha256": inputs.digest(s.encode())} for s in ("train", "test")
        ]
        for path, row in zip(self.parts, self.rows):
            self.write_part(path, row)
        # Keep the real manifest check independent from the tiny archive fixtures.
        for p in (patch.object(inputs, "SPLITS", self.folder),
                  patch.object(inputs, "frozen_inputs", return_value=(b"manifest", b"order", self.rows))):
            p.start()
            self.addCleanup(p.stop)
        self.write_checksums()

    def write_part(self, path, row, content=None):
        with zipfile.ZipFile(path, "w") as z:
            z.writestr("data/" + row["path"], row["split"].encode() if content is None else content)

    def write_checksums(self):
        text = "".join(f"{inputs.digest(f.read_bytes())}  {f.name}\n" for f in self.parts)
        (self.folder / "SHA256SUMS.txt").write_text(text, encoding="utf-8")

    def test_directory_and_either_part_verify_without_writes(self):
        for source in [self.folder, *self.parts]:
            with self.subTest(source=source):
                inputs.prepare("vs", source, self.output, verify_only=True)
                self.assertFalse(self.output.exists())

    def test_prepare_reuses_checked_files_and_rejects_changed_cache(self):
        first = inputs.prepare("vs", self.parts[1], self.output)
        second = inputs.prepare("vs", self.folder, self.output)
        self.assertEqual(first, second)
        self.assertEqual(Path(first["class_order_file"]).read_bytes(), b"order")
        cached = Path(first["data_root"]) / self.rows[0]["path"]
        self.assertEqual(cached.read_bytes(), b"train")
        cached.write_bytes(b"conflict")
        with self.assertRaisesRegex(ValueError, "Conflicting cached file"):
            inputs.prepare("vs", self.parts[0], self.output)
        self.assertEqual(cached.read_bytes(), b"conflict")

    def test_missing_part_does_not_mix_with_another_release(self):
        (self.folder / inputs.INDEX["vs"]["archive"]).touch()
        self.parts[0].unlink()
        for source in (self.folder, self.parts[1]):
            with self.assertRaisesRegex(FileNotFoundError, self.parts[0].name):
                inputs.prepare("vs", source, self.output, verify_only=True)

    def test_explicit_file_must_match_dataset(self):
        with self.assertRaisesRegex(ValueError, "--dataset"):
            inputs.prepare("amd", self.parts[1], self.output, verify_only=True)

    def test_archive_hash_and_image_hash_checked_separately(self):
        self.write_part(self.parts[1], self.rows[1], b"changed")
        with self.assertRaisesRegex(ValueError, "Archive SHA-256 mismatch"):
            inputs.prepare("vs", self.parts[0], self.output, verify_only=True)
        self.write_checksums()
        with self.assertRaisesRegex(ValueError, "Wrong PNG content"):
            inputs.prepare("vs", self.parts[1], self.output, verify_only=True)

    def test_corrupt_and_duplicate_members(self):
        self.parts[1].write_bytes(b"truncated")
        with self.assertRaisesRegex(ValueError, "Cannot read"):
            inputs.prepare("vs", self.parts[1], self.output)
        self.write_part(self.parts[1], self.rows[0])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            inputs.prepare("vs", self.parts[0], self.output)

    def test_original_zip_and_extracted_layout(self):
        original = self.folder / inputs.INDEX["vs"]["archive"]
        with zipfile.ZipFile(original, "w") as z:
            for row in self.rows:
                name = row["path"][7:].replace("/legacy/", "/", 1)
                z.writestr(name, row["split"].encode())
                path = self.folder / "data" / row["path"]
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(row["split"].encode())
        inputs.prepare("vs", original, self.output)
        for source in (self.folder, self.folder / "data"):
            view = inputs.prepare("vs", source, self.output)
            self.assertEqual(Path(view["data_root"]), (self.folder / "data").resolve())


class PublishedSplits(unittest.TestCase):
    def test_frozen_settings(self):
        for name, train, test in (("amd", 18067, 3456), ("vs", 44418, 9718),
                                  ("years", 20865, 9770), ("smoke", 24, 12)):
            with self.subTest(name=name):
                _, _, rows = inputs.frozen_inputs(name)
                self.assertEqual(sum(r["split"] == "train" for r in rows), train)
                self.assertEqual(len(rows), train + test)
