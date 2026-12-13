"""Signed sidecars: one way to seal and verify them, and files saved before still verify."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from epub_tts_narrator.renderer.chapter_records import signed, unsigned, write_signed
from epub_tts_narrator.renderer.common import read_json


def _old_signature(body):
    # How every sidecar was signed before: sha256 of the sorted compact JSON of the other fields.
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


class SignedRecordTests(unittest.TestCase):
    def test_a_record_saved_by_an_earlier_version_verifies_and_reseals_byte_for_byte(self):
        body = {"format": "audiobook-chapter-checkpoint", "version": 1, "title": "Café — Ünïcode",
                "cache_key": "a" * 64, "context": {"nested": [1, 2.5, None]}}
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "checkpoint.json"
            path.write_text(json.dumps({**body, "record_sha256": _old_signature(body)}, indent=2), encoding="utf-8")
            self.assertEqual(unsigned(read_json(path)), body)
            saved = write_signed(Path(root) / "again.json", body)
            self.assertEqual(saved["record_sha256"], _old_signature(body))

    def test_a_changed_unsigned_or_non_object_record_does_not_verify(self):
        record = signed({"phase": "pending", "parts": []})
        self.assertEqual(unsigned(record), {"phase": "pending", "parts": []})
        self.assertIsNone(unsigned({**record, "phase": "approved"}))
        self.assertIsNone(unsigned({"phase": "pending", "parts": []}))
        self.assertIsNone(unsigned(["not", "an", "object"]))
        self.assertIsNone(unsigned(None))

    def test_resealing_replaces_an_old_signature_instead_of_signing_it(self):
        first = signed({"value": 1})
        changed = signed({**first, "value": 2})
        self.assertEqual(unsigned(changed), {"value": 2})


if __name__ == "__main__":
    unittest.main()
