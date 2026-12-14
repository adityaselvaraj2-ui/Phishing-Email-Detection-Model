"""Tests for loading and splitting the dataset."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from phishguard.data import DatasetError, Email, describe, label_counts, load_emails, split


def write_csv(path: Path, rows: list[list[str]], header: list[str] | None = None) -> None:
    header = header or ["subject", "body", "label", "source"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def make_rows(count: int, label: int) -> list[list[str]]:
    return [[f"subject {i}", f"this is body number {i} for the test", str(label), "test"] for i in range(count)]


class LoadTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.path = Path(self.folder.name) / "emails.csv"

    def tearDown(self):
        self.folder.cleanup()

    def test_loads_rows(self):
        write_csv(self.path, make_rows(10, 0) + make_rows(10, 1))
        emails = load_emails(self.path)
        self.assertEqual(len(emails), 20)
        self.assertEqual(label_counts(emails), {0: 10, 1: 10})

    def test_missing_file_raises(self):
        with self.assertRaises(DatasetError):
            load_emails(self.path)

    def test_missing_column_raises(self):
        write_csv(self.path, [["hi", "0"]], header=["subject", "label"])
        with self.assertRaises(DatasetError):
            load_emails(self.path)

    def test_bad_label_is_skipped(self):
        rows = make_rows(20, 1) + [["x", "an email body here", "2", "test"]]
        write_csv(self.path, rows)
        self.assertEqual(len(load_emails(self.path)), 20)

    def test_short_body_is_skipped(self):
        rows = make_rows(20, 1) + [["x", "too short", "0", "test"]]
        write_csv(self.path, rows)
        self.assertEqual(len(load_emails(self.path)), 20)

    def test_too_few_rows_raises(self):
        write_csv(self.path, make_rows(5, 0))
        with self.assertRaises(DatasetError):
            load_emails(self.path)


class SplitTest(unittest.TestCase):
    def make_emails(self) -> list[Email]:
        return [Email("s", f"body {i}", label) for i in range(40) for label in (0, 1)]

    def test_sizes_and_balance(self):
        train, test = split(self.make_emails(), test_size=0.2, seed=1)
        self.assertEqual(len(train), 64)
        self.assertEqual(len(test), 16)
        self.assertEqual(label_counts(test), {0: 8, 1: 8})

    def test_no_shared_rows(self):
        emails = self.make_emails()
        train, test = split(emails, test_size=0.25, seed=7)
        self.assertFalse(set(id(item) for item in train) & set(id(item) for item in test))
        self.assertEqual(len(train) + len(test), len(emails))

    def test_bad_test_size(self):
        with self.assertRaises(ValueError):
            split(self.make_emails(), test_size=1.5)

    def test_describe(self):
        info = describe(self.make_emails())
        self.assertEqual(info["total"], 80)
        self.assertEqual(info["phishing"], 40)
        self.assertEqual(info["legitimate"], 40)


if __name__ == "__main__":
    unittest.main()
