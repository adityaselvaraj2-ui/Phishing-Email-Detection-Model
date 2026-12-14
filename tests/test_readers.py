"""Tests for reading email files."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from phishguard.readers import EmailFileError, parse_email_text, read_email_file

PLAIN = """From: Sam <sam@example.com>
To: me@example.com
Subject: Lunch on Friday
Content-Type: text/plain; charset="utf-8"

Hi, are you free for lunch on Friday at one?

Thanks,
Sam
"""

HTML_ONLY = """From: shop@example.com
Subject: Your receipt
Content-Type: text/html; charset="utf-8"

<html><body><p>Thanks for your order.</p><a href="https://shop.example.com/order/1">View order</a></body></html>
"""

MULTIPART = """From: a@example.com
Subject: Two parts
MIME-Version: 1.0
Content-Type: multipart/alternative; boundary="BOUND"

--BOUND
Content-Type: text/plain; charset="utf-8"

Plain version of the message.

--BOUND
Content-Type: text/html; charset="utf-8"

<html><body><p>HTML version</p></body></html>

--BOUND--
"""


class ParseTest(unittest.TestCase):
    def test_subject_and_body(self):
        email = parse_email_text(PLAIN)
        self.assertEqual(email.subject, "Lunch on Friday")
        self.assertIn("lunch on Friday", email.body)

    def test_html_only_body(self):
        email = parse_email_text(HTML_ONLY)
        self.assertEqual(email.subject, "Your receipt")
        self.assertIn("Thanks for your order", email.body)
        self.assertIn("shop.example.com/order/1", email.body)

    def test_multipart_prefers_plain_text(self):
        email = parse_email_text(MULTIPART)
        self.assertIn("Plain version", email.body)
        self.assertNotIn("HTML version", email.body)

    def test_plain_string_without_headers(self):
        email = parse_email_text("Just a normal sentence about a meeting.")
        self.assertEqual(email.body, "Just a normal sentence about a meeting.")


class ReadFileTest(unittest.TestCase):
    def test_reads_a_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "mail.eml"
            path.write_text(PLAIN, encoding="utf-8")
            email = read_email_file(path)
            self.assertEqual(email.subject, "Lunch on Friday")

    def test_missing_file(self):
        with self.assertRaises(EmailFileError):
            read_email_file(Path(tempfile.gettempdir()) / "no-such-mail-12345.eml")

    def test_empty_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "empty.eml"
            path.write_text("   ", encoding="utf-8")
            with self.assertRaises(EmailFileError):
                read_email_file(path)

    def test_folder_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(EmailFileError):
                read_email_file(Path(folder))


if __name__ == "__main__":
    unittest.main()
