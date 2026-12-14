"""Tests for the feature and signal code."""

from __future__ import annotations

import unittest

from phishguard.features import (
    SIGNAL_NAMES,
    email_text,
    explain,
    find_urls,
    html_to_text,
    signal_vector,
    signals,
)


class FindUrlsTest(unittest.TestCase):
    def test_finds_http_and_www_links(self):
        text = "See https://example.com/a and www.example.org now"
        urls = find_urls(text)
        self.assertEqual(len(urls), 2)

    def test_no_links(self):
        self.assertEqual(find_urls("plain words only"), [])


class SignalTest(unittest.TestCase):
    def test_vector_length_matches_names(self):
        self.assertEqual(len(signal_vector("hi", "body")), len(SIGNAL_NAMES))

    def test_ip_link_is_detected(self):
        values = signals("Login", "Go to http://192.168.0.9/login")
        self.assertEqual(values["url_from_ip"], 1)
        self.assertEqual(values["url_no_https"], 1)

    def test_shortener_and_bad_tld(self):
        values = signals("Prize", "Open http://bit.ly/abc then http://site.tk/x")
        self.assertEqual(values["url_shortener"], 1)
        self.assertEqual(values["url_bad_tld"], 1)

    def test_credential_and_money_words(self):
        body = "Verify your account and confirm your details to claim your prize"
        values = signals("Important", body)
        self.assertGreaterEqual(values["credential_hits"], 2)
        self.assertGreaterEqual(values["money_hits"], 2)

    def test_generic_greeting_and_caps(self):
        values = signals("WINNER", "DEAR CUSTOMER, YOU HAVE WON THE LOTTERY!!!")
        self.assertEqual(values["generic_greeting"], 1)
        self.assertGreater(values["uppercase_ratio"], 0.4)
        self.assertEqual(values["exclamation_marks"], 3)

    def test_at_sign_and_long_url(self):
        long_url = "http://user@evil.example.com/" + "a" * 80
        values = signals("x", long_url)
        self.assertEqual(values["url_at_sign"], 1)
        self.assertEqual(values["url_very_long"], 1)

    def test_hidden_link_target(self):
        body = '<a href="http://1.2.3.4/login">https://bank.example.com</a>'
        values = signals("x", body)
        self.assertEqual(values["url_hidden_target"], 1)


class ExplainTest(unittest.TestCase):
    def test_reasons_are_readable(self):
        reasons = explain(signals("Urgent", "Verify your account now http://1.2.3.4/x"))
        self.assertTrue(any("IP address" in reason for reason in reasons))

    def test_clean_email_says_no_signal(self):
        reasons = explain(signals("Meeting", "The notes are in the shared folder."))
        self.assertEqual(reasons, ["no common phishing signals found"])


class TextTest(unittest.TestCase):
    def test_html_becomes_text_and_keeps_link(self):
        text = html_to_text('<p>Hello <a href="https://site.example/x">open</a></p>')
        self.assertNotIn("<", text)
        self.assertIn("open", text)
        self.assertIn("https://site.example/x", text)

    def test_email_text_has_subject_first(self):
        self.assertTrue(email_text("Subject line", "Body text").startswith("Subject line"))


if __name__ == "__main__":
    unittest.main()
