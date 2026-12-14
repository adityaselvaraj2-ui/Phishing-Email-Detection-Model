"""Turn an email into numbers a model can learn from.

Two kinds of features are used:

1. Signals - hand-written checks a person can read: links, urgent words,
   requests for passwords, odd characters.
2. Text - word and character patterns learned by TF-IDF.
"""

from __future__ import annotations

import re
from html import unescape
from urllib.parse import urlparse

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

URL_RE = re.compile(r"https?://[^\s<>\"')\]]+", re.IGNORECASE)
BARE_DOMAIN_RE = re.compile(r"\bwww\.[a-z0-9.-]+\.[a-z]{2,}\b", re.IGNORECASE)
IP_URL_RE = re.compile(r"https?://\d{1,3}(?:\.\d{1,3}){3}", re.IGNORECASE)
ANCHOR_RE = re.compile(r'<a[^>]+href=["\']([^"\']+)["\'][^>]*>(.*?)</a>', re.IGNORECASE | re.DOTALL)
ATTACHMENT_RE = re.compile(r"\b[\w-]+\.(?:exe|scr|js|jar|bat|cmd|zip|rar|iso|htm|html)\b", re.IGNORECASE)

SHORTENERS = {
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd", "buff.ly",
    "cutt.ly", "rebrand.ly", "shorturl.at", "rb.gy", "tiny.cc", "bit.do",
    "cutt.us", "t.ly", "shorte.st", "adf.ly", "s.id",
}

SUSPICIOUS_TLDS = {
    ".zip", ".mov", ".xyz", ".top", ".tk", ".ml", ".ga", ".cf", ".gq", ".work",
    ".click", ".country", ".stream", ".review", ".kim", ".date", ".party", ".loan",
    ".men", ".win", ".bid", ".download", ".icu", ".cam", ".rest", ".surf", ".quest",
}

URGENCY_WORDS = {
    "urgent", "immediately", "expire", "expires", "expiring", "last warning",
    "final notice", "act now", "limited time", "suspended", "deactivate",
    "deadline", "attention", "important notice", "within 24 hours", "as soon as possible",
}

CREDENTIAL_WORDS = {
    "verify your account", "verify your identity", "confirm your", "update your details",
    "update your payment", "sign in", "log in", "login", "password", "credentials",
    "click here", "validate", "unlock", "re-activate", "reactivate", "social security",
    "one-time password", "otp", "pin code", "security code", "reset your password",
    "account has been locked", "unusual activity",
}

MONEY_WORDS = {
    "winner", "you have won", "lottery", "prize", "reward", "gift card", "claim",
    "refund", "cash", "usd", "million", "inheritance", "beneficiary", "bank account",
    "wire transfer", "fund transfer", "investment", "atm card", "compensation",
    "processing fee", "western union", "money gram",
}

THREAT_WORDS = {
    "legal action", "court", "police", "law enforcement", "terminate", "blocked",
    "close your account", "unauthorised", "unauthorized", "illegal", "penalty",
    "fine", "arrested", "lawsuit", "suspend your account",
}

GENERIC_GREETINGS = {
    "dear customer", "dear user", "dear valued customer", "dear friend",
    "dear account holder", "dear sir/madam", "dear member", "attention:",
}

# Order matters: the model sees the columns in this order.
SIGNAL_NAMES = [
    "url_count",
    "url_from_ip",
    "url_shortener",
    "url_bad_tld",
    "url_no_https",
    "url_at_sign",
    "url_very_long",
    "url_punycode",
    "url_many_dots",
    "url_hidden_target",
    "urgency_hits",
    "credential_hits",
    "money_hits",
    "threat_hits",
    "generic_greeting",
    "exclamation_marks",
    "uppercase_ratio",
    "digit_ratio",
    "word_count",
    "attachment_hint",
    "dollar_signs",
]


def find_urls(text: str) -> list[str]:
    urls = URL_RE.findall(text or "")
    urls.extend(BARE_DOMAIN_RE.findall(text or ""))
    return urls


def _host(url: str) -> str:
    if not url.lower().startswith("http"):
        url = "http://" + url
    try:
        return (urlparse(url).hostname or "").lower()
    except ValueError:
        return ""


def _count_words(text: str, words: set[str]) -> int:
    lower = text.lower()
    return sum(1 for word in words if word in lower)


def signals(subject: str, body: str) -> dict[str, float]:
    """Return the named signal values for one email."""
    text = f"{subject}\n{body}"
    lower = text.lower()
    urls = find_urls(text)
    hosts = [_host(url) for url in urls]

    words = text.split()
    letters = [char for char in text if char.isalpha()]
    letters_and_digits = sum(1 for char in text if char.isalnum())
    uppercase = sum(1 for char in letters if char.isupper())

    hidden = 0
    for href, anchor in ANCHOR_RE.findall(body or ""):
        anchor_text = re.sub(r"<[^>]+>", "", anchor).strip()
        if "http" in anchor_text.lower() and _host(href) not in _host(anchor_text):
            hidden += 1

    values = {
        "url_count": len(urls),
        "url_from_ip": sum(1 for url in urls if IP_URL_RE.match(url)),
        "url_shortener": sum(1 for host in hosts if host in SHORTENERS),
        "url_bad_tld": sum(1 for host in hosts if any(host.endswith(tld) for tld in SUSPICIOUS_TLDS)),
        "url_no_https": sum(1 for url in urls if url.lower().startswith("http://")),
        "url_at_sign": sum(1 for url in urls if "@" in url),
        "url_very_long": sum(1 for url in urls if len(url) > 75),
        "url_punycode": sum(1 for host in hosts if "xn--" in host),
        "url_many_dots": sum(1 for host in hosts if host.count(".") >= 3),
        "url_hidden_target": hidden,
        "urgency_hits": _count_words(text, URGENCY_WORDS),
        "credential_hits": _count_words(text, CREDENTIAL_WORDS),
        "money_hits": _count_words(text, MONEY_WORDS),
        "threat_hits": _count_words(text, THREAT_WORDS),
        "generic_greeting": _count_words(text, GENERIC_GREETINGS),
        "exclamation_marks": text.count("!"),
        "uppercase_ratio": round(uppercase / len(letters), 4) if letters else 0.0,
        "digit_ratio": round(sum(1 for char in text if char.isdigit()) / max(1, letters_and_digits), 4),
        "word_count": len(words),
        "attachment_hint": len(ATTACHMENT_RE.findall(text)),
        "dollar_signs": text.count("$"),
    }
    # Keep the order stable.
    return {name: float(values[name]) for name in SIGNAL_NAMES}


def signal_vector(subject: str, body: str) -> np.ndarray:
    values = signals(subject, body)
    return np.array([values[name] for name in SIGNAL_NAMES], dtype=float)


def explain(values: dict[str, float]) -> list[str]:
    """Turn fired signals into short, readable reasons."""
    reasons: list[str] = []

    if values["url_from_ip"]:
        reasons.append(f"{int(values['url_from_ip'])} link(s) point to a raw IP address, not a domain name")
    if values["url_shortener"]:
        reasons.append(f"{int(values['url_shortener'])} shortened link(s) hide the real destination")
    if values["url_bad_tld"]:
        reasons.append(f"{int(values['url_bad_tld'])} link(s) use a domain ending often used for abuse")
    if values["url_at_sign"]:
        reasons.append("a link contains '@', which can hide the true host")
    if values["url_punycode"]:
        reasons.append("a link uses punycode, a way to fake a familiar domain")
    if values["url_hidden_target"]:
        reasons.append("link text shows one address but the link opens another")
    if values["url_no_https"] and values["url_count"]:
        reasons.append("links use plain http, so the traffic is not encrypted")
    if values["credential_hits"] >= 2:
        reasons.append(f"{int(values['credential_hits'])} phrases ask for account details or a login")
    elif values["credential_hits"]:
        reasons.append("the text asks the reader to sign in or confirm account details")
    if values["urgency_hits"] >= 2:
        reasons.append(f"{int(values['urgency_hits'])} phrases push the reader to act fast")
    elif values["urgency_hits"]:
        reasons.append("the text uses urgency to push a quick action")
    if values["money_hits"] >= 2:
        reasons.append(f"{int(values['money_hits'])} phrases about money, prizes or refunds")
    elif values["money_hits"]:
        reasons.append("the text mentions a prize, refund or money transfer")
    if values["threat_hits"]:
        reasons.append("the text threatens the reader with account loss or legal action")
    if values["generic_greeting"]:
        reasons.append("the greeting is generic instead of using a name")
    if values["attachment_hint"] and values["money_hits"]:
        reasons.append("an attachment comes with a money offer")
    if values["uppercase_ratio"] > 0.35 and values["word_count"] > 8:
        reasons.append("much of the text is in capital letters")
    if values["exclamation_marks"] >= 5:
        reasons.append("many exclamation marks")
    if not reasons:
        reasons.append("no common phishing signals found")
    return reasons


class SignalExtractor(BaseEstimator, TransformerMixin):
    """scikit-learn step that converts emails into the signal columns."""

    def fit(self, X, y=None):  # noqa: N803 - sklearn uses X
        return self

    def transform(self, X):  # noqa: N803
        return np.array([signal_vector(item.subject, item.body) for item in X], dtype=float)

    def get_feature_names_out(self, input_features=None):  # noqa: N803
        return np.array(SIGNAL_NAMES, dtype=object)


def html_to_text(markup: str) -> str:
    """Turn HTML into plain text but keep the link targets."""
    text = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", markup, flags=re.IGNORECASE | re.DOTALL)
    text = ANCHOR_RE.sub(lambda match: f" {re.sub(r'<[^>]+>', ' ', match.group(2))} {match.group(1)} ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    return " ".join(unescape(text).split())


def email_text(subject: str, body: str) -> str:
    text = f"{subject or ''}\n{body or ''}".strip()
    if "<" in text and ">" in text:
        text = f"{subject or ''}\n{html_to_text(body or '')}".strip()
    return text


class TextExtractor(BaseEstimator, TransformerMixin):
    """scikit-learn step that joins subject and body into one plain string."""

    def fit(self, X, y=None):  # noqa: N803
        return self

    def transform(self, X):  # noqa: N803
        return [email_text(item.subject, item.body) for item in X]
