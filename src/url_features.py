"""Deterministic lexical features for a URL-based phishing classifier."""

from collections import Counter
from ipaddress import ip_address
from math import fsum, log2
import re
from urllib.parse import urlsplit


FEATURE_NAMES = [
    "url_length", "hostname_length", "hostname_labels", "is_ip_address",
    "hostname_digits", "hostname_hyphens", "hostname_entropy", "tld_length",
    "path_length", "path_depth", "path_digits", "query_length",
    "query_parameters", "fragment_length", "url_digits", "url_letters",
    "url_special_chars", "digit_ratio", "letter_ratio", "special_ratio",
    "dot_count", "hyphen_count", "underscore_count", "encoded_octets",
    "has_userinfo", "has_port",
]


def shannon_entropy(text):
    if not text:
        return 0.0
    counts = Counter(text)
    total = len(text)
    return round(-fsum((count / total) * log2(count / total)
                       for count in counts.values()), 6) or 0.0


def analyze_url(value):
    """Return a normalized hostname and features, with no network requests."""
    if not isinstance(value, str):
        raise ValueError("URL must be a string")
    value = value.strip()
    if not value or any(char.isspace() for char in value):
        raise ValueError("Empty URL or whitespace inside URL")

    candidate = value if "://" in value or value.startswith("//") else "//" + value
    parts = urlsplit(candidate)
    if parts.scheme and parts.scheme.lower() not in {"http", "https"}:
        raise ValueError("Only HTTP/HTTPS website URLs are supported")
    host = (parts.hostname or "").lower().rstrip(".")
    if not host:
        raise ValueError("URL has no hostname")
    port = parts.port  # Also validates an explicit port number.

    try:
        ip_address(host)
        is_ip = True
    except ValueError:
        is_ip = False
        try:
            host = host.encode("idna").decode("ascii")
        except UnicodeError as error:
            raise ValueError("Invalid internationalized hostname") from error

    # Normalize collection-sensitive syntax. Keep the same rule at inference.
    if not is_ip and host.startswith("www.") and len(host) > 4:
        host = host[4:]
    path = "" if parts.path == "/" else parts.path
    query = parts.query
    fragment = parts.fragment
    payload = host + path + ("?" + query if query else "") + ("#" + fragment if fragment else "")

    length = len(payload)
    digits = sum(char.isdigit() for char in payload)
    letters = sum(char.isalpha() for char in payload)
    special = length - digits - letters
    host_labels = host.split(".")
    values = [
        length, len(host), len(host_labels) if not is_ip else 1, int(is_ip),
        sum(char.isdigit() for char in host), host.count("-"),
        shannon_entropy(host), len(host_labels[-1]) if not is_ip and len(host_labels) > 1 else 0,
        len(path), sum(bool(segment) for segment in path.split("/")),
        sum(char.isdigit() for char in path), len(query),
        len([item for item in query.split("&") if item]) if query else 0,
        len(fragment), digits, letters, special,
        digits / length, letters / length, special / length,
        payload.count("."), payload.count("-"), payload.count("_"),
        len(re.findall(r"%[0-9a-fA-F]{2}", payload)),
        int(parts.username is not None), int(port is not None),
    ]
    return host, dict(zip(FEATURE_NAMES, values))


def extract_url_features(url):
    """Compute exactly the feature representation used to train the model."""
    return analyze_url(url)[1]
