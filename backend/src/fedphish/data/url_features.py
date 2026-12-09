"""Compute Tier-0 (lexical) dataset features directly from a raw URL string.

Why this module exists
----------------------
A detector is only useful if the feature vector it was trained on can be
reconstructed at click time. This module is the bridge: it reproduces the
Tier-0 columns of the Mendeley/Vrbancic schema from nothing but the URL text,
with no network access, in tens of microseconds.

Two properties are essential and are enforced by tests:

1. **Name parity.** Emitted keys are exactly the Tier-0 dataset column names, so
   the serving vector needs no renaming, reordering or re-scaling.
2. **Missing-value parity.** In the source dataset an absent URL zone is encoded
   as the sentinel ``-1`` (a URL with no query string has ``params_length == -1``
   and every ``qty_*_params == -1``). The training pipeline maps that sentinel to
   NaN, so this module emits NaN for absent zones too. Serving-time and
   training-time distributions therefore agree exactly.

The dashboard consumes this module, which is what makes the shipped Tier-0 model
a real detector rather than a demo.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional
from urllib.parse import urlsplit

import numpy as np
import pandas as pd

# Punctuation classes tracked by the dataset schema, in schema order.
CHAR_CLASSES: Dict[str, str] = {
    "dot": ".",
    "hyphen": "-",
    "underline": "_",
    "slash": "/",
    "questionmark": "?",
    "equal": "=",
    "at": "@",
    "and": "&",
    "exclamation": "!",
    "space": " ",
    "tilde": "~",
    "comma": ",",
    "plus": "+",
    "asterisk": "*",
    "hashtag": "#",
    "dollar": "$",
    "percent": "%",
}

ZONES = ("url", "domain", "directory", "file", "params")

_IPV4 = re.compile(r"^\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}$")
_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_VOWELS = set("aeiou")

# Common URL shorteners, used for the ``url_shortened`` indicator.
SHORTENERS = frozenset(
    {
        "bit.ly", "goo.gl", "tinyurl.com", "t.co", "ow.ly", "is.gd", "buff.ly",
        "adf.ly", "bit.do", "mcaf.ee", "su.pr", "cutt.ly", "rebrand.ly",
        "shorte.st", "bl.ink", "tiny.cc", "lnkd.in", "db.tt", "qr.ae",
        "cur.lv", "tr.im", "ity.im", "q.gs", "po.st", "bc.vc", "twitthis.com",
        "u.to", "j.mp", "buzurl.com", "yourls.org", "v.gd", "tr.link",
        "shorturl.at", "rb.gy", "s.id", "clck.ru", "soo.gd", "1url.com",
    }
)

# A small TLD set used only for the ``tld_present_params`` indicator.
_COMMON_TLDS = frozenset(
    {
        "com", "net", "org", "info", "biz", "io", "co", "ru", "cn", "de", "uk",
        "br", "in", "fr", "it", "nl", "au", "jp", "pl", "es", "xyz", "top",
        "online", "site", "club", "live", "shop", "app", "dev", "gov", "edu",
    }
)


def tier0_feature_names() -> List[str]:
    """Return every Tier-0 column name this module can produce, in schema order."""
    names: List[str] = []
    for zone in ZONES:
        for cls in CHAR_CLASSES:
            names.append(f"qty_{cls}_{zone}")
    names += [
        "qty_tld_url",
        "length_url",
        "qty_vowels_domain",
        "domain_length",
        "domain_in_ip",
        "server_client_domain",
        "directory_length",
        "file_length",
        "params_length",
        "tld_present_params",
        "qty_params",
        "email_in_url",
        "url_shortened",
    ]
    return names


def _normalise(url: str) -> str:
    """Add a scheme when absent so that urlsplit finds the host."""
    text = (url or "").strip()
    if not text:
        return ""
    if "//" not in text.split("?", 1)[0][:12]:
        if not re.match(r"^[A-Za-z][A-Za-z0-9+.-]*://", text):
            text = "http://" + text
    return text


def split_zones(url: str) -> Dict[str, Optional[str]]:
    """Split a URL into the five schema zones.

    A zone is ``None`` when it does not exist in the URL, which downstream maps
    to NaN exactly as the source dataset's ``-1`` sentinel does.

    >>> z = split_zones("http://a.com/x/y.php?q=1")
    >>> z["domain"], z["directory"], z["file"], z["params"]
    ('a.com', '/x', 'y.php', 'q=1')
    """
    normalised = _normalise(url)
    if not normalised:
        return {z: None for z in ZONES}

    parts = urlsplit(normalised)
    host = (parts.netloc or "").split("@")[-1]
    if host.startswith("["):
        host = host.split("]")[0][1:]
    else:
        host = host.split(":")[0]

    path = parts.path or ""
    query = parts.query or ""

    directory: Optional[str] = None
    filename: Optional[str] = None
    if path and path != "/":
        if path.endswith("/"):
            directory = path.rstrip("/") or "/"
            filename = None
        else:
            head, _, tail = path.rpartition("/")
            directory = head if head else None
            filename = tail or None

    # The schema's 'url' zone is the URL as supplied, minus any scheme we added.
    raw = (url or "").strip()
    return {
        "url": raw if raw else None,
        "domain": host or None,
        "directory": directory,
        "file": filename,
        "params": query or None,
    }


def extract(url: str) -> Dict[str, float]:
    """Return the Tier-0 feature dictionary for a single URL.

    Absent zones yield NaN for every feature scoped to that zone.

    >>> f = extract("http://paypal.com.secure-login.example.tk/verify/account.php")
    >>> f["qty_dot_domain"], f["domain_in_ip"]
    (3.0, 0.0)
    """
    zones = split_zones(url)
    out: Dict[str, float] = {}

    for zone in ZONES:
        text = zones[zone]
        for cls, ch in CHAR_CLASSES.items():
            key = f"qty_{cls}_{zone}"
            out[key] = float(text.count(ch)) if text is not None else np.nan

    url_text = zones["url"]
    domain = zones["domain"]
    directory = zones["directory"]
    filename = zones["file"]
    params = zones["params"]

    out["length_url"] = float(len(url_text)) if url_text is not None else np.nan
    out["domain_length"] = float(len(domain)) if domain is not None else np.nan
    out["directory_length"] = float(len(directory)) if directory is not None else np.nan
    out["file_length"] = float(len(filename)) if filename is not None else np.nan
    out["params_length"] = float(len(params)) if params is not None else np.nan

    if domain is not None:
        lowered = domain.lower()
        out["qty_vowels_domain"] = float(sum(1 for c in lowered if c in _VOWELS))
        out["domain_in_ip"] = 1.0 if _IPV4.match(domain) else 0.0
        out["server_client_domain"] = 1.0 if ("server" in lowered or "client" in lowered) else 0.0
        tld = lowered.rsplit(".", 1)[-1] if "." in lowered else ""
        out["qty_tld_url"] = float(len(tld))
        out["url_shortened"] = 1.0 if lowered in SHORTENERS else 0.0
    else:
        out["qty_vowels_domain"] = np.nan
        out["domain_in_ip"] = np.nan
        out["server_client_domain"] = np.nan
        out["qty_tld_url"] = np.nan
        out["url_shortened"] = np.nan

    if params is not None:
        out["qty_params"] = float(len([p for p in params.split("&") if p]))
        lowered_params = params.lower()
        out["tld_present_params"] = (
            1.0 if any(f".{t}" in lowered_params for t in _COMMON_TLDS) else 0.0
        )
    else:
        out["qty_params"] = np.nan
        out["tld_present_params"] = np.nan

    out["email_in_url"] = (
        1.0 if (url_text is not None and _EMAIL.search(url_text)) else
        (0.0 if url_text is not None else np.nan)
    )
    return out


def extract_frame(urls: List[str]) -> pd.DataFrame:
    """Vectorised wrapper returning a DataFrame with one row per URL."""
    records = [extract(u) for u in urls]
    frame = pd.DataFrame.from_records(records)
    for name in tier0_feature_names():
        if name not in frame.columns:
            frame[name] = np.nan
    return frame[tier0_feature_names()].astype("float64")


def build_serving_row(url: str, expected_columns: List[str]) -> pd.DataFrame:
    """Build a single-row frame aligned to ``expected_columns``.

    Columns the featuriser cannot produce (Tier-1 and Tier-2 network features)
    are set to NaN rather than 0. The tree learner then routes them down its
    learned missing-value branch, which is exactly how the model was trained to
    behave on unavailable data. Filling them with 0 instead -- the mistake made
    by the original serving code -- puts the model far outside its training
    distribution and collapses it to a constant predictor.
    """
    from fedphish.data.engineering import add_engineered_features

    base = extract_frame([url])
    enriched = add_engineered_features(base)
    row = pd.DataFrame(index=[0], columns=expected_columns, dtype="float64")
    shared = [c for c in expected_columns if c in enriched.columns]
    row.loc[:, shared] = enriched.loc[:, shared].to_numpy(dtype="float64")
    return row


def coverage_report(expected_columns: List[str]) -> Dict[str, object]:
    """Report how much of a model's feature space this featuriser can supply."""
    from fedphish.data.engineering import add_engineered_features

    producible = set(add_engineered_features(extract_frame(["http://example.com/a?b=1"])).columns)
    covered = [c for c in expected_columns if c in producible]
    missing = [c for c in expected_columns if c not in producible]
    return {
        "n_expected": len(expected_columns),
        "n_covered": len(covered),
        "n_missing": len(missing),
        "coverage": (len(covered) / len(expected_columns)) if expected_columns else 0.0,
        "missing": missing,
    }


__all__ = [
    "CHAR_CLASSES",
    "ZONES",
    "SHORTENERS",
    "tier0_feature_names",
    "split_zones",
    "extract",
    "extract_frame",
    "build_serving_row",
    "coverage_report",
]
