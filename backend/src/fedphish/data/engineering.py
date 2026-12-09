"""Leakage-free engineered features.


Creates additional domain-specific engineered features (such as ratios and structural indicators) from the cleaned dataset.
Used identically during both offline training and real-time URL serving.


Design rules
------------
1. Every engineered feature is a *row-local* function of that row only. No
   column statistic (mean, median, min, max, quantile) is used, so features can
   be computed identically at training time and at serving time and there is no
   train/serve skew and no fit/transform ordering hazard.
2. Ratios propagate NaN when the denominator is unavailable instead of being
   fudged with an epsilon. The tree learner routes missing values explicitly,
   so an honest NaN is strictly more informative than a fabricated 0.
3. No monotone transforms (log1p, standardisation, min-max). Axis-aligned tree
   splits are invariant to them, so applying them adds serving complexity and
   zero accuracy. This removes an entire class of deployment bug.
4. Every feature name carries a '__tN' suffix recording the acquisition tier of
   its most expensive input, so fedphish.data.feature_tiers can tier derived
   columns exactly.

Each feature is documented with the phishing signal it is meant to capture.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd


def _ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """Safe elementwise ratio: NaN wherever the denominator is <= 0 or missing."""
    num = pd.to_numeric(numerator, errors="coerce").astype("float64")
    den = pd.to_numeric(denominator, errors="coerce").astype("float64")
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where((den > 0) & np.isfinite(den) & np.isfinite(num), num / den, np.nan)
    return pd.Series(out, index=num.index, dtype="float64")


def _col(frame: pd.DataFrame, name: str) -> pd.Series:
    """Fetch a column, or an all-NaN column if the dataset lacks it."""
    if name in frame.columns:
        return pd.to_numeric(frame[name], errors="coerce").astype("float64")
    return pd.Series(np.nan, index=frame.index, dtype="float64")


# Documentation of every engineered feature: name -> (tier, rationale).
FEATURE_DOCS: Dict[str, str] = {
    "slash_density__t0": "Path segments per character. Deep paths hide the brand.",
    "dot_density__t0": "Dots per domain character. Captures subdomain chaining "
    "such as paypal.com.security.example.net.",
    "domain_url_ratio__t0": "Share of the URL occupied by the registrable host. "
    "Low values mean a long obfuscating path.",
    "param_ratio__t0": "Share of the URL occupied by the query string. Credential "
    "harvesting kits carry long encoded payloads.",
    "special_char_ratio__t0": "Density of hyphen, underscore, at, question mark, "
    "equals, ampersand and percent in the whole URL.",
    "vowel_ratio__t0": "Vowels per domain character. Algorithmically generated "
    "domains are vowel-poor.",
    "path_depth_ratio__t0": "Directory separators per directory character.",
    "subdomain_ratio__t0": "Share of all URL dots that fall inside the host.",
    "file_ratio__t0": "Share of the URL occupied by the terminal file name.",
    "charset_diversity__t0": "Fraction of the 17 tracked punctuation classes that "
    "appear at least once. A cheap URL-entropy proxy.",
    "encoded_ratio__t0": "Percent-signs per character, a proxy for URL encoding "
    "used to smuggle look-alike text.",
    "mx_ns_ratio__t1": "Mail exchangers per name server. Parked and disposable "
    "phishing hosts publish name servers but no mail.",
    "resolution_ratio__t1": "Resolved A records per name server; fast-flux hosting "
    "inflates this.",
    "domain_lifetime_ratio__t2": "Elapsed share of the registration window, i.e. "
    "activation / (activation + remaining). Young domains score near 0.",
}

ENGINEERED_FEATURES: List[str] = list(FEATURE_DOCS)

_URL_SPECIALS = (
    "qty_hyphen_url",
    "qty_underline_url",
    "qty_at_url",
    "qty_questionmark_url",
    "qty_equal_url",
    "qty_and_url",
    "qty_percent_url",
)

_PUNCT_CLASSES = (
    "qty_dot_url",
    "qty_hyphen_url",
    "qty_underline_url",
    "qty_slash_url",
    "qty_questionmark_url",
    "qty_equal_url",
    "qty_at_url",
    "qty_and_url",
    "qty_exclamation_url",
    "qty_space_url",
    "qty_tilde_url",
    "qty_comma_url",
    "qty_plus_url",
    "qty_asterisk_url",
    "qty_hashtag_url",
    "qty_dollar_url",
    "qty_percent_url",
)


def add_engineered_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``frame`` with the engineered columns appended.

    The function is idempotent and order-independent, and never reads any
    statistic of the input, so it can be applied to a single row at serving
    time with identical results.
    """
    length_url = _col(frame, "length_url")
    domain_length = _col(frame, "domain_length")
    directory_length = _col(frame, "directory_length")
    file_length = _col(frame, "file_length")
    params_length = _col(frame, "params_length")

    new: Dict[str, pd.Series] = {}

    # -- Tier 0: pure lexical -------------------------------------------------
    new["slash_density__t0"] = _ratio(_col(frame, "qty_slash_url"), length_url)
    new["dot_density__t0"] = _ratio(_col(frame, "qty_dot_domain"), domain_length)
    new["domain_url_ratio__t0"] = _ratio(domain_length, length_url)
    new["param_ratio__t0"] = _ratio(params_length, length_url)

    specials = sum((_col(frame, c) for c in _URL_SPECIALS), start=pd.Series(0.0, index=frame.index))
    new["special_char_ratio__t0"] = _ratio(specials, length_url)

    new["vowel_ratio__t0"] = _ratio(_col(frame, "qty_vowels_domain"), domain_length)
    new["path_depth_ratio__t0"] = _ratio(_col(frame, "qty_slash_directory"), directory_length)
    new["subdomain_ratio__t0"] = _ratio(_col(frame, "qty_dot_domain"), _col(frame, "qty_dot_url"))
    new["file_ratio__t0"] = _ratio(file_length, length_url)

    present = pd.Series(0.0, index=frame.index, dtype="float64")
    observed = pd.Series(0.0, index=frame.index, dtype="float64")
    for name in _PUNCT_CLASSES:
        column = _col(frame, name)
        valid = column.notna()
        observed = observed + valid.astype("float64")
        present = present + (valid & (column > 0)).astype("float64")
    new["charset_diversity__t0"] = _ratio(present, observed)
    new["encoded_ratio__t0"] = _ratio(_col(frame, "qty_percent_url"), length_url)

    # -- Tier 1: one DNS round trip ------------------------------------------
    nameservers = _col(frame, "qty_nameservers")
    new["mx_ns_ratio__t1"] = _ratio(_col(frame, "qty_mx_servers"), nameservers)
    new["resolution_ratio__t1"] = _ratio(_col(frame, "qty_ip_resolved"), nameservers)

    # -- Tier 2: WHOIS -------------------------------------------------------
    activation = _col(frame, "time_domain_activation")
    expiration = _col(frame, "time_domain_expiration")
    new["domain_lifetime_ratio__t2"] = _ratio(activation, activation + expiration)

    # Single concat avoids the fragmentation warning that repeated insertion
    # into a wide DataFrame triggers.
    additions = pd.DataFrame(new, index=frame.index)
    missing = [c for c in ENGINEERED_FEATURES if c not in additions.columns]
    if missing:
        raise RuntimeError("engineering produced no column for: %s" % (missing,))
    return pd.concat([frame, additions[ENGINEERED_FEATURES]], axis=1)


def feature_documentation() -> List[Dict[str, object]]:
    """Rows describing each engineered feature, for the paper appendix."""
    from fedphish.data.feature_tiers import assign_tier

    return [
        {"feature": name, "tier": assign_tier(name), "rationale": doc}
        for name, doc in FEATURE_DOCS.items()
    ]


__all__ = [
    "add_engineered_features",
    "ENGINEERED_FEATURES",
    "FEATURE_DOCS",
    "feature_documentation",
]
