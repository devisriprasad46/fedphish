"""Acquisition-cost tiers for phishing URL features.


Categorizes every feature into Tier 0 (instant URL string), Tier 1 (DNS/HTML), or Tier 2 (slow WHOIS/external lookups).
Lets experiments filter features by deployment latency budget.


Motivation
----------
Published phishing detectors are routinely evaluated on feature sets that cannot
be computed at click time. On the Mendeley/Vrbancic schema the most predictive
columns (asn_ip, ttl_hostname, time_domain_activation, time_response) each
require a live DNS, WHOIS or HTTP round trip. A model that depends on them
cannot run inside a browser extension, which is precisely where phishing
decisions have to be made.

We therefore partition the feature space by acquisition cost rather than by
statistical importance:

  Tier 0 'lexical'  -- pure string arithmetic on the URL, no I/O at all.
  Tier 1 'network'  -- one DNS / TLS handshake round trip.
  Tier 2 'external' -- WHOIS, HTTP fetch, or third-party index query.

Every experiment can then be run at a cost budget, and the accuracy/latency
Pareto front becomes a first-class result instead of an afterthought. The Tier-0
model is the one that actually ships in the dashboard, because
fedphish.data.url_features can reproduce all Tier-0 columns from a raw URL.

Tier assignment is rule-based with two explicit override sets, and
validate_coverage asserts that every dataset column was assigned. Adding a
column to the dataset therefore cannot silently skip tiering.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Sequence

TIER_LEXICAL = 0
TIER_NETWORK = 1
TIER_EXTERNAL = 2

TIER_NAMES: Dict[int, str] = {
    TIER_LEXICAL: "lexical",
    TIER_NETWORK: "network",
    TIER_EXTERNAL: "external",
}

TIER_LABELS: Dict[int, str] = {
    TIER_LEXICAL: "T0 (lexical, offline)",
    TIER_NETWORK: "T1 (+DNS/TLS)",
    TIER_EXTERNAL: "T2 (+WHOIS/HTTP)",
}

# Per-feature marginal acquisition latency in milliseconds.
#
# Tier 0 is measured by fedphish.experiments.exp07_efficiency on the shipped URL
# featuriser. Tiers 1 and 2 are conservative wall-clock estimates for a warm
# caching resolver and a commercial WHOIS/HTTP endpoint; they are reported as
# estimates in the paper, never as measurements.
TIER_LATENCY_MS: Dict[int, float] = {
    TIER_LEXICAL: 0.02,
    TIER_NETWORK: 35.0,
    TIER_EXTERNAL: 450.0,
}

TIER_LATENCY_PROVENANCE: Dict[int, str] = {
    TIER_LEXICAL: "measured (this work)",
    TIER_NETWORK: "estimated: single cached DNS/TLS round trip",
    TIER_EXTERNAL: "estimated: WHOIS + HTTP fetch + index query",
}

TIER_DEPLOYABLE_IN_BROWSER: Dict[int, bool] = {
    TIER_LEXICAL: True,
    TIER_NETWORK: False,
    TIER_EXTERNAL: False,
}

# One DNS / TLS round trip.
NETWORK_FEATURES: frozenset = frozenset(
    {
        "domain_spf",
        "qty_ip_resolved",
        "qty_nameservers",
        "qty_mx_servers",
        "ttl_hostname",
        "tls_ssl_certificate",
    }
)

# WHOIS record, live HTTP fetch, or a third-party search/reputation index.
EXTERNAL_FEATURES: frozenset = frozenset(
    {
        "asn_ip",
        "time_response",
        "time_domain_activation",
        "time_domain_expiration",
        "qty_redirects",
        "url_google_index",
        "domain_google_index",
    }
)

# Lexical zones recognised by the suffix rule.
LEXICAL_ZONES = ("_url", "_domain", "_directory", "_file", "_params")

# Lexical columns that do not carry a zone suffix.
LEXICAL_EXTRA: frozenset = frozenset(
    {
        "length_url",
        "domain_length",
        "directory_length",
        "file_length",
        "params_length",
        "qty_params",
        "qty_tld_url",
        "qty_vowels_domain",
        "domain_in_ip",
        "server_client_domain",
        "tld_present_params",
        "email_in_url",
        "url_shortened",
    }
)


def assign_tier(column: str) -> int:
    """Return the acquisition tier of a column.

    Engineered features inherit the maximum tier of their inputs; the convention
    is that the engineering module names them with a '__tN' suffix so that
    tiering stays exact.

    >>> assign_tier("qty_dot_url")
    0
    >>> assign_tier("ttl_hostname")
    1
    >>> assign_tier("asn_ip")
    2
    """
    if "__t" in column:
        tag = column.rsplit("__t", 1)[-1]
        head = tag.split("_", 1)[0]
        if head.isdigit() and int(head) in TIER_NAMES:
            return int(head)

    if column.startswith("isna__"):
        return assign_tier(column[6:])

    if column in EXTERNAL_FEATURES:
        return TIER_EXTERNAL
    if column in NETWORK_FEATURES:
        return TIER_NETWORK
    if column in LEXICAL_EXTRA:
        return TIER_LEXICAL
    if column.startswith("qty_") and column.endswith(LEXICAL_ZONES):
        return TIER_LEXICAL
    if column.endswith("_length"):
        return TIER_LEXICAL

    # Unknown columns default to the most expensive tier: a conservative choice
    # that can only understate the deployability of the Tier-0 model.
    return TIER_EXTERNAL


def tier_map(columns: Iterable[str]) -> Dict[str, int]:
    """Return a mapping of column name to tier."""
    return {c: assign_tier(c) for c in columns}


def columns_within_budget(columns: Sequence[str], max_tier: int) -> List[str]:
    """Return the subset of columns obtainable at or below max_tier.

    >>> columns_within_budget(["length_url", "ttl_hostname", "asn_ip"], 1)
    ['length_url', 'ttl_hostname']
    """
    if max_tier not in TIER_NAMES:
        raise ValueError("max_tier must be 0, 1 or 2; got %r" % (max_tier,))
    return [c for c in columns if assign_tier(c) <= max_tier]


def budget_latency_ms(max_tier: int) -> float:
    """Cumulative per-URL feature-acquisition latency for a tier budget.

    Tiers compose additively because a Tier-2 model also needs Tier-0 and
    Tier-1 columns.

    >>> budget_latency_ms(0)
    0.02
    """
    return float(sum(TIER_LATENCY_MS[t] for t in TIER_NAMES if t <= max_tier))


def tier_counts(columns: Iterable[str]) -> Dict[int, int]:
    """Return a mapping of tier to number of columns."""
    counts = {t: 0 for t in TIER_NAMES}
    for column in columns:
        counts[assign_tier(column)] += 1
    return counts


def validate_coverage(columns: Sequence[str], strict: bool = True) -> List[str]:
    """Flag columns that only matched the conservative fallback rule.

    Returns the list of unrecognised column names. With strict=True a non-empty
    list raises, turning 'someone added a column and forgot to tier it' into a
    loud failure instead of a silent mis-measurement.
    """
    unknown: List[str] = []
    for column in columns:
        if "__t" in column or column.startswith("isna__"):
            continue
        if (
            column in EXTERNAL_FEATURES
            or column in NETWORK_FEATURES
            or column in LEXICAL_EXTRA
            or (column.startswith("qty_") and column.endswith(LEXICAL_ZONES))
            or column.endswith("_length")
        ):
            continue
        unknown.append(column)
    if unknown and strict:
        raise ValueError(
            "un-tiered columns encountered (add them to NETWORK_FEATURES, "
            "EXTERNAL_FEATURES or LEXICAL_EXTRA): %s" % (sorted(unknown),)
        )
    return unknown


def summary_rows(columns: Sequence[str]) -> List[Dict[str, object]]:
    """Rows describing each tier, for tables and the dashboard."""
    counts = tier_counts(columns)
    rows: List[Dict[str, object]] = []
    cumulative = 0
    for tier in sorted(TIER_NAMES):
        cumulative += counts[tier]
        rows.append(
            {
                "tier": tier,
                "name": TIER_NAMES[tier],
                "label": TIER_LABELS[tier],
                "n_features": counts[tier],
                "n_features_cumulative": cumulative,
                "marginal_latency_ms": TIER_LATENCY_MS[tier],
                "cumulative_latency_ms": budget_latency_ms(tier),
                "browser_deployable": TIER_DEPLOYABLE_IN_BROWSER[tier],
                "latency_provenance": TIER_LATENCY_PROVENANCE[tier],
            }
        )
    return rows


__all__ = [
    "TIER_LEXICAL",
    "TIER_NETWORK",
    "TIER_EXTERNAL",
    "TIER_NAMES",
    "TIER_LABELS",
    "TIER_LATENCY_MS",
    "TIER_LATENCY_PROVENANCE",
    "TIER_DEPLOYABLE_IN_BROWSER",
    "NETWORK_FEATURES",
    "EXTERNAL_FEATURES",
    "LEXICAL_EXTRA",
    "assign_tier",
    "tier_map",
    "columns_within_budget",
    "budget_latency_ms",
    "tier_counts",
    "validate_coverage",
    "summary_rows",
]
