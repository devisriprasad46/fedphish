"""Generation of the complete publication figure set.

Every figure is built from a saved experiment result file, never from live model
state. That separation matters for three reasons: figures can be regenerated
without retraining, a styling change costs seconds instead of an hour, and the
figures in the paper are provably the same numbers as the tables.

Each builder is defensive. A missing result file or an absent key produces a
skipped figure and a warning, not a crash, so a partial run still yields every
figure its data supports.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from fedphish.paths import FIGURE_DIR, figure_path
from fedphish.utils.io import load_json, result_exists
from fedphish.utils.logging_utils import get_logger
from fedphish.viz import style

LOGGER = get_logger()

OURS = "FedHistGBDT (ours)"


# --------------------------------------------------------------------- helpers
def _load(name: str) -> Optional[Dict[str, object]]:
    if not result_exists(name):
        LOGGER.warning("figure input missing: %s", name)
        return None
    try:
        return load_json(name)
    except Exception as error:  # pragma: no cover
        LOGGER.warning("could not read %s: %s", name, error)
        return None


def _num(value: object, default: float = 0.0) -> float:
    """Coerce a JSON value to float, tolerating None and non-numeric entries.

    Result files are written by many experiments over many runs. A single
    absent or null field must degrade one bar, never abort a whole figure.
    """
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _is_ours(label: str) -> bool:
    return "ours" in str(label).lower()


def _bar_color(label: str) -> str:
    text = str(label).lower()
    if "ours" in text:
        return style.PALETTE["ours"]
    if "prior" in text or "averaging" in text:
        return style.PALETTE["prior"]
    if "centralized" in text or "centralised" in text:
        return style.PALETTE["centralized"]
    if "single client" in text or "local" in text:
        return style.PALETTE["local"]
    return style.PALETTE["baseline"]


# ------------------------------------------------------------------ figure 01
def fig01_dataset_overview(results: Dict[str, Dict]) -> Optional[str]:
    """Class balance, missingness profile and feature-tier composition."""
    payload = results.get("dataset")
    if not payload:
        return None

    path = figure_path("fig01_dataset_overview")
    with style.figure_context(
        path, width=style.DOUBLE_COLUMN_WIDTH, height=2.2, ncols=3
    ) as (figure, axes):
        # Panel A: class balance before and after deduplication.
        axis = axes[0]
        raw_pos = float(payload.get("raw_positive", 0))
        raw_neg = float(payload.get("raw_negative", 0))
        kept_pos = float(payload.get("positive", 0))
        kept_neg = float(payload.get("negative", 0))
        x = np.arange(2)
        width = 0.38
        axis.bar(x - width / 2, [raw_neg, raw_pos], width, label="as shipped", color=style.PALETTE["muted"])
        axis.bar(x + width / 2, [kept_neg, kept_pos], width, label="deduplicated", color=style.PALETTE["ours"])
        axis.set_xticks(x)
        axis.set_xticklabels(["legitimate", "phishing"])
        axis.set_ylabel("rows")
        axis.set_title("(a) class balance")
        axis.legend(loc="lower right")
        removed = int(payload.get("duplicates_removed", 0))
        if removed:
            axis.text(
                0.5,
                0.97,
                f"{removed:,} duplicate rows removed",
                transform=axis.transAxes,
                ha="center",
                va="top",
                fontsize=6.0,
                color="#B00020",
            )

        # Panel B: distribution of per-column missingness.
        axis = axes[1]
        rates = [float(v) for v in payload.get("missing_rates", {}).values()]
        if rates:
            axis.hist(rates, bins=24, color=style.PALETTE["accent"], edgecolor="white", linewidth=0.4)
            axis.axvline(
                float(payload.get("missing_indicator_threshold", 0.2)),
                color=style.PALETTE["prior"],
                linestyle="--",
                linewidth=1.0,
                label="indicator threshold",
            )
            axis.legend(loc="upper right")
        axis.set_xlabel("fraction of rows missing")
        axis.set_ylabel("features")
        axis.set_title("(b) missingness")

        # Panel C: feature counts per acquisition tier.
        axis = axes[2]
        counts = payload.get("tier_counts", {})
        labels = payload.get("tier_labels", {})
        tiers = sorted(int(t) for t in counts)
        values = [int(counts[str(t)] if str(t) in counts else counts[t]) for t in tiers]
        colors = [style.TIER_COLORS.get(t, style.PALETTE["neutral"]) for t in tiers]
        bars = axis.bar([str(t) for t in tiers], values, color=colors)
        for bar, value in zip(bars, values):
            style.annotate_value(axis, bar.get_x() + bar.get_width() / 2, value, str(value))
        axis.set_xticklabels(
            [style.shorten(str(labels.get(str(t), labels.get(t, f"T{t}"))), 14) for t in tiers],
            rotation=12,
            ha="right",
        )
        axis.set_ylabel("features")
        axis.set_title("(c) acquisition tiers")
        style.zoomed_ylim(axis, values + [0], pad=0.2, floor=0.0)

    return str(path)


# ------------------------------------------------------------------ figure 02
def fig02_client_partition(results: Dict[str, Dict]) -> Optional[str]:
    """Shard sizes and per-client positive rates under the default partition."""
    payload = results.get("dataset")
    if not payload or "partition" not in payload:
        return None
    partition = payload["partition"]
    sizes = [int(v) for v in partition.get("sizes", [])]
    rates = [float(v) for v in partition.get("positive_rates", [])]
    if not sizes:
        return None

    path = figure_path("fig02_client_partition")
    with style.figure_context(path, width=style.SINGLE_COLUMN_WIDTH, height=2.4) as (figure, axis):
        x = np.arange(len(sizes))
        axis.bar(x, sizes, color=style.PALETTE["ours"], alpha=0.85, label="rows held")
        axis.set_xlabel("client")
        axis.set_ylabel("training rows")
        axis.set_xticks(x)
        axis.set_xticklabels([f"C{i}" for i in x])

        if rates:
            twin = axis.twinx()
            twin.plot(
                x,
                rates,
                color=style.PALETTE["prior"],
                marker="o",
                linestyle="--",
                label="positive rate",
            )
            twin.set_ylabel("phishing fraction")
            twin.set_ylim(0, 1)
            twin.grid(False)
            handles = [
                figure.axes[0].patches[0],
                twin.lines[0],
            ]
            axis.legend(handles, ["rows held", "positive rate"], loc="lower right")

        scheme = partition.get("scheme", "")
        tv = partition.get("label_tv_distance")
        subtitle = f"{scheme} partition"
        if tv is not None:
            subtitle += f", label TV distance {float(tv):.3f}"
        axis.set_title(subtitle)

    return str(path)


# ------------------------------------------------------------------ figure 03
def fig03_main_comparison(results: Dict[str, Dict]) -> Optional[str]:
    """Headline accuracy and ROC-AUC with standard-deviation error bars."""
    payload = results.get("exp01_main")
    if not payload:
        return None
    rows = payload.get("aggregated", [])
    if not rows:
        return None

    rows = sorted(rows, key=lambda r: float(r.get("accuracy_mean", 0.0)))
    labels = [style.shorten(str(r["model"]), 30) for r in rows]
    accuracy = [float(r.get("accuracy_mean", 0.0)) for r in rows]
    accuracy_err = [float(r.get("accuracy_std", 0.0)) for r in rows]
    auc = [float(r.get("roc_auc_mean", 0.0)) for r in rows]
    auc_err = [float(r.get("roc_auc_std", 0.0)) for r in rows]
    colors = [_bar_color(r["model"]) for r in rows]

    path = figure_path("fig03_main_comparison")
    height = max(2.4, 0.24 * len(rows) + 0.9)
    with style.figure_context(
        path, width=style.DOUBLE_COLUMN_WIDTH, height=height, ncols=2, sharey=True
    ) as (figure, axes):
        y = np.arange(len(rows))

        axis = axes[0]
        axis.barh(y, accuracy, xerr=accuracy_err, color=colors, alpha=0.9, error_kw={"elinewidth": 0.8})
        axis.set_yticks(y)
        axis.set_yticklabels(labels)
        axis.set_xlabel("accuracy")
        axis.set_title("(a) accuracy")
        low = min(a - e for a, e in zip(accuracy, accuracy_err))
        axis.set_xlim(max(0.0, low - 0.02), 1.0)
        for index, (value, error) in enumerate(zip(accuracy, accuracy_err)):
            axis.text(
                value + error + 0.002,
                index,
                f"{value:.4f}",
                va="center",
                fontsize=6.0,
                color="#333333",
            )

        axis = axes[1]
        axis.barh(y, auc, xerr=auc_err, color=colors, alpha=0.9, error_kw={"elinewidth": 0.8})
        axis.set_xlabel("ROC-AUC")
        axis.set_title("(b) ROC-AUC")
        low = min(a - e for a, e in zip(auc, auc_err))
        axis.set_xlim(max(0.0, low - 0.01), 1.001)

        for axis in axes:
            axis.grid(axis="y", visible=False)

    return str(path)


# ------------------------------------------------------------------ figure 04
def fig04_confusion_matrices(results: Dict[str, Dict]) -> Optional[str]:
    """Confusion matrices for the most informative model comparisons."""
    payload = results.get("exp01_main")
    if not payload:
        return None
    matrices = payload.get("confusion_matrices", {})
    if not matrices:
        return None

    preferred = [
        OURS,
        "Centralized HistGBDT (upper reference)",
        "Model-averaging FL (prior work)",
        "Best single client (no collaboration)",
    ]
    selected = [name for name in preferred if name in matrices]
    for name in matrices:
        if len(selected) >= 4:
            break
        if name not in selected:
            selected.append(name)
    if not selected:
        return None

    path = figure_path("fig04_confusion_matrices")
    ncols = len(selected)
    with style.figure_context(
        path, width=style.DOUBLE_COLUMN_WIDTH, height=2.1, ncols=ncols
    ) as (figure, axes):
        axes_list = np.atleast_1d(axes).ravel()
        for axis, name in zip(axes_list, selected):
            cell = matrices[name]
            if isinstance(cell, dict):
                tn, fp, fn, tp = (cell["tn"], cell["fp"], cell["fn"], cell["tp"])
            else:
                tn, fp, fn, tp = list(cell)[:4]
            matrix = np.array(
                [[int(tn), int(fp)], [int(fn), int(tp)]],
                dtype=np.int64,
            )
            normalised = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
            axis.imshow(normalised, cmap="Blues", vmin=0.0, vmax=1.0)
            for i in range(2):
                for j in range(2):
                    axis.text(
                        j,
                        i,
                        f"{matrix[i, j]:,}\n{100.0 * normalised[i, j]:.1f}%",
                        ha="center",
                        va="center",
                        fontsize=6.5,
                        color="white" if normalised[i, j] > 0.55 else "#222222",
                    )
            axis.set_xticks([0, 1])
            axis.set_yticks([0, 1])
            axis.set_xticklabels(["pred. legit", "pred. phish"], fontsize=6.0)
            axis.set_yticklabels(["legit", "phish"], fontsize=6.0, rotation=90, va="center")
            axis.set_title(style.shorten(name, 24), fontsize=7.0)
            axis.grid(False)

    return str(path)


# ------------------------------------------------------------------ figure 05
def fig05_roc_pr_curves(results: Dict[str, Dict]) -> Optional[str]:
    """ROC and precision-recall curves, with a log-scaled low-FPR inset region."""
    payload = results.get("exp01_main")
    if not payload:
        return None
    curves = payload.get("curves", {})
    if not curves:
        return None

    path = figure_path("fig05_roc_pr_curves")
    with style.figure_context(
        path, width=style.DOUBLE_COLUMN_WIDTH, height=2.5, ncols=3
    ) as (figure, axes):
        for index, (name, curve) in enumerate(curves.items()):
            options = style.series_style(index)
            options["marker"] = None
            if _is_ours(name):
                options["color"] = style.PALETTE["ours"]
                options["linewidth"] = 1.9

            fpr = np.asarray(curve.get("fpr", []), dtype=float)
            tpr = np.asarray(curve.get("tpr", []), dtype=float)
            if fpr.size:
                axes[0].plot(fpr, tpr, label=style.shorten(name, 26), **options)
                axes[2].plot(np.maximum(fpr, 1e-5), tpr, **options)

            recall = np.asarray(curve.get("recall", []), dtype=float)
            precision = np.asarray(curve.get("precision", []), dtype=float)
            if recall.size:
                axes[1].plot(recall, precision, **options)

        axes[0].plot([0, 1], [0, 1], color=style.PALETTE["muted"], linestyle=":", linewidth=0.8)
        axes[0].set_xlabel("false positive rate")
        axes[0].set_ylabel("true positive rate")
        axes[0].set_title("(a) ROC")

        axes[1].set_xlabel("recall")
        axes[1].set_ylabel("precision")
        axes[1].set_title("(b) precision-recall")

        axes[2].set_xscale("log")
        axes[2].set_xlim(1e-4, 1e-1)
        axes[2].set_xlabel("false positive rate (log)")
        axes[2].set_ylabel("true positive rate")
        axes[2].set_title("(c) low-FPR region")
        axes[2].axvline(0.01, color=style.PALETTE["prior"], linestyle="--", linewidth=0.9)

        style.legend_below(figure, axes[0], ncol=min(4, len(curves)), y=-0.06)

    return str(path)


# ------------------------------------------------------------------ figure 06
def fig06_convergence(results: Dict[str, Dict]) -> Optional[str]:
    """Loss trajectory, held-out accuracy and cumulative bytes against rounds."""
    payload = results.get("exp06_convergence")
    if not payload:
        return None
    history = payload.get("history", [])
    staged = payload.get("staged_test_metrics", [])
    if not history:
        return None

    rounds = [int(h["round"]) for h in history]
    train_loss = [float(h.get("train_logloss", np.nan)) for h in history]
    valid_loss = [float(h.get("valid_logloss", np.nan)) for h in history]
    cumulative = [float(h.get("cumulative_mb", np.nan)) for h in history]

    path = figure_path("fig06_convergence")
    with style.figure_context(
        path, width=style.DOUBLE_COLUMN_WIDTH, height=2.3, ncols=3
    ) as (figure, axes):
        axis = axes[0]
        axis.plot(rounds, train_loss, color=style.PALETTE["ours"], label="train")
        if np.isfinite(valid_loss).any():
            axis.plot(
                rounds, valid_loss, color=style.PALETTE["prior"], linestyle="--", label="validation"
            )
        axis.set_xlabel("boosting round")
        axis.set_ylabel("log loss")
        axis.set_title("(a) convergence")
        axis.legend(loc="upper right")

        axis = axes[1]
        if staged:
            axis.plot(
                [int(s["round"]) for s in staged],
                [float(s["test_accuracy"]) for s in staged],
                color=style.PALETTE["centralized"],
                marker="o",
                markersize=2.5,
            )
            style.zoomed_ylim(axis, [float(s["test_accuracy"]) for s in staged])
        axis.set_xlabel("boosting round")
        axis.set_ylabel("held-out accuracy")
        axis.set_title("(b) test accuracy")

        axis = axes[2]
        axis.plot(rounds, cumulative, color=style.PALETTE["accent"])
        axis.set_xlabel("boosting round")
        axis.set_ylabel("cumulative MB")
        axis.set_title("(c) communication")

    return str(path)


# ------------------------------------------------------------------ figure 07
def fig07_noniid_degradation(results: Dict[str, Dict]) -> Optional[str]:
    """Accuracy against Dirichlet concentration, our protocol versus averaging."""
    payload = results.get("exp02_noniid")
    if not payload:
        return None
    rows = payload.get("dirichlet_sweep", [])
    if not rows:
        return None

    protocols: List[str] = []
    for row in rows:
        if row["protocol"] not in protocols:
            protocols.append(str(row["protocol"]))

    path = figure_path("fig07_noniid_degradation")
    with style.figure_context(
        path, width=style.DOUBLE_COLUMN_WIDTH, height=2.3, ncols=3
    ) as (figure, axes):
        for index, protocol in enumerate(protocols):
            subset = [r for r in rows if r["protocol"] == protocol]
            by_alpha: Dict[float, List[float]] = {}
            tv_by_alpha: Dict[float, List[float]] = {}
            for row in subset:
                by_alpha.setdefault(float(row["alpha"]), []).append(float(row["accuracy"]))
                tv_by_alpha.setdefault(float(row["alpha"]), []).append(
                    float(row.get("label_tv_distance", 0.0))
                )
            alphas = sorted(by_alpha)
            means = [float(np.mean(by_alpha[a])) for a in alphas]
            stds = [float(np.std(by_alpha[a], ddof=1)) if len(by_alpha[a]) > 1 else 0.0 for a in alphas]

            options = style.series_style(index)
            if _is_ours(protocol):
                options["color"] = style.PALETTE["ours"]
            elif "averaging" in protocol.lower():
                options["color"] = style.PALETTE["prior"]

            axes[0].errorbar(alphas, means, yerr=stds, label=style.shorten(protocol, 26), **options)

            tv = [float(np.mean(tv_by_alpha[a])) for a in alphas]
            axes[1].plot(tv, means, **options)

            drop = [100.0 * (means[-1] - m) for m in means]
            axes[2].plot(alphas, drop, **options)

        axes[0].set_xscale("log")
        axes[0].set_xlabel(r"Dirichlet $\alpha$ (lower is more skewed)")
        axes[0].set_ylabel("accuracy")
        axes[0].set_title("(a) accuracy vs. skew")

        axes[1].set_xlabel("label TV distance")
        axes[1].set_ylabel("accuracy")
        axes[1].set_title("(b) accuracy vs. heterogeneity")

        axes[2].set_xscale("log")
        axes[2].set_xlabel(r"Dirichlet $\alpha$")
        axes[2].set_ylabel("accuracy lost (pp)")
        axes[2].set_title("(c) degradation")
        axes[2].axhline(0.0, color=style.PALETTE["muted"], linewidth=0.7)

        style.legend_below(figure, axes[0], ncol=2, y=-0.06)

    return str(path)


# ------------------------------------------------------------------ figure 08
def fig08_cost_tier_pareto(results: Dict[str, Dict]) -> Optional[str]:
    """Accuracy against feature-acquisition latency, annotated by tier."""
    payload = results.get("exp03_cost_tiers")
    if not payload:
        return None
    tiers = payload.get("tiers", [])
    if not tiers:
        return None

    path = figure_path("fig08_cost_tier_pareto")
    with style.figure_context(
        path, width=style.DOUBLE_COLUMN_WIDTH, height=2.4, ncols=2
    ) as (figure, axes):
        axis = axes[0]
        for row in tiers:
            tier = int(row["tier"])
            latency = max(float(row["total_latency_ms"]), 1e-3)
            accuracy = float(row["accuracy_mean"])
            axis.scatter(
                latency,
                accuracy,
                s=70,
                color=style.TIER_COLORS.get(tier, style.PALETTE["neutral"]),
                edgecolor="white",
                linewidth=0.8,
                zorder=3,
                marker="o" if row.get("deployable_in_browser") else "s",
            )
            axis.annotate(
                f"T{tier}: {style.shorten(str(row['tier_label']), 18)}\n"
                f"{int(row['n_features'])} feat., {accuracy:.4f}",
                xy=(latency, accuracy),
                xytext=(6, -2),
                textcoords="offset points",
                fontsize=6.0,
                va="top",
            )
        latencies = [max(float(r["total_latency_ms"]), 1e-3) for r in tiers]
        accuracies = [float(r["accuracy_mean"]) for r in tiers]
        order = np.argsort(latencies)
        axis.plot(
            np.array(latencies)[order],
            np.array(accuracies)[order],
            color=style.PALETTE["neutral"],
            linestyle="--",
            linewidth=0.9,
            zorder=2,
        )
        axis.set_xscale("log")
        axis.set_xlabel("end-to-end latency per URL (ms, log)")
        axis.set_ylabel("accuracy")
        axis.set_title("(a) accuracy/latency frontier")
        style.zoomed_ylim(axis, accuracies, pad=0.35)
        axis.text(
            0.02,
            0.04,
            "circle = runs in browser\nsquare = needs network calls",
            transform=axis.transAxes,
            fontsize=6.0,
            va="bottom",
            color="#444444",
        )

        axis = axes[1]
        x = np.arange(len(tiers))
        width = 0.38
        recall = [float(r.get("recall_at_1pct_fpr_mean", 0.0)) for r in tiers]
        auc = [float(r.get("roc_auc_mean", 0.0)) for r in tiers]
        axis.bar(x - width / 2, auc, width, label="ROC-AUC", color=style.PALETTE["ours"])
        axis.bar(
            x + width / 2,
            recall,
            width,
            label="recall at 1% FPR",
            color=style.PALETTE["accent"],
        )
        axis.set_xticks(x)
        axis.set_xticklabels([f"T{int(r['tier'])}" for r in tiers])
        axis.set_ylabel("score")
        axis.set_title("(b) detection quality by tier")
        axis.legend(loc="lower right")
        style.zoomed_ylim(axis, auc + recall, pad=0.25)

    return str(path)


# ------------------------------------------------------------------ figure 09
def _eps(row: Dict) -> float:
    """Epsilon for a privacy row, treating a stored null as infinity.

    ``save_json`` serialises non-finite floats as ``null`` so the JSON stays
    strictly valid, which means the no-noise arm round-trips as ``None``
    rather than ``inf``. Reading it back with a bare ``float()`` raises
    ``TypeError``, so every consumer has to go through this helper.
    """
    value = row.get("epsilon")
    if value is None:
        return float("inf")
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("inf")


def fig09_privacy_utility(results: Dict[str, Dict]) -> Optional[str]:
    """Accuracy against epsilon, and membership-inference attack strength."""
    payload = results.get("exp04_privacy")
    if not payload:
        return None

    path = figure_path("fig09_privacy_utility")
    with style.figure_context(
        path, width=style.DOUBLE_COLUMN_WIDTH, height=2.4, ncols=2
    ) as (figure, axes):
        axis = axes[0]
        rows = [r for r in payload.get("privacy_utility", []) if np.isfinite(_eps(r))]
        rows.sort(key=_eps)
        if rows:
            epsilons = [_eps(r) for r in rows]
            accuracy = [_num(r.get("accuracy")) for r in rows]
            axis.plot(epsilons, accuracy, color=style.PALETTE["ours"], marker="o", label="accuracy")
            axis.plot(
                epsilons,
                [_num(r.get("roc_auc")) for r in rows],
                color=style.PALETTE["centralized"],
                marker="s",
                linestyle="--",
                label="ROC-AUC",
            )
            axis.set_xscale("log")
            axis.set_xlabel(r"privacy budget $\varepsilon$ (log, $\delta=10^{-5}$)")
            axis.set_ylabel("score")
            axis.legend(loc="lower right")

            nondp = next(
                (r for r in payload.get("privacy_utility", []) if not np.isfinite(_eps(r))),
                None,
            )
            if nondp is not None:
                axis.axhline(
                    _num(nondp.get("accuracy")),
                    color=style.PALETTE["muted"],
                    linestyle=":",
                    linewidth=1.0,
                )
                axis.text(
                    epsilons[0],
                    _num(nondp.get("accuracy")),
                    "no noise",
                    fontsize=6.0,
                    va="bottom",
                    color="#555555",
                )
        axis.set_title("(a) privacy/utility frontier")

        axis = axes[1]
        attacks = payload.get("membership_inference", [])
        if attacks:
            labels = [style.shorten(str(a["protocol"]), 26) for a in attacks]
            values = [_num(a.get("loss_attack_auc"), 0.5) for a in attacks]
            colors = [_bar_color(a["protocol"]) for a in attacks]
            y = np.arange(len(labels))
            axis.barh(y, values, color=colors, alpha=0.9)
            axis.axvline(0.5, color=style.PALETTE["neutral"], linestyle="--", linewidth=1.0)
            axis.text(
                0.5,
                len(labels) - 0.4,
                " random guessing",
                fontsize=6.0,
                va="center",
                color="#444444",
            )
            axis.set_yticks(y)
            axis.set_yticklabels(labels)
            axis.set_xlabel("membership inference attack AUC")
            axis.set_xlim(0.45, max(0.62, max(values) + 0.03))
            axis.grid(axis="y", visible=False)
            for index, value in enumerate(values):
                axis.text(value + 0.002, index, f"{value:.3f}", va="center", fontsize=6.0)
        axis.set_title("(b) measured leakage")

    return str(path)


# ------------------------------------------------------------------ figure 10
def fig10_communication_pareto(results: Dict[str, Dict]) -> Optional[str]:
    """Accuracy against total bytes transmitted, across configurations."""
    payload = results.get("exp06_convergence")
    if not payload:
        return None
    frontier = payload.get("communication_frontier", [])
    if not frontier:
        return None

    ours = [f for f in frontier if f.get("protocol") == OURS]
    prior = [f for f in frontier if f.get("protocol") != OURS]

    path = figure_path("fig10_communication_pareto")
    with style.figure_context(path, width=style.SINGLE_COLUMN_WIDTH, height=2.6) as (figure, axis):
        bit_groups: Dict[int, List[Dict]] = {}
        for point in ours:
            bit_groups.setdefault(int(point["quantize_bits"]), []).append(point)

        for index, bits in enumerate(sorted(bit_groups)):
            points = sorted(bit_groups[bits], key=lambda p: float(p["total_mb"]))
            options = style.series_style(index)
            axis.plot(
                [float(p["total_mb"]) for p in points],
                [float(p["accuracy"]) for p in points],
                label=f"{bits if bits else 64}-bit histograms",
                **options,
            )

        for point in prior:
            axis.scatter(
                float(point["total_mb"]),
                float(point["accuracy"]),
                s=90,
                marker="X",
                color=style.PALETTE["prior"],
                zorder=4,
                label="model averaging (prior work)",
            )

        savings = payload.get("communication_savings")
        if savings:
            axis.annotate(
                f"{float(savings['reduction_factor']):.1f}x less data",
                xy=(float(savings["our_mb"]), float(savings["our_accuracy"])),
                xytext=(14, -18),
                textcoords="offset points",
                fontsize=6.5,
                arrowprops={"arrowstyle": "->", "lw": 0.7, "color": "#444444"},
            )

        axis.set_xscale("log")
        axis.set_xlabel("total data transmitted (MB, log)")
        axis.set_ylabel("accuracy")
        axis.set_title("communication/accuracy frontier")
        handles, labels = axis.get_legend_handles_labels()
        unique: Dict[str, object] = {}
        for handle, label in zip(handles, labels):
            unique.setdefault(label, handle)
        axis.legend(list(unique.values()), list(unique), loc="lower right", fontsize=6.0)

    return str(path)


# ------------------------------------------------------------------ figure 11
def fig11_ablation(results: Dict[str, Dict]) -> Optional[str]:
    """Accuracy change relative to the complete method for every ablation arm."""
    payload = results.get("exp05_ablation")
    if not payload:
        return None
    rows = [r for r in payload.get("aggregated", []) if r.get("arm") != "full"]
    if not rows:
        return None

    rows.sort(key=lambda r: float(r.get("delta_vs_full_pp", 0.0)))
    labels = [style.shorten(str(r["arm"]).replace("_", " "), 24) for r in rows]
    deltas = [float(r.get("delta_vs_full_pp", 0.0)) for r in rows]
    errors = [100.0 * float(r.get("accuracy_std", 0.0)) for r in rows]
    colors = [
        style.PALETTE["prior"] if d < 0 else style.PALETTE["centralized"] for d in deltas
    ]
    # The duplicate-retention arm is an evaluation-integrity probe, not a design
    # choice, so it is coloured distinctly to prevent misreading it as a win.
    for index, row in enumerate(rows):
        if row["arm"] == "with_duplicates":
            colors[index] = style.PALETTE["accent"]

    path = figure_path("fig11_ablation")
    height = max(2.4, 0.24 * len(rows) + 1.0)
    with style.figure_context(
        path, width=style.DOUBLE_COLUMN_WIDTH, height=height, ncols=2
    ) as (figure, axes):
        y = np.arange(len(rows))
        axis = axes[0]
        axis.barh(y, deltas, xerr=errors, color=colors, alpha=0.9, error_kw={"elinewidth": 0.7})
        axis.axvline(0.0, color="#333333", linewidth=0.9)
        axis.set_yticks(y)
        axis.set_yticklabels(labels)
        axis.set_xlabel("accuracy change vs. complete method (pp)")
        axis.set_title("(a) contribution of each component")
        axis.grid(axis="y", visible=False)

        axis = axes[1]
        ratios = [float(r.get("communication_ratio_vs_full", 1.0)) for r in rows]
        axis.barh(y, ratios, color=style.PALETTE["baseline"], alpha=0.9)
        axis.axvline(1.0, color="#333333", linewidth=0.9)
        axis.set_yticks(y)
        axis.set_yticklabels([])
        axis.set_xlabel("communication relative to complete method")
        axis.set_title("(b) cost of each component")
        axis.grid(axis="y", visible=False)

    return str(path)


# ------------------------------------------------------------------ figure 12
def fig12_feature_importance(results: Dict[str, Dict]) -> Optional[str]:
    """Top features coloured by acquisition tier.

    Colouring by tier is the point of this figure: it shows at a glance that the
    highest-scoring features are the ones a browser cannot obtain.
    """
    payload = results.get("exp01_main")
    if not payload:
        return None
    importances = payload.get("feature_importance", [])
    if not importances:
        return None

    tier_payload = results.get("exp03_cost_tiers", {})
    assignment = tier_payload.get("feature_tier_assignment", {}) if tier_payload else {}

    top = importances[:20]
    names = [str(f["feature"]) for f in top]
    values = [
        _num(f.get("gain", f.get("importance", f.get("share")))) for f in top
    ]
    tiers = [int(assignment.get(name, 0)) for name in names]
    colors = [style.TIER_COLORS.get(t, style.PALETTE["neutral"]) for t in tiers]

    path = figure_path("fig12_feature_importance")
    height = max(2.6, 0.19 * len(top) + 1.0)
    with style.figure_context(path, width=style.SINGLE_COLUMN_WIDTH, height=height) as (figure, axis):
        y = np.arange(len(top))[::-1]
        axis.barh(y, values, color=colors, alpha=0.92)
        axis.set_yticks(y)
        axis.set_yticklabels([style.shorten(n, 24) for n in names], fontsize=6.0)
        axis.set_xlabel("total split gain")
        axis.set_title("feature importance by acquisition tier")
        axis.grid(axis="y", visible=False)

        from matplotlib.patches import Patch

        tier_labels = {0: "T0 lexical (in-browser)", 1: "T1 DNS/TLS", 2: "T2 WHOIS/HTTP"}
        present = sorted(set(tiers))
        axis.legend(
            handles=[
                Patch(facecolor=style.TIER_COLORS.get(t, style.PALETTE["neutral"]), label=tier_labels.get(t, f"T{t}"))
                for t in present
            ],
            loc="lower right",
            fontsize=6.0,
        )

    return str(path)


# ------------------------------------------------------------------ figure 13
def fig13_calibration_reliability(results: Dict[str, Dict]) -> Optional[str]:
    """Reliability diagram with expected calibration error."""
    payload = results.get("exp01_main")
    if not payload:
        return None
    reliability = payload.get("reliability", {})
    if not reliability:
        return None

    path = figure_path("fig13_calibration_reliability")
    with style.figure_context(
        path, width=style.DOUBLE_COLUMN_WIDTH, height=2.4, ncols=2
    ) as (figure, axes):
        axis = axes[0]
        axis.plot([0, 1], [0, 1], color=style.PALETTE["muted"], linestyle=":", linewidth=0.9)
        for index, (name, curve) in enumerate(reliability.items()):
            confidence = np.asarray(curve.get("confidence", []), dtype=float)
            accuracy = np.asarray(curve.get("accuracy", []), dtype=float)
            if confidence.size == 0:
                continue
            options = style.series_style(index)
            if _is_ours(name):
                options["color"] = style.PALETTE["ours"]
            axis.plot(confidence, accuracy, label=style.shorten(name, 24), **options)
        axis.set_xlabel("predicted probability")
        axis.set_ylabel("observed frequency")
        axis.set_title("(a) reliability diagram")
        axis.legend(loc="upper left", fontsize=6.0)

        axis = axes[1]
        rows = payload.get("aggregated", [])
        rows = sorted(rows, key=lambda r: float(r.get("ece_mean", 1.0)))[:8]
        if rows:
            labels = [style.shorten(str(r["model"]), 24) for r in rows]
            values = [float(r.get("ece_mean", 0.0)) for r in rows]
            colors = [_bar_color(r["model"]) for r in rows]
            y = np.arange(len(rows))[::-1]
            axis.barh(y, values, color=colors, alpha=0.9)
            axis.set_yticks(y)
            axis.set_yticklabels(labels, fontsize=6.0)
            axis.set_xlabel("expected calibration error (lower is better)")
            axis.grid(axis="y", visible=False)
        axis.set_title("(b) calibration error")

    return str(path)


# ------------------------------------------------------------------ figure 14
def fig14_conformal_operating(results: Dict[str, Dict]) -> Optional[str]:
    """Requested versus achieved false-positive rate, and the resulting recall."""
    payload = results.get("exp01_main")
    if not payload:
        return None
    sweep = payload.get("conformal_sweep", [])
    if not sweep:
        return None

    target = [float(s["target_fpr"]) for s in sweep]
    achieved = [float(s["achieved_fpr"]) for s in sweep]
    recall = [float(s.get("block_recall", s.get("recall", 0.0))) for s in sweep]

    path = figure_path("fig14_conformal_operating")
    with style.figure_context(
        path, width=style.DOUBLE_COLUMN_WIDTH, height=2.4, ncols=2
    ) as (figure, axes):
        axis = axes[0]
        axis.plot(target, achieved, color=style.PALETTE["ours"], marker="o", label="achieved")
        axis.plot(target, target, color=style.PALETTE["muted"], linestyle=":", label="requested")
        axis.fill_between(target, 0, target, color=style.PALETTE["centralized"], alpha=0.10)
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_xlabel("requested false positive rate")
        axis.set_ylabel("achieved false positive rate")
        axis.set_title("(a) guarantee holds below the line")
        axis.legend(loc="upper left", fontsize=6.0)

        axis = axes[1]
        axis.plot(target, recall, color=style.PALETTE["accent"], marker="s")
        axis.set_xscale("log")
        axis.set_xlabel("requested false positive rate")
        axis.set_ylabel("phishing recall at that budget")
        axis.set_title("(b) recall available at each budget")
        for x, y in zip(target, recall):
            style.annotate_value(axis, x, y, f"{y:.3f}")

    return str(path)


# ------------------------------------------------------------------ figure 15
def fig15_efficiency(results: Dict[str, Dict]) -> Optional[str]:
    """Training time, inference latency and model footprint."""
    payload = results.get("exp07_efficiency")
    if not payload:
        return None
    training = payload.get("training_cost", [])
    inference = payload.get("inference_cost", [])
    if not training:
        return None

    path = figure_path("fig15_efficiency")
    with style.figure_context(
        path, width=style.DOUBLE_COLUMN_WIDTH, height=2.5, ncols=3
    ) as (figure, axes):
        rows = sorted(training, key=lambda r: _num(r.get("fit_seconds")))
        labels = [style.shorten(str(r["model"]), 22) for r in rows]
        colors = [_bar_color(r["model"]) for r in rows]
        y = np.arange(len(rows))[::-1]

        axis = axes[0]
        axis.barh(y, [_num(r.get("fit_seconds")) for r in rows], color=colors, alpha=0.9)
        axis.set_yticks(y)
        axis.set_yticklabels(labels, fontsize=6.0)
        axis.set_xlabel("training time (s)")
        axis.set_title("(a) training cost")
        axis.grid(axis="y", visible=False)

        axis = axes[1]
        if inference:
            key = next(
                (k for k in ("us_per_row_batch_1024", "us_per_row_batch_32", "us_per_row_batch_1")
                 if any(r.get(k) is not None for r in inference)),
                None,
            )
            if key:
                subset = [r for r in inference if r.get(key) is not None]
                subset.sort(key=lambda r: _num(r.get(key)))
                y2 = np.arange(len(subset))[::-1]
                axis.barh(
                    y2,
                    [_num(r.get(key)) for r in subset],
                    color=[_bar_color(r["model"]) for r in subset],
                    alpha=0.9,
                )
                axis.set_yticks(y2)
                axis.set_yticklabels([style.shorten(str(r["model"]), 22) for r in subset], fontsize=6.0)
                axis.set_xscale("log")
                axis.set_xlabel("inference (microseconds per URL, log)")
        axis.set_title("(b) inference cost")
        axis.grid(axis="y", visible=False)

        axis = axes[2]
        sized = [
            r
            for r in training
            if np.isfinite(_num(r.get("model_size_kb"), float("nan")))
        ]
        if sized:
            sized.sort(key=lambda r: _num(r.get("model_size_kb")))
            y3 = np.arange(len(sized))[::-1]
            axis.barh(
                y3,
                [_num(r.get("model_size_kb")) for r in sized],
                color=[_bar_color(r["model"]) for r in sized],
                alpha=0.9,
            )
            axis.set_yticks(y3)
            axis.set_yticklabels([style.shorten(str(r["model"]), 22) for r in sized], fontsize=6.0)
            axis.set_xlabel("model size (KB)")
        axis.set_title("(c) footprint")
        axis.grid(axis="y", visible=False)

    return str(path)


# ------------------------------------------------------------------ figure 16
def fig16_scalability(results: Dict[str, Dict]) -> Optional[str]:
    """Behaviour as clients and data volume grow."""
    payload = results.get("exp07_efficiency")
    if not payload:
        return None
    clients = payload.get("client_scaling", [])
    data_scaling = payload.get("data_scaling", [])
    if not clients and not data_scaling:
        return None

    path = figure_path("fig16_scalability")
    with style.figure_context(
        path, width=style.DOUBLE_COLUMN_WIDTH, height=2.3, ncols=3
    ) as (figure, axes):
        axis = axes[0]
        if clients:
            counts = [int(r["n_clients"]) for r in clients]
            axis.plot(
                counts,
                [float(r["communication_mb"]) for r in clients],
                color=style.PALETTE["ours"],
                marker="o",
                label="total",
            )
            axis.plot(
                counts,
                [float(r["uplink_mb_per_client"]) for r in clients],
                color=style.PALETTE["accent"],
                marker="s",
                linestyle="--",
                label="per client",
            )
            axis.legend(loc="upper left", fontsize=6.0)
        axis.set_xlabel("clients")
        axis.set_ylabel("communication (MB)")
        axis.set_title("(a) communication scaling")

        axis = axes[1]
        if clients:
            axis.plot(
                [int(r["n_clients"]) for r in clients],
                [float(r["model_size_kb"]) for r in clients],
                color=style.PALETTE["ours"],
                marker="o",
                label="ours (one global model)",
            )
            reference = float(clients[0]["model_size_kb"])
            axis.plot(
                [int(r["n_clients"]) for r in clients],
                [reference * int(r["n_clients"]) for r in clients],
                color=style.PALETTE["prior"],
                marker="X",
                linestyle="--",
                label="averaging (one per client)",
            )
            axis.set_yscale("log")
            axis.legend(loc="upper left", fontsize=6.0)
        axis.set_xlabel("clients")
        axis.set_ylabel("model size (KB, log)")
        axis.set_title("(b) footprint scaling")

        axis = axes[2]
        if data_scaling:
            axis.plot(
                [int(r["n_rows"]) for r in data_scaling],
                [float(r["test_accuracy"]) for r in data_scaling],
                color=style.PALETTE["centralized"],
                marker="o",
            )
            style.zoomed_ylim(axis, [float(r["test_accuracy"]) for r in data_scaling])
        axis.set_xlabel("training rows")
        axis.set_ylabel("held-out accuracy")
        axis.set_title("(c) data scaling")

    return str(path)


# ------------------------------------------------------------------- registry
BUILDERS: List[Tuple[str, Callable[[Dict[str, Dict]], Optional[str]]]] = [
    ("fig01_dataset_overview", fig01_dataset_overview),
    ("fig02_client_partition", fig02_client_partition),
    ("fig03_main_comparison", fig03_main_comparison),
    ("fig04_confusion_matrices", fig04_confusion_matrices),
    ("fig05_roc_pr_curves", fig05_roc_pr_curves),
    ("fig06_convergence", fig06_convergence),
    ("fig07_noniid_degradation", fig07_noniid_degradation),
    ("fig08_cost_tier_pareto", fig08_cost_tier_pareto),
    ("fig09_privacy_utility", fig09_privacy_utility),
    ("fig10_communication_pareto", fig10_communication_pareto),
    ("fig11_ablation", fig11_ablation),
    ("fig12_feature_importance", fig12_feature_importance),
    ("fig13_calibration_reliability", fig13_calibration_reliability),
    ("fig14_conformal_operating", fig14_conformal_operating),
    ("fig15_efficiency", fig15_efficiency),
    ("fig16_scalability", fig16_scalability),
]

RESULT_FILES = [
    "dataset",
    "exp01_main",
    "exp02_noniid",
    "exp03_cost_tiers",
    "exp04_privacy",
    "exp05_ablation",
    "exp06_convergence",
    "exp07_efficiency",
]


def generate_all(dpi: int = 320, also_pdf: bool = True) -> Dict[str, object]:
    """Build every figure whose inputs exist.

    Returns a summary rather than raising, so a partial experiment run still
    produces the figures it can support.
    """
    if not style.AVAILABLE:
        LOGGER.warning("matplotlib unavailable; skipping all figures")
        return {"generated": [], "skipped": [name for name, _ in BUILDERS], "available": False}

    style.apply_style(dpi=dpi)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    results: Dict[str, Dict] = {}
    for name in RESULT_FILES:
        payload = _load(name)
        if payload is not None:
            results[name] = payload

    generated: List[str] = []
    skipped: List[str] = []
    failed: List[Dict[str, str]] = []

    for name, builder in BUILDERS:
        try:
            path = builder(results)
        except Exception as error:  # pragma: no cover - defensive
            LOGGER.warning("figure %s failed: %s", name, error)
            failed.append({"figure": name, "error": str(error)})
            continue
        if path:
            generated.append(name)
            LOGGER.info("figure %s written", name)
        else:
            skipped.append(name)

    LOGGER.info(
        "figures: %d generated, %d skipped, %d failed", len(generated), len(skipped), len(failed)
    )
    return {
        "generated": generated,
        "skipped": skipped,
        "failed": failed,
        "available": True,
        "directory": str(FIGURE_DIR),
    }


__all__ = ["BUILDERS", "RESULT_FILES", "generate_all"]
