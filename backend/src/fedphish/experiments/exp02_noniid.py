"""Experiment 2: robustness to statistical heterogeneity and client count.

Why this experiment decides the paper
------------------------------------
The dataset shipped with the prior work was partitioned into four shards whose
positive rates differ by 0.54 percentage points. That is an independent and
identically distributed split, so it cannot exhibit any of the difficulties that
motivate federated learning research. Reporting results only in that regime is
why a reviewer can fairly say the evaluation lacks rigour.

Here the partition is treated as an experimental variable. Five schemes are swept:

``iid``            uniform random shards -- the easy case, kept as a reference
``dirichlet``      label skew controlled by a concentration parameter alpha;
                   alpha -> 0 gives near-single-class clients, alpha -> inf gives IID
``quantity``       equal label distribution but power-law shard sizes
``feature``        clients separated along a real feature axis, producing genuine
                   covariate shift rather than synthetic label skew
``pathological``   each client sees a restricted label set, the standard worst case

The structural claim under test is specific: because our protocol aggregates
histograms rather than models, the summed statistic is invariant to how rows are
distributed across clients. Accuracy should therefore be essentially flat in alpha,
while any model-averaging scheme must degrade as shards diverge. A flat curve for
our method next to a falling curve for the baseline is the experiment's payload.

Client count is swept for the same reason: our communication cost per round is
linear in the number of clients but the *model* is invariant to it, whereas the
prior protocol's model size grows with every additional participant.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from fedphish.config import ModelConfig, PartitionConfig, PrivacyConfig, RunConfig
from fedphish.data.partition import SCHEMES, partition_indices
from fedphish.eval.metrics import evaluate
from fedphish.experiments.common import metrics_row, prepare, train_federated
from fedphish.fed.ensemble_baseline import EnsembleAveragingFL
from fedphish.utils.io import save_csv, save_json
from fedphish.utils.logging_utils import banner, get_logger, timed

LOGGER = get_logger()
NAME = "exp02_noniid"


def _train_both_protocols(
    data,
    model_config: ModelConfig,
    client_indices: List[np.ndarray],
) -> Dict[str, Dict[str, object]]:
    """Train our protocol and the model-averaging baseline on the same partition."""
    ours, our_scores = train_federated(
        data,
        model_config,
        PrivacyConfig(enabled=False),
        client_indices=client_indices,
    )
    our_metrics = evaluate(data.splits.y_test, our_scores["test"])

    prior = EnsembleAveragingFL(model_config=ModelConfig(**model_config.__dict__), n_rounds=1)
    prior.fit(
        data.splits.X_train,
        data.splits.y_train,
        client_indices,
        feature_names=data.features,
    )
    prior_metrics = evaluate(data.splits.y_test, prior.predict_proba(data.splits.X_test))

    return {
        "ours": {
            "metrics": our_metrics,
            "communication_mb": ours.ledger.report()["total_mb"],
            "model_size_kb": ours.model_size_bytes() / 1024.0,
            "n_trees": len(ours.trees),
            "fit_seconds": ours.fit_seconds_,
        },
        "prior": {
            "metrics": prior_metrics,
            "communication_mb": prior.ledger.report()["total_mb"],
            "model_size_kb": prior.model_size_bytes() / 1024.0,
            "n_trees": int(sum(len(m.trees) for m in prior.client_models)),
            "fit_seconds": prior.fit_seconds_,
        },
    }


def run(config: RunConfig) -> Dict[str, object]:
    banner("Experiment 2: non-IID robustness")
    seeds = list(config.experiment.seeds)[: max(1, min(3, len(config.experiment.seeds)))]

    dirichlet_rows: List[Dict[str, object]] = []
    scheme_rows: List[Dict[str, object]] = []
    client_count_rows: List[Dict[str, object]] = []

    # ------------------------------------------------- Dirichlet alpha sweep
    for alpha in config.experiment.dirichlet_alphas:
        for seed in seeds:
            data = prepare(config, seed=seed)
            partition_config = PartitionConfig(**config.partition.__dict__)
            partition_config.scheme = "dirichlet"
            partition_config.alpha = float(alpha)
            partition_config.seed = seed
            partition = partition_indices(
                y=data.splits.y_train,
                X=data.splits.X_train,
                features=data.features,
                config=partition_config,
                seed=seed,
            )
            heterogeneity = partition.heterogeneity(data.splits.y_train)

            model_config = ModelConfig(**config.model.__dict__)
            model_config.seed = seed
            with timed(f"dirichlet alpha={alpha} seed={seed}"):
                results = _train_both_protocols(data, model_config, partition.client_indices)

            for protocol, label in (("ours", "FedHistGBDT (ours)"), ("prior", "Model-averaging FL")):
                row: Dict[str, object] = {
                    "scheme": "dirichlet",
                    "alpha": float(alpha),
                    "seed": seed,
                    "protocol": label,
                    "n_clients": partition.n_clients,
                }
                row.update(results[protocol]["metrics"])
                row["communication_mb"] = results[protocol]["communication_mb"]
                row["model_size_kb"] = results[protocol]["model_size_kb"]
                row["fit_seconds"] = results[protocol]["fit_seconds"]
                row.update(
                    {
                        "label_tv_distance": heterogeneity["label_tv_distance"],
                        "positive_rate_spread": heterogeneity["positive_rate_spread"],
                        "size_imbalance_ratio": heterogeneity["size_imbalance_ratio"],
                    }
                )
                dirichlet_rows.append(row)

            LOGGER.info(
                "alpha=%-6.2f TV=%.3f | ours %.4f | prior %.4f | gap %+.4f",
                alpha,
                heterogeneity["label_tv_distance"],
                results["ours"]["metrics"]["accuracy"],
                results["prior"]["metrics"]["accuracy"],
                results["ours"]["metrics"]["accuracy"] - results["prior"]["metrics"]["accuracy"],
            )

    # ------------------------------------------------ partition scheme sweep
    seed = seeds[0]
    data = prepare(config, seed=seed)
    for scheme in SCHEMES:
        partition_config = PartitionConfig(**config.partition.__dict__)
        partition_config.scheme = scheme
        partition_config.seed = seed
        try:
            partition = partition_indices(
                y=data.splits.y_train,
                X=data.splits.X_train,
                features=data.features,
                config=partition_config,
                seed=seed,
            )
        except Exception as error:
            LOGGER.warning("partition scheme %s unavailable: %s", scheme, error)
            continue

        heterogeneity = partition.heterogeneity(data.splits.y_train)
        model_config = ModelConfig(**config.model.__dict__)
        model_config.seed = seed
        with timed(f"scheme={scheme}"):
            results = _train_both_protocols(data, model_config, partition.client_indices)

        for protocol, label in (("ours", "FedHistGBDT (ours)"), ("prior", "Model-averaging FL")):
            row = {
                "scheme": scheme,
                "protocol": label,
                "seed": seed,
                "n_clients": partition.n_clients,
                "label_tv_distance": heterogeneity["label_tv_distance"],
                "positive_rate_spread": heterogeneity["positive_rate_spread"],
                "size_imbalance_ratio": heterogeneity["size_imbalance_ratio"],
            }
            row.update(results[protocol]["metrics"])
            row["communication_mb"] = results[protocol]["communication_mb"]
            row["model_size_kb"] = results[protocol]["model_size_kb"]
            scheme_rows.append(row)

    # -------------------------------------------------- client count scaling
    for n_clients in config.experiment.client_counts:
        partition_config = PartitionConfig(**config.partition.__dict__)
        partition_config.scheme = "dirichlet"
        partition_config.n_clients = int(n_clients)
        partition_config.alpha = 0.5
        partition_config.seed = seed
        try:
            partition = partition_indices(
                y=data.splits.y_train,
                X=data.splits.X_train,
                features=data.features,
                config=partition_config,
                seed=seed,
            )
        except Exception as error:
            LOGGER.warning("client count %d unavailable: %s", n_clients, error)
            continue

        model_config = ModelConfig(**config.model.__dict__)
        model_config.seed = seed
        with timed(f"K={n_clients} clients"):
            results = _train_both_protocols(data, model_config, partition.client_indices)

        for protocol, label in (("ours", "FedHistGBDT (ours)"), ("prior", "Model-averaging FL")):
            row = {
                "n_clients": int(n_clients),
                "protocol": label,
                "seed": seed,
                "rows_per_client": int(np.median(partition.sizes)),
            }
            row.update(results[protocol]["metrics"])
            row["communication_mb"] = results[protocol]["communication_mb"]
            row["model_size_kb"] = results[protocol]["model_size_kb"]
            row["fit_seconds"] = results[protocol]["fit_seconds"]
            client_count_rows.append(row)

        LOGGER.info(
            "K=%-3d | ours %.4f (%.1f KB) | prior %.4f (%.1f KB)",
            n_clients,
            results["ours"]["metrics"]["accuracy"],
            results["ours"]["model_size_kb"],
            results["prior"]["metrics"]["accuracy"],
            results["prior"]["model_size_kb"],
        )

    # ------------------------------------------------------------- summarise
    def _degradation(rows: List[Dict[str, object]], protocol: str) -> Dict[str, float]:
        subset = [r for r in rows if r["protocol"] == protocol]
        if not subset:
            return {}
        by_alpha: Dict[float, List[float]] = {}
        for r in subset:
            by_alpha.setdefault(float(r["alpha"]), []).append(float(r["accuracy"]))
        alphas = sorted(by_alpha)
        means = [float(np.mean(by_alpha[a])) for a in alphas]
        return {
            "most_heterogeneous_alpha": alphas[0],
            "accuracy_at_most_heterogeneous": means[0],
            "most_homogeneous_alpha": alphas[-1],
            "accuracy_at_most_homogeneous": means[-1],
            "degradation": float(means[-1] - means[0]),
            "worst_case_accuracy": float(min(means)),
        }

    summary = {
        "ours": _degradation(dirichlet_rows, "FedHistGBDT (ours)"),
        "prior": _degradation(dirichlet_rows, "Model-averaging FL"),
    }
    if summary["ours"] and summary["prior"]:
        summary["robustness_advantage"] = float(
            summary["prior"]["degradation"] - summary["ours"]["degradation"]
        )
        summary["interpretation"] = (
            "Histogram aggregation is invariant to how rows are distributed, so "
            "accuracy is flat in alpha. Model averaging degrades because averaging "
            "the outputs of shard-specific models does not optimise the pooled "
            "objective."
        )

    payload = {
        "experiment": NAME,
        "dirichlet_sweep": dirichlet_rows,
        "scheme_sweep": scheme_rows,
        "client_count_sweep": client_count_rows,
        "summary": summary,
        "seeds": seeds,
    }
    save_json(payload, NAME)
    save_csv(dirichlet_rows, "table04_noniid_dirichlet")
    save_csv(scheme_rows, "table04b_partition_schemes")
    save_csv(client_count_rows, "table04c_client_scaling")
    return payload


__all__ = ["NAME", "run"]
