"""FedPhish: federated histogram gradient boosting for phishing URL detection.

A horizontally federated gradient-boosted decision tree learner in which
clients exchange only differentially private per-bin gradient histograms --
never rows, and never trained models. With privacy noise disabled the protocol
is lossless: it reproduces centralized training exactly, so federation costs
communication rather than accuracy.

Package layout
--------------
``fedphish.data``
    Loading, cleaning, feature engineering, cost tiers, splitting, partitioning.
``fedphish.fed``
    The federated substrate: binning, histograms, DP accounting, trees, and the
    ``FedHistGBDT`` learner itself.
``fedphish.eval``
    Metrics, conformal risk control, significance testing, privacy attacks.
``fedphish.baselines``
    Library-backed comparison models (scikit-learn, LightGBM, XGBoost).
``fedphish.experiments``
    The seven experiments that produce every number in the paper.
``fedphish.viz`` / ``fedphish.report``
    Figures and LaTeX tables, generated from result files only.

Run everything with ``python run_all.py`` from the project root.
"""

__version__ = "1.0.0"
__author__ = "FedPhish authors"
__license__ = "MIT"

__all__ = ["__version__", "__author__", "__license__"]
