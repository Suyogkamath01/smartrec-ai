"""Statistical feature-drift detection with explicit sample-size semantics."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


@dataclass(frozen=True, slots=True)
class FeatureDrift:
    """Drift measurements and threshold decisions for one feature."""

    feature: str
    kind: str
    reference_rows: int
    current_rows: int
    reference_missing_rate: float
    current_missing_rate: float
    psi: float | None
    ks_statistic: float | None
    ks_pvalue: float | None
    drift_detected: bool
    status: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature": self.feature,
            "kind": self.kind,
            "reference_rows": self.reference_rows,
            "current_rows": self.current_rows,
            "reference_missing_rate": self.reference_missing_rate,
            "current_missing_rate": self.current_missing_rate,
            "psi": self.psi,
            "ks_statistic": self.ks_statistic,
            "ks_pvalue": self.ks_pvalue,
            "drift_detected": self.drift_detected,
            "status": self.status,
        }


class DriftDetector:
    """Compare reference/current data using PSI and a two-sample KS test."""

    def __init__(
        self,
        psi_threshold: float = 0.2,
        ks_pvalue_threshold: float = 0.05,
        minimum_rows: int = 30,
        missing_rate_threshold: float = 0.1,
        bins: int = 10,
    ) -> None:
        self.psi_threshold = float(psi_threshold)
        self.ks_pvalue_threshold = float(ks_pvalue_threshold)
        self.minimum_rows = int(minimum_rows)
        self.missing_rate_threshold = float(missing_rate_threshold)
        self.bins = int(bins)

    @staticmethod
    def _psi(reference: np.ndarray, current: np.ndarray, bins: int) -> float:
        edges = np.unique(np.quantile(reference, np.linspace(0.0, 1.0, bins + 1)))
        if len(edges) < 2:
            center = float(reference[0]) if len(reference) else 0.0
            edges = np.asarray([-np.inf, center, np.inf], dtype=float)
        else:
            edges = edges.astype(float)
            edges[0] = -np.inf
            edges[-1] = np.inf
        reference_counts = np.histogram(reference, bins=edges)[0].astype(float)
        current_counts = np.histogram(current, bins=edges)[0].astype(float)
        reference_probability = np.maximum(reference_counts / max(len(reference), 1), 1e-6)
        current_probability = np.maximum(current_counts / max(len(current), 1), 1e-6)
        return float(
            np.sum(
                (current_probability - reference_probability)
                * np.log(current_probability / reference_probability)
            )
        )

    @staticmethod
    def _categorical_psi(reference: pd.Series, current: pd.Series) -> float:
        reference_counts = reference.astype("string").fillna("<missing>").value_counts()
        current_counts = current.astype("string").fillna("<missing>").value_counts()
        categories = reference_counts.index.union(current_counts.index)
        reference_probability = np.maximum(
            reference_counts.reindex(categories, fill_value=0).to_numpy(dtype=float)
            / max(len(reference), 1),
            1e-6,
        )
        current_probability = np.maximum(
            current_counts.reindex(categories, fill_value=0).to_numpy(dtype=float)
            / max(len(current), 1),
            1e-6,
        )
        return float(
            np.sum(
                (current_probability - reference_probability)
                * np.log(current_probability / reference_probability)
            )
        )

    def compare(
        self,
        reference: pd.DataFrame,
        current: pd.DataFrame,
        features: Iterable[str] | None = None,
    ) -> dict[str, Any]:
        """Return an auditable report; insufficient windows never become false alerts."""

        selected = list(features or sorted(set(reference.columns) & set(current.columns)))
        measurements: list[FeatureDrift] = []
        alerts: list[dict[str, Any]] = []
        for feature in selected:
            reference_series = reference[feature]
            current_series = current[feature]
            reference_missing = float(reference_series.isna().mean())
            current_missing = float(current_series.isna().mean())
            reference_values = reference_series.dropna()
            current_values = current_series.dropna()
            if min(len(reference_values), len(current_values)) < self.minimum_rows:
                measurements.append(
                    FeatureDrift(
                        feature,
                        (
                            "numeric"
                            if pd.api.types.is_numeric_dtype(reference_series)
                            else "categorical"
                        ),
                        len(reference_values),
                        len(current_values),
                        reference_missing,
                        current_missing,
                        None,
                        None,
                        None,
                        False,
                        "insufficient_data",
                    )
                )
                continue

            missing_alert = abs(current_missing - reference_missing) > self.missing_rate_threshold
            if pd.api.types.is_numeric_dtype(reference_series) and pd.api.types.is_numeric_dtype(
                current_series
            ):
                reference_array = reference_values.to_numpy(dtype=float)
                current_array = current_values.to_numpy(dtype=float)
                psi = self._psi(reference_array, current_array, self.bins)
                ks = ks_2samp(reference_array, current_array)
                drift = psi >= self.psi_threshold or ks.pvalue < self.ks_pvalue_threshold
                result = FeatureDrift(
                    feature,
                    "numeric",
                    len(reference_values),
                    len(current_values),
                    reference_missing,
                    current_missing,
                    psi,
                    float(ks.statistic),
                    float(ks.pvalue),
                    bool(drift or missing_alert),
                    "drift" if drift or missing_alert else "stable",
                )
                if drift:
                    alerts.append(
                        {
                            "code": "feature_distribution_shift",
                            "feature": feature,
                            "severity": "warning",
                            "message": "Numeric feature distribution exceeded PSI or KS threshold.",
                            "psi": psi,
                            "ks_pvalue": float(ks.pvalue),
                        }
                    )
            else:
                psi = self._categorical_psi(reference_series, current_series)
                drift = psi >= self.psi_threshold
                result = FeatureDrift(
                    feature,
                    "categorical",
                    len(reference_values),
                    len(current_values),
                    reference_missing,
                    current_missing,
                    psi,
                    None,
                    None,
                    bool(drift or missing_alert),
                    "drift" if drift or missing_alert else "stable",
                )
                if drift:
                    alerts.append(
                        {
                            "code": "categorical_distribution_shift",
                            "feature": feature,
                            "severity": "warning",
                            "message": "Categorical feature distribution exceeded PSI threshold.",
                            "psi": psi,
                        }
                    )
            if missing_alert:
                alerts.append(
                    {
                        "code": "missing_rate_shift",
                        "feature": feature,
                        "severity": "warning",
                        "message": "Feature missingness changed beyond the configured threshold.",
                        "reference_missing_rate": reference_missing,
                        "current_missing_rate": current_missing,
                    }
                )
            measurements.append(result)

        status = "drift_detected" if alerts else "no_drift"
        if measurements and all(item.status == "insufficient_data" for item in measurements):
            status = "insufficient_data"
        return {
            "status": status,
            "reference_rows": int(len(reference)),
            "current_rows": int(len(current)),
            "minimum_rows": self.minimum_rows,
            "psi_threshold": self.psi_threshold,
            "ks_pvalue_threshold": self.ks_pvalue_threshold,
            "features": [measurement.to_dict() for measurement in measurements],
            "alerts": alerts,
        }
