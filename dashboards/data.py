"""Audit-friendly loaders for executed SmartRec reports and dataset summaries."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass(frozen=True, slots=True)
class ReportTable:
    """A report table together with its provenance path."""

    frame: pd.DataFrame
    source: Path


class DashboardData:
    """Load generated artifacts without silently synthesising missing results."""

    def __init__(self, root: Path | str = Path(".")) -> None:
        self.root = Path(root).resolve()
        self.reports = self.root / "reports"

    def _path(self, relative_path: str) -> Path:
        return self.reports / relative_path

    def read_json(self, relative_path: str) -> dict[str, Any] | list[Any] | None:
        """Read one JSON artifact, returning ``None`` when it is unavailable."""

        path = self._path(relative_path)
        if not path.exists():
            return None
        with path.open(encoding="utf-8") as handle:
            value = json.load(handle)
        if not isinstance(value, (dict, list)):
            raise ValueError(f"Expected a JSON object or list in {path}")
        return value

    def read_csv(self, relative_path: str) -> ReportTable | None:
        """Read one CSV artifact with an explicit provenance path."""

        path = self._path(relative_path)
        if not path.exists():
            return None
        return ReportTable(pd.read_csv(path), path)

    def model_comparison(self) -> ReportTable | None:
        """Combine executed model-comparison tables into one dashboard view."""

        sources = (
            "baselines/baseline_comparison.csv",
            "retrieval/retrieval_comparison.csv",
            "ranking/ranking_comparison.csv",
            "hybrid/hybrid_comparison.csv",
            "sequential/sequential_comparison.csv",
        )
        tables: list[pd.DataFrame] = []
        paths: list[Path] = []
        for relative_path in sources:
            table = self.read_csv(relative_path)
            if table is None:
                continue
            frame = table.frame.copy()
            if "model_name" not in frame and "model" in frame:
                frame["model_name"] = frame["model"]
            frame["source_report"] = relative_path
            tables.append(frame)
            paths.append(table.source)
        if not tables:
            return None
        combined = pd.concat(tables, ignore_index=True, sort=False)
        combined = combined.drop_duplicates(
            subset=["model_name", "ndcg", "coverage", "latency_p95_ms"], keep="first"
        )
        source = paths[0].parent / "combined_model_comparison.csv"
        return ReportTable(combined, source)

    def diversity_tradeoff(self) -> dict[str, Any] | None:
        """Return executed accuracy/diversity trade-off and sensitivity results."""

        value = self.read_json("diversity/diversity_tradeoff.json")
        return value if isinstance(value, dict) else None

    def research_scorecard(self) -> dict[str, Any] | None:
        """Return the generated research-evidence gate and its limitations."""

        value = self.read_json("research_scorecard.json")
        return value if isinstance(value, dict) else None

    def dataset_summary(self) -> dict[str, Any]:
        """Combine EDA and validation facts, preserving source labels."""

        summary: dict[str, Any] = {}
        eda = self.read_json("eda/eda_summary.json")
        quality = self.read_json("data_quality_report.json")
        if isinstance(eda, dict):
            summary["eda"] = eda
        if isinstance(quality, dict):
            summary["quality"] = quality
        return summary

    def cohort_table(self) -> pd.DataFrame:
        """Flatten cohort metrics from model-card JSON artifacts."""

        rows: list[dict[str, Any]] = []
        for path in sorted(self.reports.rglob("*.json")):
            try:
                with path.open(encoding="utf-8") as handle:
                    value = json.load(handle)
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(value, dict) or not isinstance(value.get("cohort_metrics"), dict):
                continue
            model_name = str(value.get("model_name", path.stem))
            for cohort, metrics in value["cohort_metrics"].items():
                if isinstance(metrics, dict):
                    rows.append({"model_name": model_name, "cohort": cohort, **metrics})
        return pd.DataFrame(rows)

    def artifact_paths(self) -> list[Path]:
        """List generated report files for provenance display."""

        return sorted(path for path in self.reports.rglob("*") if path.is_file())
