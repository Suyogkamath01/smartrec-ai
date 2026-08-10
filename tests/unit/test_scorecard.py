"""Tests for the generated research evidence scorecard."""

from __future__ import annotations

import json
from pathlib import Path

from smartrec_ai.evaluation.scorecard import build_research_scorecard, scorecard_markdown


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def test_scorecard_reports_complete_evidence(tmp_path: Path) -> None:
    reports = tmp_path / "reports"
    _write_json(
        reports / "baselines/baseline_comparison.json",
        [{"model_name": "popularity", "evaluated_users": 12, "metrics": {"ndcg": 0.2}}],
    )
    _write_json(reports / "baselines/baseline_statistical_comparison.json", {})
    _write_json(
        reports / "diversity/diversity_tradeoff.json",
        {"mmr_lambda_sensitivity": {"0.75": {}}, "base_evaluation": {}, "reranked_evaluation": {}},
    )
    _write_json(
        reports / "multi_seed/multi_seed_study.json",
        {"seeds": [1, 2], "aggregate": {"popularity": {}}, "split_strategy": "temporal"},
    )
    _write_json(
        reports / "performance/api_benchmark.json",
        {"budget_status": "passed", "latency_ms": {"p95": 10}},
    )
    _write_json(reports / "reproducibility_audit.json", {"status": "passed"})
    for relative_path in (
        "docs/evaluation.md",
        "docs/research_report.md",
        "docs/experiments.md",
        "docs/reproducibility.md",
        "docs/responsible_ai.md",
    ):
        path = tmp_path / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# evidence\n", encoding="utf-8")

    scorecard = build_research_scorecard(tmp_path)

    assert scorecard["status"] == "passed"
    assert scorecard["evidence_coverage"] == {"passed": 11, "total": 11, "fraction": 1.0}
    assert scorecard["observed_results"]["baseline"]["best_model"] == "popularity"
    assert "Interpretation boundary" in scorecard_markdown(scorecard)


def test_scorecard_flags_missing_artifacts(tmp_path: Path) -> None:
    scorecard = build_research_scorecard(tmp_path)

    assert scorecard["status"] == "attention_required"
    assert scorecard["evidence_coverage"]["passed"] == 0
