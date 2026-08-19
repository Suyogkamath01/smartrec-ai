"""Build an auditable research-readiness scorecard from executed artifacts."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class EvidenceCheck:
    """One reproducibility or research-evidence check."""

    key: str
    label: str
    path: str
    status: str
    detail: str


_REPORT_CHECKS = (
    ("baseline_comparison", "Baseline comparison", "baselines/baseline_comparison.json"),
    (
        "statistical_comparison",
        "Paired statistical comparison",
        "baselines/baseline_statistical_comparison.json",
    ),
    ("diversity_tradeoff", "Diversity/relevance trade-off", "diversity/diversity_tradeoff.json"),
    ("multi_seed", "Multi-seed stability study", "multi_seed/multi_seed_study.json"),
    ("api_benchmark", "Serving benchmark", "performance/api_benchmark.json"),
    ("reproducibility_audit", "Reproducibility audit", "reproducibility_audit.json"),
)

_DOCUMENT_CHECKS = (
    ("evaluation_policy", "Evaluation policy", "docs/evaluation.md"),
    ("research_report", "Research report", "docs/research_report.md"),
    ("experiments", "Experiment lineage", "docs/experiments.md"),
    ("reproducibility", "Reproducibility guide", "docs/reproducibility.md"),
    ("responsible_ai", "Responsible-AI policy", "docs/responsible_ai.md"),
)


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _check_file(root: Path, key: str, label: str, relative_path: str) -> EvidenceCheck:
    path = root / relative_path
    if not path.exists():
        return EvidenceCheck(key, label, relative_path, "missing", "Required evidence is absent.")
    if path.suffix == ".json" and _read_json(path) is None:
        return EvidenceCheck(key, label, relative_path, "invalid", "JSON could not be parsed.")
    return EvidenceCheck(key, label, relative_path, "passed", "Evidence is present and readable.")


def _baseline_summary(root: Path) -> dict[str, Any]:
    value = _read_json(root / "reports/baselines/baseline_comparison.json")
    entries = value if isinstance(value, list) else [value] if isinstance(value, dict) else []
    usable = [
        entry
        for entry in entries
        if isinstance(entry, dict) and isinstance(entry.get("metrics"), dict)
    ]
    if not usable:
        return {"models": 0, "evaluated_users": 0, "best_model": None, "best_ndcg": None}
    best = max(usable, key=lambda entry: float(entry["metrics"].get("ndcg", 0.0)))
    return {
        "models": len(usable),
        "evaluated_users": max(int(entry.get("evaluated_users", 0)) for entry in usable),
        "best_model": best.get("model_name"),
        "best_ndcg": float(best["metrics"].get("ndcg", 0.0)),
    }


def _tradeoff_summary(root: Path) -> dict[str, Any]:
    value = _read_json(root / "reports/diversity/diversity_tradeoff.json")
    if not isinstance(value, dict):
        return {}
    base = value.get("base_evaluation", {}).get("metrics", {})
    reranked = value.get("reranked_evaluation", {}).get("metrics", {})
    return {
        "base_ndcg": base.get("ndcg"),
        "reranked_ndcg": reranked.get("ndcg"),
        "base_diversity": base.get("intra_list_diversity"),
        "reranked_diversity": reranked.get("intra_list_diversity"),
        "lambda_points": len(value.get("mmr_lambda_sensitivity", {})),
    }


def _multi_seed_summary(root: Path) -> dict[str, Any]:
    value = _read_json(root / "reports/multi_seed/multi_seed_study.json")
    if not isinstance(value, dict):
        return {"seeds": 0, "models": 0, "split_strategy": None}
    aggregate = value.get("aggregate", {})
    return {
        "seeds": len(value.get("seeds", [])),
        "models": len(aggregate),
        "split_strategy": value.get("split_strategy"),
    }


def _benchmark_summary(root: Path) -> dict[str, Any]:
    value = _read_json(root / "reports/performance/api_benchmark.json")
    if not isinstance(value, dict):
        return {}
    latency = value.get("latency_ms", {})
    return {
        "budget_status": value.get("budget_status"),
        "p95_ms": latency.get("p95"),
        "throughput_rps": value.get("throughput_requests_per_second"),
        "iterations": value.get("iterations"),
    }


def build_research_scorecard(root: Path | str = ".") -> dict[str, Any]:
    """Summarise the evidence needed for a defensible master's project."""

    project_root = Path(root).resolve()
    checks = [
        _check_file(project_root, key, label, f"reports/{relative_path}")
        for key, label, relative_path in _REPORT_CHECKS
    ]
    checks.extend(
        _check_file(project_root, key, label, relative_path)
        for key, label, relative_path in _DOCUMENT_CHECKS
    )
    passed = sum(check.status == "passed" for check in checks)
    total = len(checks)
    audit = _read_json(project_root / "reports/reproducibility_audit.json")
    audit_status = audit.get("status") if isinstance(audit, dict) else None
    benchmark = _benchmark_summary(project_root)
    core_passed = all(check.status == "passed" for check in checks)
    if audit_status not in (None, "passed"):
        core_passed = False
    result = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "status": "passed" if core_passed else "attention_required",
        "scope": {
            "dataset": "MovieLens 25M bounded deterministic sample",
            "evaluation_protocol": "chronological user-last temporal split",
            "relevance_threshold": 4.0,
            "interpretation": "Evidence is valid for the bounded experiment scope, not a full-scale claim.",
        },
        "evidence_coverage": {
            "passed": passed,
            "total": total,
            "fraction": passed / total if total else 0.0,
        },
        "observed_results": {
            "baseline": _baseline_summary(project_root),
            "diversity_tradeoff": _tradeoff_summary(project_root),
            "multi_seed": _multi_seed_summary(project_root),
            "serving": benchmark,
        },
        "evidence": [asdict(check) for check in checks],
        "limitations": [
            "Offline MovieLens evidence does not establish online user impact or an A/B-test win.",
            "The hosted Render deployment is single-instance while local state is enabled.",
            "MovieLens does not contain protected demographic attributes, so exposure metrics are not demographic fairness claims.",
        ],
        "next_experiments": [
            "Evaluate on a second event-rich benchmark or an approved first-party interaction sample.",
            "Run an online interleaving or A/B experiment after privacy and consent review.",
            "Move shared state and event streaming to managed Redis/PostgreSQL before adding replicas.",
        ],
    }
    return result


def scorecard_markdown(scorecard: dict[str, Any]) -> str:
    """Render a concise human-readable scorecard from the machine artifact."""

    summary = scorecard["evidence_coverage"]
    baseline = scorecard["observed_results"]["baseline"]
    seed = scorecard["observed_results"]["multi_seed"]
    serving = scorecard["observed_results"]["serving"]
    lines = [
        "# Research readiness scorecard",
        "",
        f"Status: **{scorecard['status']}**",
        f"Evidence coverage: **{summary['passed']}/{summary['total']}** checks passed",
        "",
        "## Observed evidence",
        "",
        f"- Baselines evaluated: **{baseline['models']}**; eligible users: **{baseline['evaluated_users']}**",
        f"- Best recorded baseline: **{baseline['best_model']}**, NDCG@10 **{baseline['best_ndcg']:.4f}**",
        f"- Stability study: **{seed['seeds']}** seeds across **{seed['models']}** models",
        f"- Serving benchmark: p95 **{serving.get('p95_ms', 'n/a')} ms**, budget status **{serving.get('budget_status', 'n/a')}**",
        "",
        "## Interpretation boundary",
        "",
        scorecard["scope"]["interpretation"],
        "",
        "## Limitations and next experiments",
        "",
    ]
    lines.extend(f"- {item}" for item in scorecard["limitations"])
    lines.append("")
    lines.extend(f"- Next: {item}" for item in scorecard["next_experiments"])
    lines.append("")
    return "\n".join(lines)
