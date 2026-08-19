"""Interactive SmartRec AI user, research, and operations dashboard."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dashboards.client import DashboardApiError, LocalDemoApiClient, SmartRecApiClient  # noqa: E402
from dashboards.data import DashboardData  # noqa: E402

CATEGORY_OPTIONS = [
    "All categories",
    "Action",
    "Adventure",
    "Animation",
    "Children's",
    "Comedy",
    "Crime",
    "Documentary",
    "Drama",
    "Fantasy",
    "Film-Noir",
    "Horror",
    "IMAX",
    "Musical",
    "Mystery",
    "Romance",
    "Sci-Fi",
    "Thriller",
    "War",
    "Western",
]
CATEGORY_VALUES = {"Children's": "children"}


def _api_client() -> SmartRecApiClient | LocalDemoApiClient:
    api_url = os.getenv("SMARTREC_API_URL", "").strip()
    demo_mode = os.getenv("SMARTREC_DEMO_MODE", "").strip().lower() in {"1", "true", "yes"}
    if not api_url and demo_mode:
        return LocalDemoApiClient()
    if not api_url:
        raise DashboardApiError(
            "SMARTREC_API_URL is not configured. Deploy the FastAPI service and add its HTTPS URL "
            "to Streamlit Secrets. Set SMARTREC_DEMO_MODE=true only for local demonstrations."
        )
    return SmartRecApiClient(
        api_url,
        timeout=float(os.getenv("SMARTREC_DASHBOARD_TIMEOUT_SECONDS", "3")),
        api_key=os.getenv("SMARTREC_API_KEY"),
    )


def _display_score(value: Any) -> str:
    try:
        return f"{float(value):.2f}"
    except (TypeError, ValueError):
        return "n/a"


def _humanize(value: Any) -> str:
    """Turn internal snake/kebab-case labels into user-facing copy."""

    text = str(value or "").replace("_", " ").replace("-", " ").strip()
    return text.title() if text else "Unknown"


def _friendly_model_name(value: Any) -> str:
    """Use a readable model description in the product surface."""

    normalized = str(value or "").lower()
    if "mmr" in normalized or "exposure" in normalized:
        return "Diversity-aware MMR ranker"
    if "sequential" in normalized:
        return "Session sequence recommender"
    if "hybrid" in normalized:
        return "Hybrid recommender"
    return _humanize(value)


def _format_genres(values: Any) -> str:
    """Format catalogue genres without exposing storage delimiters."""

    genres = [str(value) for value in (values or []) if str(value).strip()]
    return " · ".join(_humanize(value) for value in genres) or "Genre information unavailable"


def _specific_reason(
    recommendation: dict[str, Any],
    explanation: dict[str, Any],
    category: str | None = None,
) -> str:
    """Compose a concise explanation from the item's actual serving signals."""

    rank = int(recommendation.get("rank", 0) or 0)
    genres = [
        str(value).lower().replace("'", "").replace(" ", "")
        for value in recommendation.get("genres", [])
    ]
    genre_text = _format_genres(recommendation.get("genres", []))
    evidence = explanation.get("supporting_evidence") or {}
    history = evidence.get("user_history_item_ids") or []
    contributions = evidence.get("rerank_contributions") or {}

    category_key = str(category or "").lower().replace("'", "").replace(" ", "")
    if category_key and category_key in genres:
        return (
            f"Matches your {_humanize(category)} context and ranked #{rank} after the "
            "relevance and variety check."
        )
    if history:
        return (
            f"Uses {len(history)} recent interaction signal(s), then balances relevance "
            f"with {genre_text} variety at rank #{rank}."
        )
    if float(contributions.get("serendipity", 0.0)) > float(contributions.get("redundancy", 0.0)):
        return (
            f"Adds {genre_text} variety as a serendipitous rank-{rank} choice beyond "
            "the dominant catalogue pattern."
        )
    return (
        f"Ranked #{rank} from current session and catalogue signals; {genre_text} "
        "helps balance the recommendation list."
    )


def _render_grounded_evidence(explanation: dict[str, Any], recommendation: dict[str, Any]) -> None:
    """Render explanation signals as plain-language evidence."""

    evidence = explanation.get("supporting_evidence") or {}
    base = evidence.get("base_explanation") or {}
    history = evidence.get("user_history_item_ids") or []
    base_model = _friendly_model_name(base.get("model"))
    sequence_length = len(base.get("recent_sequence") or [])
    transition_count = int(base.get("transition_count", 0) or 0)
    if base_model and (sequence_length or transition_count):
        st.write(
            f"Sequential evidence: {base_model} received a {sequence_length}-item "
            f"session context and {transition_count:,} observed catalogue transitions "
            f"before list-level reranking of {recommendation.get('title', 'this title')}."
        )
    if history:
        st.caption(f"Recent activity contributed from {len(history)} previous interaction(s).")
    else:
        st.caption("No previous activity was available, so this list uses cold-start signals.")

    contributions = evidence.get("rerank_contributions") or {}
    contribution_labels = {
        "relevance": "Model relevance",
        "novelty": "Novelty",
        "long_tail": "Long-tail exposure",
        "serendipity": "Serendipity",
        "redundancy": "Similarity penalty",
    }
    rows = [
        {"Signal": label, "Contribution": f"{float(contributions[key]):.2f}"}
        for key, label in contribution_labels.items()
        if key in contributions
    ]
    if rows:
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def _render_recommendations(
    client: SmartRecApiClient,
    response: dict[str, Any],
    user_id: int,
    *,
    key_prefix: str,
    session_id: str | None = None,
    category: str | None = None,
) -> None:
    recommendations = response.get("recommendations", [])
    if not recommendations:
        st.info("No recommendations were returned for this request.")
        return
    st.caption(
        f"{len(recommendations)} results · each title shows its catalogue metadata, "
        "serving score, and ranking evidence."
    )
    liked_items: set[int] = st.session_state.setdefault("liked_items", set())
    for recommendation in recommendations:
        item_id = int(recommendation["item_id"])
        title = recommendation.get("title") or "Untitled recommendation"
        genres = _format_genres(recommendation.get("genres", []))
        explanation = recommendation.get("explanation") or {}
        with st.container(border=True):
            left, middle, right = st.columns([5, 2, 2])
            left.markdown(f"**#{recommendation.get('rank', '?')} · {title}**")
            left.caption(genres)
            middle.metric("Relevance", _display_score(recommendation.get("score")))
            like_key = f"{key_prefix}-like-{item_id}"
            like_label = "Liked ✓" if item_id in liked_items else "Like"
            if right.button(
                like_label,
                key=like_key,
                disabled=item_id in liked_items,
            ):
                try:
                    client.ensure_user(user_id)
                    client.feedback(user_id, item_id, "like", session_id=session_id)
                    liked_items.add(item_id)
                    st.session_state["feedback_notice"] = (
                        "Like saved — the signal is now available to the recommendation service."
                    )
                    st.rerun()
                except DashboardApiError as exc:
                    st.error(f"Your like could not be saved: {exc}")
            reason = _specific_reason(recommendation, explanation, category)
            st.write(f"Why this appears: {reason}")
            with st.expander("Why this recommendation?"):
                _render_grounded_evidence(explanation, recommendation)
            if st.button("Show similar items", key=f"{key_prefix}-similar-{item_id}"):
                try:
                    similar = client.similar_items(item_id, k=5)
                    similar_items = similar.get("recommendations", [])
                    if similar_items:
                        st.markdown("**Similar titles**")
                        for similar_item in similar_items:
                            similar_title = similar_item.get("title") or "Untitled"
                            st.write(
                                f"• **{similar_title}** — "
                                f"{_format_genres(similar_item.get('genres', []))}"
                            )
                    else:
                        st.info("No similar titles were found.")
                except DashboardApiError as exc:
                    st.error(f"Similar titles are unavailable: {exc}")


def render_user_view(client: SmartRecApiClient) -> None:
    """Render interactive recommendation and feedback controls."""

    st.subheader("Personalised recommendations")
    st.caption(
        "Set genre, device, time, and relevance/novelty balance; each title exposes "
        "the signals behind its position."
    )
    feedback_notice = st.session_state.pop("feedback_notice", None)
    if feedback_notice:
        st.success(feedback_notice)
    controls = st.columns(4)
    user_id = int(
        controls[0].number_input(
            "Profile",
            min_value=1,
            value=1,
            step=1,
            help="A privacy-minimised profile used for recommendation and feedback state.",
        )
    )
    k = int(controls[1].slider("List size", min_value=1, max_value=20, value=5))
    diversity_lambda = float(
        controls[2].slider("MMR relevance", min_value=0.0, max_value=1.0, value=0.75)
    )
    device = controls[3].selectbox("Device", ["", "web", "ios", "android", "tablet"])
    context = st.columns(3)
    category_label = context[0].selectbox(
        "Current category",
        CATEGORY_OPTIONS,
        help="Use this context to focus the next list on a catalogue category.",
    )
    category = (
        None
        if category_label == "All categories"
        else CATEGORY_VALUES.get(category_label, category_label.lower())
    )
    session_id = context[1].text_input("Session context", value="personal-session")
    hour = int(context[2].slider("Hour of day", min_value=0, max_value=23, value=19))

    request_signature = (user_id, k, category, session_id, device, hour, diversity_lambda)

    def load_personalised(*, show_error: bool, explore: bool = False) -> None:
        try:
            client.ensure_user(user_id)
            previous = st.session_state.get("last_recommendations", {})
            previous_ids = (
                [int(item["item_id"]) for item in previous.get("recommendations", [])]
                if explore and st.session_state.get("last_request_signature") == request_signature
                else []
            )
            response = client.recommendations(
                user_id,
                k,
                session_id=session_id or None,
                category=category,
                device=device or None,
                hour=hour,
                diversity_lambda=diversity_lambda,
                exclude_item_ids=previous_ids,
            )
            st.session_state["last_recommendations"] = response
            st.session_state["last_request_signature"] = request_signature
        except DashboardApiError as exc:
            if show_error:
                st.error(str(exc))
            else:
                st.warning(f"Recommendations are temporarily unavailable: {exc}")

    if (
        "last_recommendations" not in st.session_state
        or st.session_state.get("last_request_signature") != request_signature
    ):
        load_personalised(show_error=False)
        if "last_recommendations" in st.session_state:
            st.caption(
                "A first list is loaded from the configured recommender; change context "
                "or choose a fresh mix to request a new ranked set."
            )
    if st.button("Explore a fresh mix", type="primary"):
        load_personalised(show_error=True, explore=True)
    if "last_recommendations" in st.session_state:
        _render_recommendations(
            client,
            st.session_state["last_recommendations"],
            user_id,
            key_prefix="personalised",
            session_id=session_id or None,
            category=category,
        )

    st.divider()
    session_col, trending_col = st.columns(2)
    with session_col:
        st.subheader("Session surface")
        if st.button("Refresh session recommendations"):
            try:
                response = client.session_recommendations(
                    session_id or "dashboard-session", k, diversity_lambda
                )
                _render_recommendations(
                    client,
                    response,
                    user_id,
                    key_prefix="session",
                    session_id=session_id or None,
                    category=category,
                )
            except DashboardApiError as exc:
                st.error(str(exc))
    with trending_col:
        st.subheader("Trending surface")
        if st.button("Load trending"):
            try:
                response = client.trending(k, category or None)
                _render_recommendations(
                    client,
                    response,
                    user_id,
                    key_prefix="trending",
                    session_id=session_id or None,
                    category=category,
                )
            except DashboardApiError as exc:
                st.error(str(exc))

    st.divider()
    st.subheader("New-user onboarding")
    st.caption(
        "Create a privacy-minimised profile from category preferences—no demographic attributes are required."
    )
    genres = st.text_input("Preferred genres", placeholder="drama, comedy")
    if st.button("Create cold-start user"):
        try:
            created = client.create_user(
                preferred_genres=[value.strip() for value in genres.split(",") if value.strip()]
            )
            st.success(
                f"Created user {created.get('user_id')} with no protected attributes stored."
            )
        except DashboardApiError as exc:
            st.error(str(exc))


def _metric_columns(frame: pd.DataFrame, metric: str) -> None:
    if frame.empty or metric not in frame:
        st.info(f"No executed {_humanize(metric)} result is available.")
        return
    values = pd.to_numeric(frame[metric], errors="coerce").dropna()
    if values.empty:
        st.info(f"No numeric {_humanize(metric)} result is available.")
        return
    best = frame.loc[frame[metric].astype(float).idxmax()]
    st.metric(
        f"Best {_humanize(metric)}",
        f"{float(best[metric]):.4f}",
        _friendly_model_name(best["model_name"]),
    )


def render_analytics(data: DashboardData) -> None:
    """Render executed model comparisons, cohort metrics, and trade-offs."""

    scorecard = data.research_scorecard()
    if scorecard:
        st.subheader("Research readiness")
        evidence = scorecard.get("evidence_coverage", {})
        observed = scorecard.get("observed_results", {})
        baseline = observed.get("baseline", {})
        seed = observed.get("multi_seed", {})
        serving = observed.get("serving", {})
        columns = st.columns(4)
        columns[0].metric(
            "Evidence checks",
            f"{evidence.get('passed', 0)}/{evidence.get('total', 0)}",
        )
        columns[1].metric("Eligible users", f"{int(baseline.get('evaluated_users', 0)):,}")
        columns[2].metric("Stability seeds", seed.get("seeds", "n/a"))
        columns[3].metric("Benchmark p95", f"{serving.get('p95_ms', 'n/a')} ms")
        if scorecard.get("status") == "passed":
            st.success(
                "Evidence gate passed: results, provenance, limitations, and reproducibility artifacts are present."
            )
        else:
            st.warning(
                "Evidence gate needs attention before this run is presented as reproducible."
            )
        with st.expander("Methodology, limitations, and next experiments"):
            scope = scorecard.get("scope", {})
            st.write(scope.get("interpretation", "Scope unavailable."))
            st.markdown("**Limitations**")
            for limitation in scorecard.get("limitations", []):
                st.write(f"- {limitation}")
            st.markdown("**Next experiments**")
            for experiment in scorecard.get("next_experiments", []):
                st.write(f"- {experiment}")
            evidence_frame = pd.DataFrame(scorecard.get("evidence", []))
            if not evidence_frame.empty:
                st.dataframe(
                    evidence_frame[["label", "status", "path"]].rename(
                        columns={"label": "Evidence", "status": "Status", "path": "Artifact"}
                    ),
                    width="stretch",
                    hide_index=True,
                )

    st.subheader("Offline model comparison")
    table = data.model_comparison()
    if table is None:
        st.warning("No model comparison artifacts are available. Run the training phases first.")
        return
    frame = table.frame.copy()
    metric_labels = {
        "NDCG": "ndcg",
        "Recall": "recall",
        "Catalogue coverage": "coverage",
        "Novelty": "novelty",
        "Long-tail exposure": "long_tail_exposure",
    }
    metric_choices = {label: key for label, key in metric_labels.items() if key in frame}
    selected_metric = st.selectbox("Comparison metric", list(metric_choices))
    metric = metric_choices[selected_metric]
    _metric_columns(frame, metric)
    display_columns = [
        value
        for value in [
            "model_name",
            "ndcg",
            "ndcg_ci_low",
            "ndcg_ci_high",
            "coverage",
            "novelty",
            "long_tail_exposure",
            "latency_p95_ms",
        ]
        if value in frame.columns
    ]
    display_frame = (
        frame[display_columns]
        .sort_values(metric, ascending=False)
        .rename(
            columns={
                "model_name": "Model",
                "ndcg": "NDCG",
                "ndcg_ci_low": "NDCG CI low",
                "ndcg_ci_high": "NDCG CI high",
                "coverage": "Catalogue coverage",
                "novelty": "Novelty",
                "long_tail_exposure": "Long-tail exposure",
                "latency_p95_ms": "P95 latency (ms)",
            }
        )
    )
    if "Model" in display_frame:
        display_frame["Model"] = display_frame["Model"].map(_friendly_model_name)
    st.dataframe(
        display_frame,
        width="stretch",
        hide_index=True,
    )
    chart = frame[["model_name", metric]].dropna().drop_duplicates("model_name")
    if not chart.empty:
        chart["model_name"] = chart["model_name"].map(_friendly_model_name)
        st.bar_chart(chart.set_index("model_name"))
    st.caption(
        "Provenance: metrics are loaded from executed experiment artifacts; no values are fabricated."
    )

    st.subheader("Diversity / relevance trade-off")
    tradeoff = data.diversity_tradeoff()
    if tradeoff is None:
        st.info("The Phase 9 diversity trade-off artifact is unavailable.")
    else:
        base = tradeoff.get("base_evaluation", {}).get("metrics", {})
        reranked = tradeoff.get("reranked_evaluation", {}).get("metrics", {})
        comparison = pd.DataFrame({"base_sequential": base, "mmr_exposure": reranked}).T
        columns = [
            value
            for value in ["ndcg", "coverage", "novelty", "long_tail_exposure"]
            if value in comparison.columns
        ]
        readable_columns = {
            "ndcg": "NDCG",
            "coverage": "Catalogue coverage",
            "novelty": "Novelty",
            "long_tail_exposure": "Long-tail exposure",
        }
        comparison.index = ["Base session model", "Diversity-aware reranker"]
        st.dataframe(comparison[columns].rename(columns=readable_columns), width="stretch")
        sensitivity = tradeoff.get("mmr_lambda_sensitivity", {})
        if isinstance(sensitivity, dict) and sensitivity:
            sensitivity_frame = pd.DataFrame.from_dict(sensitivity, orient="index")
            sensitivity_frame.index.name = "mmr_lambda"
            sensitivity_frame = sensitivity_frame.reset_index()
            sensitivity_frame["mmr_lambda"] = pd.to_numeric(
                sensitivity_frame["mmr_lambda"], errors="coerce"
            )
            st.caption("MMR sensitivity from the executed Phase 9 experiment")
            st.dataframe(
                sensitivity_frame.rename(
                    columns={
                        "mmr_lambda": "Diversity / relevance balance",
                        "ndcg": "NDCG",
                        "recall": "Recall",
                        "intra_list_diversity": "List diversity",
                        "novelty": "Novelty",
                        "serendipity": "Serendipity",
                        "long_tail_exposure": "Long-tail exposure",
                    }
                ),
                width="stretch",
                hide_index=True,
            )
            chart_columns = [
                value
                for value in ["ndcg", "intra_list_diversity", "serendipity", "long_tail_exposure"]
                if value in sensitivity_frame
            ]
            st.line_chart(
                sensitivity_frame.set_index("mmr_lambda")[chart_columns].rename(
                    columns={
                        "ndcg": "NDCG",
                        "intra_list_diversity": "List diversity",
                        "serendipity": "Serendipity",
                        "long_tail_exposure": "Long-tail exposure",
                    }
                )
            )

    st.subheader("Cohort analysis")
    cohorts = data.cohort_table()
    if cohorts.empty:
        st.info("No cohort metrics are available.")
    else:
        selected_cohort = st.selectbox("Cohort", sorted(cohorts["cohort"].unique()))
        cohort_frame = cohorts[cohorts["cohort"] == selected_cohort].rename(
            columns={
                "model_name": "Model",
                "cohort": "User cohort",
                "precision": "Precision",
                "recall": "Recall",
                "map": "MAP",
                "mrr": "MRR",
                "ndcg": "NDCG",
                "hit_rate": "Hit rate",
            }
        )
        if "Model" in cohort_frame:
            cohort_frame["Model"] = cohort_frame["Model"].map(_friendly_model_name)
        st.dataframe(cohort_frame, width="stretch", hide_index=True)

    st.subheader("Dataset and data quality")
    summary = data.dataset_summary()
    if not summary:
        st.info("No dataset-quality artifacts are available.")
    else:
        eda = summary.get("eda", {})
        quality = summary.get("quality", {})
        columns = st.columns(4)
        columns[0].metric(
            "Users", f"{eda.get('users', 'n/a'):,}" if isinstance(eda.get("users"), int) else "n/a"
        )
        columns[1].metric(
            "Items", f"{eda.get('items', 'n/a'):,}" if isinstance(eda.get("items"), int) else "n/a"
        )
        columns[2].metric(
            "Interactions",
            (
                f"{eda.get('interactions', 'n/a'):,}"
                if isinstance(eda.get("interactions"), int)
                else "n/a"
            ),
        )
        columns[3].metric("Quality status", str(quality.get("status", "unavailable")))
        if quality.get("warnings"):
            st.warning("; ".join(str(value) for value in quality["warnings"]))


def render_system(client: SmartRecApiClient, data: DashboardData) -> None:
    """Render live API/stream/cache state and visible warning conditions."""

    st.subheader("Live service health")
    live: dict[str, dict[str, Any] | None] = {}
    for name, method in [
        ("health", client.health),
        ("ready", client.ready),
        ("models", client.models),
    ]:
        try:
            live[name] = method()
        except DashboardApiError as exc:
            live[name] = None
            st.error(f"{name}: {exc}")
    if live["health"]:
        st.success(f"API healthy: {live['health'].get('service')} {live['health'].get('version')}")
    if live["ready"]:
        ready = live["ready"]
        if ready.get("status") == "ready":
            st.success(f"Ready with {_friendly_model_name(ready.get('model_name'))}")
        else:
            st.warning(f"API is not ready: {ready}")

    stream: dict[str, Any] | None = None
    summary: dict[str, Any] | None = None
    monitoring: dict[str, Any] | None = None
    drift: dict[str, Any] | None = None
    try:
        stream = client.stream_status()
        summary = client.metrics_summary()
        monitoring = client.monitoring_snapshot().get("snapshot", {})
        drift = client.monitoring_drift().get("report", {})
    except DashboardApiError as exc:
        st.warning(f"Operational metrics unavailable: {exc}")
    if stream:
        columns = st.columns(4)
        columns[0].metric("Published", stream.get("published", "n/a"))
        columns[1].metric("Processed", stream.get("processed", "n/a"))
        columns[2].metric("Pending", stream.get("pending", "n/a"))
        columns[3].metric("Dead letters", stream.get("dead_lettered", "n/a"))
        if stream.get("dead_lettered", 0) or stream.get("errors", 0):
            st.warning("Stream errors or dead letters require investigation.")
        if stream.get("pending", 0) > 10_000:
            st.warning("Stream backlog exceeds the dashboard warning threshold.")
        with st.expander("Developer diagnostics · stream details"):
            st.json(stream)
    if summary:
        columns = st.columns(4)
        columns[0].metric("Users", summary.get("users", "n/a"))
        columns[1].metric("Interactions", summary.get("interactions", "n/a"))
        columns[2].metric("Cache hit rate", f"{summary.get('cache_hit_rate', 0):.2%}")
        columns[3].metric("Active recommender", _friendly_model_name(summary.get("model_version")))
    if monitoring:
        st.subheader("Recommendation health")
        columns = st.columns(5)
        coverage = monitoring.get("catalogue_coverage")
        columns[0].metric(
            "Catalogue coverage", f"{float(coverage):.2%}" if coverage is not None else "n/a"
        )
        columns[1].metric(
            "Top-10 exposure", f"{float(monitoring.get('top_10_exposure_share', 0)):.2%}"
        )
        columns[2].metric("P95 latency", f"{monitoring.get('latency_p95_ms', 'n/a')} ms")
        columns[3].metric("Error rate", f"{float(monitoring.get('error_rate', 0)):.2%}")
        columns[4].metric("Health status", str(monitoring.get("status", "n/a")))
        requests_seen = int(monitoring.get("recommendation_requests", 0) or 0)
        coverage_value = float(coverage or 0.0)
        exposure_value = float(monitoring.get("top_10_exposure_share", 0) or 0.0)
        if requests_seen < 50:
            st.info(
                "Low-traffic warm-up: coverage and exposure are unstable with fewer than 50 "
                "recommendation requests. Run `make stream` or interact with the dashboard "
                "before interpreting these signals."
            )
        elif coverage_value < 0.05 or exposure_value > 0.90:
            st.warning(
                "Popularity concentration warning: catalogue coverage is low or top-10 "
                "exposure is high. Review the diversity/long-tail reranking trade-off and "
                "increase exploration before production use."
            )
        if monitoring.get("alerts"):
            st.warning("; ".join(str(alert.get("message")) for alert in monitoring["alerts"]))
        with st.expander("Developer diagnostics · recommendation health"):
            st.json(monitoring)
    if drift:
        st.subheader("Feature drift")
        drift_status = drift.get("status", "unavailable")
        if drift_status == "drift_detected":
            st.warning(f"Drift detected across {len(drift.get('alerts', []))} monitored signals.")
        elif drift_status == "no_drift":
            st.success("No configured statistical drift threshold has been exceeded.")
        elif drift_status == "insufficient_data":
            st.info("Not enough recent traffic is available for drift detection yet.")
        elif drift_status == "unavailable":
            st.info("Drift monitoring is not available for this deployment.")
        else:
            st.info(f"Drift status: {_humanize(drift_status)}")
        with st.expander("Developer diagnostics · drift report"):
            st.json(drift)
    with st.expander("Developer diagnostics · model registry"):
        st.json(live.get("models") or {"available": False})
    st.caption(f"Local report artifacts discovered: {len(data.artifact_paths())}")


def main() -> None:
    st.set_page_config(page_title="SmartRec AI", page_icon="🎯", layout="wide")
    st.markdown(
        """
        <div class="smartrec-hero">
            <div class="smartrec-eyebrow">RECOMMENDATION INTELLIGENCE PLATFORM</div>
            <div class="smartrec-title">SmartRec AI</div>
            <div class="smartrec-subtitle">Two-stage movie recommendation using session transitions, catalogue metadata, and list-level MMR exposure control.</div>
            <div class="smartrec-chips">
                <span>Hybrid retrieval</span><span>Context-aware</span><span>Explainable</span><span>Diversity-aware</span>
            </div>
        </div>
        <style>
            .smartrec-hero {
                padding: 1.4rem 1.6rem 1.25rem;
                margin: 0 0 1.2rem;
                border: 1px solid rgba(130, 160, 255, .24);
                border-radius: 18px;
                background: radial-gradient(circle at 90% 0%, rgba(255, 92, 99, .20), transparent 42%), linear-gradient(135deg, rgba(33, 41, 74, .96), rgba(18, 22, 37, .98));
                box-shadow: 0 16px 40px rgba(0, 0, 0, .20);
            }
            .smartrec-eyebrow { color: #aab9ff; font-size: .72rem; font-weight: 700; letter-spacing: .16em; }
            .smartrec-title { color: #f7f8ff; font-size: clamp(2.2rem, 5vw, 4rem); font-weight: 800; letter-spacing: -.055em; line-height: 1; margin-top: .45rem; }
            .smartrec-subtitle { color: #c5cbe0; font-size: 1rem; max-width: 760px; margin-top: .7rem; line-height: 1.5; }
            .smartrec-chips { display: flex; flex-wrap: wrap; gap: .45rem; margin-top: 1rem; }
            .smartrec-chips span { color: #e6e9ff; border: 1px solid rgba(173, 187, 255, .28); border-radius: 999px; padding: .28rem .65rem; font-size: .75rem; background: rgba(120, 135, 255, .10); }
        </style>
        """,
        unsafe_allow_html=True,
    )
    data = DashboardData(ROOT)
    try:
        client = _api_client()
    except DashboardApiError as exc:
        with st.sidebar:
            st.header("Control plane")
            st.error("Recommendation API is not configured")
            st.caption(str(exc))
            st.markdown("**Data policy**")
            st.caption(
                "Dashboard charts read executed report artifacts. Missing experiments remain visibly unavailable."
            )
        st.error(str(exc))
        render_analytics(data)
        return
    with st.sidebar:
        st.header("Control plane")
        if getattr(client, "is_local_demo", False):
            st.info("Demo mode · built-in MovieLens catalogue")
        else:
            st.success("Recommendation service connected")
        with st.expander("Connection details"):
            st.code(client.base_url)
        if st.button("Refresh dashboard"):
            st.cache_data.clear()
            st.rerun()
        st.markdown("**Data policy**")
        st.caption(
            "Dashboard charts read executed report artifacts. Missing experiments remain visibly unavailable."
        )

    user_tab, analytics_tab, system_tab = st.tabs(
        ["User experience", "Research analytics", "System"]
    )
    with user_tab:
        render_user_view(client)
    with analytics_tab:
        render_analytics(data)
    with system_tab:
        render_system(client, data)


if __name__ == "__main__":
    main()
