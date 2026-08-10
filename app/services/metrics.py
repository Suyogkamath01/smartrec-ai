"""Low-cardinality Prometheus metrics shared by middleware and services."""

from prometheus_client import Counter, Gauge, Histogram

REQUEST_COUNT = Counter(
    "smartrec_http_requests_total", "HTTP requests received", ["method", "route", "status"]
)
ERROR_COUNT = Counter("smartrec_http_errors_total", "HTTP errors returned", ["kind"])
RECOMMENDATION_COUNT = Counter(
    "smartrec_recommendations_total", "Recommendation requests served", ["surface", "model"]
)
EVENT_COUNT = Counter("smartrec_events_total", "Accepted online events", ["kind", "event_type"])
CACHE_COUNT = Counter(
    "smartrec_cache_operations_total", "Recommendation cache operations", ["result"]
)
CACHE_ENTRIES = Gauge("smartrec_cache_entries", "Current recommendation cache entries")
CACHE_HIT_RATE = Gauge("smartrec_cache_hit_rate", "Recommendation cache hit rate")
RATE_LIMIT_KEYS = Gauge("smartrec_rate_limit_keys", "Tracked local rate-limit keys")
STREAM_PENDING = Gauge("smartrec_stream_pending", "Events pending in the online stream")
REQUEST_LATENCY = Histogram(
    "smartrec_http_request_duration_seconds",
    "HTTP request duration in seconds",
    ["method", "route"],
)
STREAM_PUBLISHED = Counter(
    "smartrec_stream_events_published_total",
    "Interaction events published to the online stream",
    ["event_type"],
)
STREAM_PROCESSED = Counter(
    "smartrec_stream_events_processed_total",
    "Interaction events applied by the online consumer",
    ["event_type"],
)
STREAM_ERRORS = Counter("smartrec_stream_errors_total", "Online stream consumer errors")
STREAM_DEAD_LETTERS = Counter(
    "smartrec_stream_dead_letters_total", "Events moved past bounded retries"
)
STREAM_REFRESHES = Counter(
    "smartrec_recommendation_refresh_triggers_total",
    "Coalesced user/session recommendation refresh triggers",
)
