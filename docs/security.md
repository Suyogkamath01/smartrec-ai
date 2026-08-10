# Security controls and threat model

Phase 14 makes the service security posture explicit. The default API has:

- strict Pydantic schemas and bounded request IDs;
- request-size enforcement from `Content-Length`, fixed-window rate limiting,
  request timeouts, and generic internal-error responses;
- explicit trusted-host validation and configurable CORS origins;
- `nosniff`, clickjacking, referrer, permissions, and no-store response headers;
- non-root API/dashboard containers with dropped Linux capabilities and
  `no-new-privileges` in Compose;
- dependency scanning with `pip-audit` and Python static scanning with Bandit;
- no secrets in source; deployment values belong in environment/secret-manager
  configuration.

API authentication is configurable without changing route code. Set
`security.require_api_key: true` (or use `project.environment: production`) and
provide `SMARTREC_API_KEY` through the environment or a secret manager. Health,
readiness, and Prometheus metrics remain unauthenticated for orchestration; all
other routes require `X-API-Key`. The demo deliberately leaves this off so it
can run without credentials.

## Artifact trust boundary

The research models currently use Python pickle because the model interface
supports heterogeneous scikit-learn, FAISS, and custom recommender objects.
Pickle is executable deserialization and must never consume an untrusted file.
SmartRec AI therefore treats the local model directory as a trusted deployment
boundary, records SHA-256 checksums in the model registry, and requires an
operator to verify a promoted artifact before serving it. Strict production
mode rejects an unregistered or checksum-mismatched artifact rather than
silently serving it. A production system
should prefer a safer format per model family (for example, TorchScript,
ONNX, or a restricted state-dict format) and keep pickle disabled for
unverified uploads.

Dataset acquisition accepts HTTPS only. The configured API bind address is
`0.0.0.0` because the container needs to receive traffic through its ingress;
trusted hosts, ingress policy, and network controls remain deployment
responsibilities.

## CI security gates

```bash
make security-scan
```

The scan is intentionally allowed to report and require review of narrowly
scoped exceptions such as trusted local pickle loading and Git metadata lookup.
The exceptions are code-local and documented here; arbitrary shell execution,
dynamic URLs, and unvalidated user-controlled deserialization are not allowed.
