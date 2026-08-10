# Research readiness scorecard

SmartRec includes a generated evidence gate so the dashboard and dissertation
do not depend on manually copied numbers. Run:

```bash
make research-scorecard
```

The command writes:

- [`reports/research_scorecard.json`](../reports/research_scorecard.json) — machine-readable evidence and provenance summary;
- [`reports/research_scorecard.md`](../reports/research_scorecard.md) — a concise human-readable hand-off.

The scorecard checks that the repository contains readable artifacts for:

- baseline and paired statistical comparisons;
- diversity/relevance trade-offs;
- repeated-seed stability;
- API latency benchmarking;
- reproducibility auditing;
- evaluation, research, experiment-lineage, reproducibility, and responsible-AI documentation.

It deliberately reports limitations rather than converting missing online
experiments into an inflated score. The bounded MovieLens sample supports a
defensible offline research claim; it does not prove online user impact,
demographic fairness, or multi-replica production scalability.

## How to use it in the dissertation

Use the generated artifact as an appendix table and cite the exact run scope:
chronological user-last split, rating threshold, seed set, dataset checksum,
model artifacts, and p95 serving budget. Pair the offline findings with a
future online interleaving or A/B experiment only after consent and privacy
review.
