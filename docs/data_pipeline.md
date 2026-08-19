# Data pipeline

## Dataset choice

The primary benchmark is [MovieLens 25M](https://grouplens.org/datasets/movielens/25m/), downloaded from the official GroupLens-hosted archive. It is reproducible, large enough to expose sparsity and popularity bias, timestamped for leakage-aware evaluation, and includes titles, genres, and tags for content-based and hybrid models.

The native dataset contains ratings and tags, not clicks, purchases, devices, or sessions. SmartRec AI keeps those native experiments separate from a later, explicitly labelled event-normalisation/simulation track.

## Acquisition and provenance

```bash
make install
make download-data
```

The downloader:

- downloads to a `.part` file and atomically renames on success;
- records archive and extracted-file SHA-256 checksums;
- rejects ZIP path traversal entries;
- verifies an optional configured checksum;
- writes `data/manifests/movielens-25m.json`.

The executed Phase 2 acquisition recorded archive SHA-256:

`8b21cfb7eb1706b4ec0aac894368d90acf26ebdfb6aced3ebd4ad5bd1eb9c6aa`

## Validation

```bash
make validate-data
```

Validation checks required columns, missingness, duplicate interaction rows, rating range, invalid timestamps, duplicate item identifiers, orphan item references, and user/item cardinality. It emits `reports/data_quality_report.json` with errors and warnings instead of silently cleaning the source.

The executed run passed with:

- 25,000,095 ratings
- 162,541 users
- 59,047 rated items
- 1,093,360 tags
- 0 duplicate rating rows
- 0 invalid timestamps
- 99.7395% user–item sparsity warning

## Temporal split

```bash
make preprocess
```

`temporal_user_last_split` stably sorts each user’s interactions by timestamp and item ID, retains a configurable minimum training history, and assigns each user’s latest eligible interactions to validation and test. The implementation asserts that no training timestamp is later than an evaluation timestamp for the same user.

The executed full-data split produced:

| Split | Rows |
| --- | ---: |
| Train | 17,362,394 |
| Validation | 2,573,618 |
| Test | 5,064,083 |

Artifacts are written to `data/processed/splits/` and are ignored by Git because they are generated data.

## EDA

```bash
make eda
```

The script and [notebook](../notebooks/01_data_quality_and_eda.ipynb) generate rating distribution, user/item activity, long-tail popularity, temporal trends, and genre imbalance plots with written interpretations. The current output is under `reports/eda/`.

## Lightweight demo data

```bash
make sample-data
```

This creates a deterministic, bounded sample from the downloaded archive using `configs/demo.yaml`. It records row counts and checksums in `data/sample/movielens-25m/sample_manifest.json` and is intended for CPU demonstrations and tests, not for replacing the full benchmark in reported experiments.
