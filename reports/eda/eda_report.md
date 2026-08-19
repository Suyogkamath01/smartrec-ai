# MovieLens 25M exploratory analysis

This report is generated from the validated native MovieLens tables. It does not infer clicks, purchases, devices, or sessions, which are outside the native benchmark and will be handled by a separate event-simulation track.

## Data-quality gate

- Validation status: **passed**
- Errors: 0
- Warnings: 1

## Key statistics

- `users`: `162541`
- `items`: `59047`
- `interactions`: `25000095`
- `sparsity`: `0.9973951609474271`
- `rating_mean`: `3.5338544845581055`
- `rating_median`: `3.5`
- `rating_std`: `1.0607439279556274`
- `user_activity_mean`: `153.80793153727367`
- `user_activity_median`: `71.0`
- `user_activity_p95`: `554.0`
- `item_activity_mean`: `423.3931444442563`
- `item_activity_median`: `6.0`
- `item_activity_p95`: `1503.3999999999942`
- `items_with_one_interaction`: `10298`
- `items_with_at_most_five_interactions`: `28840`
- `tag_rows`: `1093360`
- `movies_with_tags`: `45251`
- `metadata_completeness`: `1.0`
- `min_timestamp_utc`: `1995-01-09T11:46:49+00:00`
- `max_timestamp_utc`: `2019-11-21T09:15:03+00:00`

## Interpretation and modelling decisions

- The user-item matrix is sparse, so later recommenders will use sparse representations and evaluate cold/sparse users separately.
- The popularity curve is expected to be long-tailed; popularity-only baselines are necessary, but coverage, novelty, and long-tail exposure must also be measured.
- Ratings are timestamped, so all evaluation splits will be chronological and user history will be truncated at the split boundary.
- Genres and tags provide content signals for cold-start and hybrid models, while metadata completeness will be reported rather than assumed.
- Native MovieLens has no session identifiers or device context; those features will only enter through a clearly labelled simulated-event experiment.

## Figures

- [Rating distribution](rating_distribution.png)
- [Activity distributions](activity_distributions.png)
- [Item popularity long tail](item_popularity_long_tail.png)
- [Temporal trends](temporal_trends.png)
- [Genre distribution](genre_distribution.png)
