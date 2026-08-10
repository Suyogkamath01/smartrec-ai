"""Generate and consume a deterministic online interaction stream."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.main import create_app
from smartrec_ai.config import load_config
from smartrec_ai.streaming import EventGeneratorConfig, InteractionEventGenerator


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/demo.yaml"))
    parser.add_argument("--events", type=int, default=1_000)
    parser.add_argument("--users", type=int, default=100)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()
    if args.events < 0 or args.users < 1:
        raise ValueError("events must be non-negative and users must be positive")

    config = load_config(args.config)
    application = create_app(args.config)
    services = application.state.services
    user_ids = list(range(10_000_000, 10_000_000 + args.users))
    for user_id in user_ids:
        if services.recommender.repository.get_user(user_id) is None:
            services.recommender.create_user(user_id, [], [])
    item_ids = list(getattr(services.recommender.model, "item_ids", []))
    if not item_ids:
        raise RuntimeError("active model has no catalogue items")
    generator = InteractionEventGenerator(
        EventGeneratorConfig(
            seed=config.project.random_seed if args.seed is None else args.seed,
            session_length=config.streaming.generator_session_length,
        )
    )
    events = generator.generate(args.events, user_ids, item_ids)
    published = services.streaming.publish_events(events)
    batch = services.streaming.process_pending()
    report = {
        "backend": config.streaming.backend,
        "seed": generator.config.seed,
        "requested_events": args.events,
        "published": published,
        "processed": len(batch.processed),
        "retried": len(batch.retried),
        "dead_lettered": len(batch.dead_lettered),
        "errors": list(batch.errors),
        "stream_status": services.streaming.status(),
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
