from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
import sys
from typing import Sequence

from .http_api import create_server
from .pipeline import AcetateCrimpPipeline
from .tow_registry.contracts import ShardNotFoundError, ShardScopeAmbiguousError


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="acetate_crimp_eq",
        description="Cellulose diacetate tow crimping elasticity micro-batch alignment CLI",
    )
    parser.add_argument(
        "--config-dir",
        default=None,
        help="Optional path to directory containing crimper_spec.json and tow_bounds.json",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo_p = sub.add_parser("demo", help="Run end-to-end crimper alignment demo with five-state parity check")
    demo_p.add_argument("--db", default=":memory:", help="SQLite registry path (default: :memory:)")

    bench_p = sub.add_parser("bench", help="Run O(N) throughput, P95 latency, and tracemalloc memory benchmark")
    bench_p.add_argument("--spindles", type=int, default=600, help="Number of spindles per round")
    bench_p.add_argument("--batch-size", type=int, default=16, help="Micro-batch size")
    bench_p.add_argument("--rounds", type=int, default=5, help="Benchmark measurement rounds")
    bench_p.add_argument("--recipe", default="acet-v2.1", help="Recipe version to benchmark")

    fault_p = sub.add_parser(
        "fault-replay",
        help="Replay large-offset series, idempotency conflict, optimistic lock, and shard retraction rollback",
    )
    fault_p.add_argument("--db", default=":memory:", help="SQLite registry path (default: :memory:)")

    retract_p = sub.add_parser(
        "retract",
        help="Atomically retract a batch/box-scoped faulty shard and roll back elastic weights",
    )
    retract_p.add_argument("--db", default=":memory:", help="SQLite registry path (default: :memory:)")
    retract_p.add_argument("--shard", "--shard-id", dest="shard_id", default=None,
                           help="Shard number (bare ids must be globally unique)")
    retract_p.add_argument("--batch-id", "--batch", dest="batch_id", default=None,
                           help="Owning batch id; required to disambiguate same-number shards")
    retract_p.add_argument("--cabinet-id", "--cabinet", "--box-id", dest="cabinet_id", default=None,
                           help="Cabinet/box position (箱位) of the faulty shard")
    retract_p.add_argument("--reason", default="cli_shard_retraction", help="Retraction reason")
    retract_p.add_argument(
        "--targets-json", default=None,
        help="JSON array of {shard_id,batch_id,cabinet_id} targets for one atomic bulk retraction",
    )

    serve_p = sub.add_parser("serve", help="Start stdlib HTTP API server")
    serve_p.add_argument("--host", default="0.0.0.0", help="Bind host address")
    serve_p.add_argument("--port", type=int, default=8080, help="Bind TCP port")
    serve_p.add_argument(
        "--db",
        default=os.environ.get("ACETATE_CRIMP_DB", ":memory:"),
        help="SQLite WAL registry file path",
    )
    return parser


def _emit_json(payload: dict) -> None:
    sys.stdout.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        pipe = AcetateCrimpPipeline(db_path=args.db, config_dir=args.config_dir)
        try:
            _emit_json(pipe.run_demo())
            return 0
        finally:
            pipe.close()

    if args.command == "bench":
        pipe = AcetateCrimpPipeline(db_path=":memory:", config_dir=args.config_dir)
        try:
            report = pipe.parity.run_parity_benchmark(
                spindles=args.spindles,
                batch_size=args.batch_size,
                rounds=args.rounds,
                recipe_version=args.recipe,
            )
            _emit_json(asdict(report))
            return 0 if report.five_state_passed else 1
        finally:
            pipe.close()

    if args.command == "fault-replay":
        pipe = AcetateCrimpPipeline(db_path=args.db, config_dir=args.config_dir)
        try:
            _emit_json(pipe.run_fault_replay())
            return 0
        finally:
            pipe.close()

    if args.command == "retract":
        pipe = AcetateCrimpPipeline(db_path=args.db, config_dir=args.config_dir)
        try:
            if args.targets_json:
                targets = json.loads(args.targets_json)
                if not isinstance(targets, list) or not targets:
                    parser.error("--targets-json must be a non-empty JSON array of targets")
                outcome = pipe.retract_shards_and_rollback(targets, reason=args.reason)
            else:
                if not args.shard_id:
                    parser.error("retract requires --shard (or --targets-json)")
                outcome = pipe.retract_shard_and_rollback(
                    args.shard_id, args.reason, args.batch_id, args.cabinet_id
                )
            _emit_json(outcome)
            return 0
        except (ShardNotFoundError, ShardScopeAmbiguousError, ValueError, TypeError) as exc:
            _emit_json({"error": type(exc).__name__, "detail": str(exc)})
            return 2
        finally:
            pipe.close()

    if args.command == "serve":
        server = create_server(
            host=args.host,
            port=args.port,
            db_path=args.db,
            config_dir=args.config_dir,
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            server.pipeline.close()
        return 0

    parser.error(f"Unsupported command: {args.command}")
    return 2
