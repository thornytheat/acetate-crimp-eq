from __future__ import annotations

from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from typing import Any
from urllib.parse import urlparse

from acetate_crimp_eq.flake_ingest.contracts import CycleWindow
from acetate_crimp_eq.tow_registry.contracts import (
    IdempotencyConflictError,
    OptimisticLockConflictError,
    ShardNotFoundError,
)

from .pipeline import AcetateCrimpPipeline

ROUTES_MANIFEST: list[dict[str, str]] = [
    {"method": "GET", "path": "/healthz", "summary": "Service and SQLite WAL liveness check"},
    {"method": "GET", "path": "/routes", "summary": "List available HTTP endpoints"},
    {"method": "POST", "path": "/acetate/crimp/align", "summary": "Align and commit crimper spindle micro-batch"},
    {"method": "GET", "path": "/acetate/registry", "summary": "Inspect recipe heads, receipts, and shard ledger"},
    {"method": "POST", "path": "/acetate/shards/retract", "summary": "Retract faulty cabinet shard and roll back"},
    {"method": "POST", "path": "/acetate/rules", "summary": "Register recipe profile or update cabinet judge bounds"},
]


class AcetateHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True

    def __init__(self, server_address: tuple[str, int], pipeline: AcetateCrimpPipeline) -> None:
        self.pipeline = pipeline
        super().__init__(server_address, AcetateRequestHandler)


class AcetateRequestHandler(BaseHTTPRequestHandler):
    server: AcetateHTTPServer

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, status: int, body: dict[str, Any]) -> None:
        payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def _read_json_body(self) -> dict[str, Any]:
        length_hdr = self.headers.get("Content-Length", "0")
        try:
            length = int(length_hdr)
        except ValueError as exc:
            raise ValueError("Invalid Content-Length header") from exc
        if length < 0 or length > 10 * 1024 * 1024:
            raise ValueError("Request payload size out of bounds")
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Malformed JSON body: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError("JSON body must be an object")
        return parsed

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        route = parsed.path.rstrip("/") or "/"
        if route == "/healthz":
            summary = self.server.pipeline.registry.summary(recent_limit=1)
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "service": "acetate_crimp_eq",
                    "journal_mode": summary.journal_mode,
                    "recipe_versions": list(summary.recipe_versions),
                },
            )
            return

        if route == "/routes":
            self._send_json(HTTPStatus.OK, {"routes": ROUTES_MANIFEST})
            return

        if route == "/acetate/registry":
            summary = self.server.pipeline.registry.summary(recent_limit=20)
            self._send_json(HTTPStatus.OK, asdict(summary))
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "route_not_found", "path": route})

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        route = parsed.path.rstrip("/") or "/"
        try:
            body = self._read_json_body()
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_request", "detail": str(exc)})
            return

        try:
            if route == "/acetate/crimp/align":
                self._handle_align(body)
                return
            if route == "/acetate/shards/retract":
                self._handle_retract(body)
                return
            if route == "/acetate/rules":
                self._handle_rules(body)
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "route_not_found", "path": route})
        except IdempotencyConflictError as exc:
            self._send_json(HTTPStatus.CONFLICT, {"error": "idempotency_conflict", "detail": str(exc)})
        except OptimisticLockConflictError as exc:
            self._send_json(HTTPStatus.CONFLICT, {"error": "optimistic_lock_conflict", "detail": str(exc)})
        except ShardNotFoundError as exc:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "shard_not_found", "detail": str(exc)})
        except (KeyError, ValueError, TypeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "validation_error", "detail": str(exc)})

    def _handle_align(self, body: dict[str, Any]) -> None:
        batch_id = str(body.get("batch_id", "")).strip()
        if not batch_id:
            raise ValueError("batch_id is required")
        readings = body.get("readings")
        if not isinstance(readings, list) or not readings:
            raise ValueError("readings must be a non-empty list")

        window_obj = None
        if "window" in body and body["window"] is not None:
            w = body["window"]
            window_obj = CycleWindow(
                window_id=str(w.get("window_id", "api-window")),
                start_ms=int(w["start_ms"]),
                end_ms=int(w["end_ms"]),
                grace_late_ms=int(w.get("grace_late_ms", 0)),
            )

        expected_rev = body.get("expected_revision")
        if expected_rev is not None:
            expected_rev = int(expected_rev)

        outcome = self.server.pipeline.align_and_commit_batch(
            batch_id=batch_id,
            raw_readings=readings,
            recipe_version=body.get("recipe_version"),
            window=window_obj,
            micro_batch_size=int(body.get("micro_batch_size", 8)),
            expected_revision=expected_rev,
            verify_parity=bool(body.get("verify_parity", False)),
        )
        self._send_json(HTTPStatus.OK, outcome)

    def _handle_retract(self, body: dict[str, Any]) -> None:
        shard_id = str(body.get("shard_id", "")).strip()
        if not shard_id:
            raise ValueError("shard_id is required")
        reason = str(body.get("reason", "api_shard_retraction")).strip()
        outcome = self.server.pipeline.retract_shard_and_rollback(shard_id=shard_id, reason=reason)
        self._send_json(HTTPStatus.OK, outcome)

    def _handle_rules(self, body: dict[str, Any]) -> None:
        outcome = self.server.pipeline.update_rules(body)
        self._send_json(HTTPStatus.OK, outcome)


def create_server(
    host: str = "127.0.0.1",
    port: int = 8080,
    db_path: str = ":memory:",
    config_dir: str | None = None,
) -> AcetateHTTPServer:
    pipeline = AcetateCrimpPipeline(db_path=db_path, config_dir=config_dir)
    return AcetateHTTPServer((host, port), pipeline)
