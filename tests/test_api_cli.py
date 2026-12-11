from __future__ import annotations

import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
from urllib import error as urllib_error
from urllib import request as urllib_request

from acetate_crimp_eq.cli import main as cli_main
from acetate_crimp_eq.elastic_parity import generate_synthetic_spindle_batch
from acetate_crimp_eq.http_api import create_server
from acetate_crimp_eq.pipeline import AcetateCrimpPipeline


def _http_json(url: str, method: str = "GET", payload: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib_request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib_request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib_error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


class TestApiAndCli(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = str(Path(self.tmp_dir.name) / "api_registry.sqlite")
        self.server = create_server(host="127.0.0.1", port=0, db_path=self.db_path)
        self.port = self.server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(
            target=self.server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        )
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.server.pipeline.close()
        self.thread.join(timeout=2)
        self.tmp_dir.cleanup()

    def test_healthz_and_routes_endpoints(self) -> None:
        code, health = _http_json(f"{self.base_url}/healthz")
        self.assertEqual(code, 200)
        self.assertEqual(health["status"], "ok")
        self.assertEqual(health["journal_mode"], "wal")

        code_r, routes = _http_json(f"{self.base_url}/routes")
        self.assertEqual(code_r, 200)
        paths = {item["path"] for item in routes["routes"]}
        self.assertIn("/acetate/crimp/align", paths)
        self.assertIn("/acetate/shards/retract", paths)

    def test_align_registry_and_idempotent_replay_over_http(self) -> None:
        readings = [r.to_payload() for r in generate_synthetic_spindle_batch(16, seed=77)]
        body = {
            "batch_id": "http-batch-01",
            "recipe_version": "acet-v2.1",
            "micro_batch_size": 4,
            "verify_parity": True,
            "readings": readings,
        }
        code1, res1 = _http_json(f"{self.base_url}/acetate/crimp/align", method="POST", payload=body)
        self.assertEqual(code1, 200)
        self.assertFalse(res1["replayed"])
        self.assertTrue(res1["result"]["five_state_parity"]["passed"])

        code2, res2 = _http_json(f"{self.base_url}/acetate/crimp/align", method="POST", payload=body)
        self.assertEqual(code2, 200)
        self.assertTrue(res2["replayed"])
        self.assertEqual(res2["revision"], res1["revision"])

        code_reg, reg = _http_json(f"{self.base_url}/acetate/registry")
        self.assertEqual(code_reg, 200)
        self.assertEqual(reg["total_receipts"], 1)

    def test_retract_shard_rolls_back_state_cleanly_matching_uncontaminated_run(self) -> None:
        readings = generate_synthetic_spindle_batch(16, seed=105)
        code, aligned = _http_json(
            f"{self.base_url}/acetate/crimp/align",
            method="POST",
            payload={"batch_id": "http-rb-01", "readings": [r.to_payload() for r in readings]},
        )
        self.assertEqual(code, 200)
        retract_id = aligned["result"]["shards_committed"][0]

        code_ret, ret_res = _http_json(
            f"{self.base_url}/acetate/shards/retract",
            method="POST",
            payload={"shard_id": retract_id, "reason": "cal_offset"},
        )
        self.assertEqual(code_ret, 200)
        self.assertEqual(ret_res["retraction"]["new_revision"], 2)

        # Verify rollback state matches a fresh pipeline that never received retract_id.
        clean_pipe = AcetateCrimpPipeline(db_path=":memory:")
        try:
            clean_readings = [r for r in readings if r.shard_id != retract_id]
            clean_out = clean_pipe.align_and_commit_batch("clean-only", clean_readings)
            rolled_w = ret_res["head_state"]["weights"]
            clean_w = clean_out["result"]["weights"]
            for rw, cw in zip(rolled_w, clean_w):
                self.assertAlmostEqual(rw, cw, places=6)
        finally:
            clean_pipe.close()

    def test_http_conflict_codes_for_idempotency_and_optimistic_lock(self) -> None:
        readings = [r.to_payload() for r in generate_synthetic_spindle_batch(8, seed=12)]
        _http_json(
            f"{self.base_url}/acetate/crimp/align",
            method="POST",
            payload={"batch_id": "dup-id", "readings": readings},
        )
        code_idem, err_idem = _http_json(
            f"{self.base_url}/acetate/crimp/align",
            method="POST",
            payload={"batch_id": "dup-id", "readings": readings[:-1]},
        )
        self.assertEqual(code_idem, 409)
        self.assertEqual(err_idem["error"], "idempotency_conflict")

        code_lock, err_lock = _http_json(
            f"{self.base_url}/acetate/crimp/align",
            method="POST",
            payload={"batch_id": "stale-rev", "readings": readings, "expected_revision": 0},
        )
        self.assertEqual(code_lock, 409)
        self.assertEqual(err_lock["error"], "optimistic_lock_conflict")

    def test_rules_endpoint_updates_bounds_and_registers_profile(self) -> None:
        payload = {
            "jam_detection": {"pressure_spike_kpa": 370.0},
            "recipe_profile": {
                "recipe_version": "acet-v2.3",
                "label": "Custom 2.3",
                "center": {
                    "dope_viscosity_pa_s": 54.0,
                    "stuffer_back_pressure_kpa": 195.0,
                    "steam_chamber_temp_c": 109.0,
                    "draw_tension_cn": 13.5,
                    "denier_per_filament": 2.4,
                    "crimp_freq_per_cm": 13.0,
                },
                "scale": {
                    "dope_viscosity_pa_s": 6.0,
                    "stuffer_back_pressure_kpa": 22.0,
                    "steam_chamber_temp_c": 4.0,
                    "draw_tension_cn": 2.5,
                    "denier_per_filament": 0.5,
                    "crimp_freq_per_cm": 1.9,
                },
                "initial_weights": [0.2, 0.3, -0.1, 0.25, -0.25, 0.4],
                "initial_bias": 50.0,
            },
        }
        code, out = _http_json(f"{self.base_url}/acetate/rules", method="POST", payload=payload)
        self.assertEqual(code, 200)
        self.assertIn("acet-v2.3", out["active_recipe_versions"])
        self.assertEqual(out["jam_pressure_spike_kpa"], 370.0)

    def test_cli_demo_and_fault_replay_commands(self) -> None:
        buf_demo = io.StringIO()
        with patch("sys.stdout", buf_demo):
            rc_demo = cli_main(["demo"])
        self.assertEqual(rc_demo, 0)
        demo_data = json.loads(buf_demo.getvalue())
        self.assertTrue(demo_data["idempotent_replay_verified"])

        buf_fault = io.StringIO()
        with patch("sys.stdout", buf_fault):
            rc_fault = cli_main(["fault-replay"])
        self.assertEqual(rc_fault, 0)
        fault_data = json.loads(buf_fault.getvalue())
        self.assertTrue(fault_data["idempotency_conflict_blocked"])
        self.assertTrue(fault_data["optimistic_lock_conflict_blocked"])
        self.assertTrue(fault_data["five_state_parity"]["passed"])

    def test_cli_bench_command_outputs_metrics(self) -> None:
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            rc = cli_main(["bench", "--spindles", "100", "--batch-size", "10", "--rounds", "2"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertTrue(data["five_state_passed"])
        self.assertGreater(data["throughput_spindles_per_sec"], 0.0)
        self.assertGreater(data["peak_kb"], 0.0)


if __name__ == "__main__":
    unittest.main()
