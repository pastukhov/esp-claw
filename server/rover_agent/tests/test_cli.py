"""CLI boundary tests using real adapters and HTTPX MockTransport."""

import asyncio
import base64
import io
import json
import os
import signal
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import httpx

from rover_agent.cli import main


class CLITests(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.clients = []
        self.frames = []
        self.model = {
            "choices": [{"message": {"content": "Room checked"}, "finish_reason": "stop"}],
        }
        self.model_status = 200
        self.stop_status = 200
        self.interrupt = False
        self.on_move = None
        self.base_env = {
            "ROVER_AGENT_ROVER_TOKEN": "fixture-rover-token",
            "ROVER_AGENT_CAMERA_TOKEN": "fixture-camera-token",
        }
        self.agent_env = {
            "ROVER_AGENT_PROVIDER_BASE_URL": "https://model.test/v1",
            "ROVER_AGENT_PROVIDER_MODEL": "fixture-vision",
            "ROVER_AGENT_PROVIDER_API_KEY": "fixture-provider-token",
        }
        self.client_type = httpx.AsyncClient

    def _client(self, **kwargs):
        handler = self.device_request if kwargs.get("trust_env") is False else self.model_request
        client = self.client_type(transport=httpx.MockTransport(handler), **kwargs)
        self.clients.append(client)
        return client

    def invoke(self, args, **extra_env):
        stdout = io.StringIO()
        stderr = io.StringIO()
        with (
            patch.dict(os.environ, self.base_env | extra_env, clear=True),
            patch("rover_agent.composition.httpx.AsyncClient", side_effect=self._client),
            redirect_stdout(stdout),
            redirect_stderr(stderr),
        ):
            try:
                code = main(args)
            except SystemExit as error:
                code = error.code
        self.assertTrue(all(client.is_closed for client in self.clients))
        return code, stdout.getvalue(), stderr.getvalue()

    def device_request(self, request):
        if request.url.host == "wave-rover.local":
            self.assertEqual(request.headers["authorization"], "Bearer fixture-rover-token")
        else:
            self.assertEqual(request.url.host, "m5camera.local")
            self.assertEqual(request.headers["authorization"], "Bearer fixture-camera-token")

        if request.method == "GET":
            self.assertEqual(request.url.path, "/capture.jpg")
            self.events.append("capture")
            frame = b"\xff\xd8\xff" + bytes([len(self.frames) + 1]) + b"\xff\xd9"
            self.frames.append(frame)
            return httpx.Response(200, headers={"content-type": "image/jpeg"}, content=frame)

        self.assertEqual(request.url.path, "/mcp")
        payload = json.loads(request.content)
        self.assertEqual(payload["method"], "tools/call")
        call = payload["params"]
        name = call["name"]
        arguments = call["arguments"]
        self.events.append(name)
        if name == "rover.get_status":
            self.assertEqual(arguments, {})
            result = {"ok": True, "state": "idle", "motors": {"left": 0, "right": 0, "emergency_stop": False}}
        elif name == "camera_status":
            self.assertEqual(arguments, {})
            result = {"ok": True, "camera_initialized": True}
        elif name == "rover.move":
            if self.on_move is not None:
                self.on_move()
            self.assertEqual(arguments, {"linear": 0, "angular": 0.2, "duration_ms": 150})
            result = {"ok": True, "action": "move_complete", **arguments}
        else:
            self.assertEqual(name, "rover.stop")
            self.assertEqual(arguments, {})
            if self.stop_status != 200:
                return httpx.Response(self.stop_status, content=b"fixture-rover-token")
            result = {"ok": True, "action": "stopped"}
        return httpx.Response(200, json={
            "jsonrpc": "2.0", "id": payload["id"], "result": {
                "content": [{"type": "text", "text": json.dumps(result)}],
            },
        })

    async def model_request(self, request):
        self.events.append("decide")
        self.assertEqual(str(request.url), "https://model.test/v1/chat/completions")
        self.assertEqual(request.headers["authorization"], "Bearer fixture-provider-token")
        data = json.loads(request.content)
        self.assertEqual(data["model"], "fixture-vision")
        image_part = next(
            part for message in data["messages"] if isinstance(message["content"], list)
            for part in message["content"] if part["type"] == "image_url"
        )
        self.assertEqual(
            image_part["image_url"]["url"],
            f"data:image/jpeg;base64,{base64.b64encode(self.frames[-1]).decode()}",
        )
        if self.interrupt:
            signal.raise_signal(signal.SIGINT)
            await asyncio.Event().wait()
        return httpx.Response(self.model_status, json=self.model)

    def test_help_and_usage_do_not_read_configuration(self):
        code, stdout, stderr = self.invoke(["--help"], ROVER_AGENT_MOTION_ENABLED="invalid-boolean")
        self.assertEqual((code, stderr), (0, ""))
        self.assertIn("look-around", stdout)
        self.assertEqual(self.invoke(["observe"])[0], 2)
        self.assertEqual(self.events, [])
        self.assertEqual(self.clients, [])

    def test_configuration_error_names_field_without_echoing_value(self):
        code, stdout, stderr = self.invoke(["status"], ROVER_AGENT_ROVER_MCP_URL="http://secret@rover.test/mcp")
        self.assertNotEqual(code, 0)
        self.assertEqual(stdout, "")
        self.assertEqual(json.loads(stderr)["error"]["code"], "configuration")
        self.assertIn("ROVER_AGENT_ROVER_MCP_URL", stderr)
        self.assertNotIn("secret", stderr)
        self.assertEqual(self.clients, [])

    def test_status_queries_both_devices_without_image_or_provider(self):
        code, stdout, stderr = self.invoke(["status"])
        self.assertEqual((code, stderr), (0, ""))
        result = json.loads(stdout)
        self.assertEqual(result["rover"]["motors"]["left"], 0)
        self.assertTrue(result["camera"]["camera_initialized"])
        self.assertEqual(self.events, ["rover.get_status", "camera_status"])

    def test_observe_saves_one_explicit_jpeg_and_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "explicit.jpg"
            code, stdout, stderr = self.invoke(["observe", "--output", str(output)])
            self.assertEqual((code, stderr), (0, ""))
            self.assertEqual(output.read_bytes(), self.frames[0])
            self.assertEqual(sorted(Path(directory).iterdir()), [output])
            result = json.loads(stdout)
            self.assertEqual(result["output"], str(output))
            self.assertEqual(result["frame"]["size_bytes"], len(self.frames[0]))
            self.assertNotIn("jpeg", result["frame"])
        self.assertEqual(self.events, ["rover.get_status", "capture"])

    def test_observe_rejects_dangling_symlink_before_request(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "existing.jpg"
            output.symlink_to(Path(directory) / "missing.jpg")
            code, stdout, stderr = self.invoke(["observe", "--output", str(output)])
            self.assertNotEqual(code, 0)
            self.assertEqual(stdout, "")
            self.assertEqual(json.loads(stderr)["error"]["code"], "output_exists")
            self.assertTrue(output.is_symlink())
        self.assertEqual(self.events, [])

    def test_scan_collision_preserves_existing_file_and_prevents_movement(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            existing = output / "frame-04.jpg"
            existing.write_bytes(b"untouched")
            code, stdout, stderr = self.invoke(
                ["look-around", "--output", str(output)], ROVER_AGENT_MOTION_ENABLED="true",
            )
            self.assertNotEqual(code, 0)
            self.assertEqual(stdout, "")
            self.assertEqual(json.loads(stderr)["error"]["code"], "output_exists")
            self.assertEqual(existing.read_bytes(), b"untouched")
            self.assertEqual(sorted(output.iterdir()), [existing])
        self.assertEqual(self.events, [])

    def test_scan_reserves_all_outputs_before_pulses_and_writes_four_distinct_jpegs(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "new"
            names = ["frame-01.jpg", "frame-02.jpg", "frame-03.jpg", "frame-04.jpg"]

            def require_reservations():
                for name in names:
                    with self.assertRaises(FileExistsError):
                        (output / name).open("xb")

            self.on_move = require_reservations
            code, stdout, stderr = self.invoke(
                ["look-around", "--output", str(output)], ROVER_AGENT_MOTION_ENABLED="true",
            )
            self.assertEqual((code, stderr), (0, ""))
            self.assertEqual([path.name for path in sorted(output.iterdir())], names)
            self.assertEqual([(output / name).read_bytes() for name in names], self.frames)
            self.assertEqual(json.loads(stdout)["outputs"], [str(output / name) for name in names])
        self.assertEqual(self.events.count("rover.move"), 3)
        self.assertEqual(self.events[-1], "rover.stop")

    def test_failed_scan_removes_reservations_and_sends_terminal_stop(self):
        with tempfile.TemporaryDirectory() as directory:
            code, stdout, stderr = self.invoke(["look-around", "--output", directory])
            self.assertNotEqual(code, 0)
            self.assertEqual(stdout, "")
            self.assertEqual(json.loads(stderr)["error"]["code"], "motion_guard")
            self.assertEqual(list(Path(directory).iterdir()), [])
        self.assertEqual(self.events, ["rover.get_status", "capture", "rover.stop"])

    def test_run_without_provider_reports_required_environment(self):
        code, stdout, stderr = self.invoke(["run", "--goal", "Check room"])
        self.assertNotEqual(code, 0)
        self.assertEqual(stdout, "")
        self.assertIn("ROVER_AGENT_PROVIDER_BASE_URL", stderr)
        self.assertIn("ROVER_AGENT_PROVIDER_MODEL", stderr)
        self.assertEqual(self.clients, [])

    def test_agent_prints_result_and_sanitizes_provider_http_failure(self):
        code, stdout, stderr = self.invoke(["run", "--goal", "Check room"], **self.agent_env)
        self.assertEqual((code, stderr), (0, ""))
        self.assertEqual(json.loads(stdout)["message"], "Room checked")
        self.assertEqual(self.events, ["rover.get_status", "capture", "decide", "rover.stop"])

        self.model = {"secret": "fixture-provider-token"}
        self.model_status = 503
        code, stdout, stderr = self.invoke(["run", "--goal", "Check room"], **self.agent_env)
        self.assertNotEqual(code, 0)
        self.assertEqual(stdout, "")
        self.assertEqual(json.loads(stderr)["error"]["code"], "provider_http")
        self.assertNotIn("fixture-provider-token", stderr)
        self.assertEqual(self.events[-1], "rover.stop")

    def test_unacknowledged_stop_retains_result_and_uses_failure_exit(self):
        self.stop_status = 503
        code, stdout, stderr = self.invoke(["run", "--goal", "Check room"], **self.agent_env)
        self.assertNotEqual(code, 0)
        self.assertEqual(stderr, "")
        self.assertEqual(json.loads(stdout)["stop"], {"acknowledged": False, "error_code": "device_http"})
        self.assertNotIn("fixture-rover-token", stdout)

    def test_sigint_during_provider_request_still_stops_and_closes_clients(self):
        self.interrupt = True
        code, stdout, stderr = self.invoke(["run", "--goal", "Check room"], **self.agent_env)
        self.assertEqual((code, stdout), (130, ""))
        self.assertEqual(json.loads(stderr)["error"]["code"], "cancelled")
        self.assertEqual(self.events, ["rover.get_status", "capture", "decide", "rover.stop"])

    def test_serve_pins_one_loopback_worker_and_bounds_shutdown_drain(self):
        with patch("rover_agent.cli.uvicorn.run") as server:
            self.assertEqual(self.invoke(["serve"], WEB_CONCURRENCY="12")[0], 0)
        self.assertEqual(server.call_args.kwargs, {
            "host": "127.0.0.1",
            "port": 8765,
            "workers": 1,
            "timeout_graceful_shutdown": 1,
        })
        self.assertEqual(self.events, [])
        self.assertEqual(self.clients, [])
