import json
import unittest

from pydantic import TypeAdapter, ValidationError

from rover_agent.config import ConfigurationError, Settings
from rover_agent.models import (
    Action,
    CapturedFrame,
    FinishAction,
    MoveAction,
    Observation,
    RoverStatus,
    RunResult,
    StopOutcome,
    TaskRequest,
)


class SettingsTests(unittest.TestCase):
    def test_defaults_are_safe(self):
        settings = Settings.from_env({})
        self.assertEqual(settings.rover_mcp_url, "http://wave-rover.local/mcp")
        self.assertEqual(settings.camera_mcp_url, "http://m5camera.local/mcp")
        self.assertEqual(settings.camera_capture_url, "http://m5camera.local/capture.jpg")
        self.assertFalse(settings.motion_enabled)
        self.assertEqual(settings.max_wheel_command, 0.25)
        self.assertEqual(settings.max_pulse_ms, 250)
        self.assertEqual(settings.max_decisions, 8)
        self.assertEqual(settings.task_timeout_s, 120)
        self.assertEqual(settings.model_timeout_s, 30)
        self.assertEqual(settings.observation_max_age_s, 15)
        self.assertEqual(settings.device_timeout_s, 3)
        self.assertEqual(settings.max_image_bytes, 2 * 1024 * 1024)
        self.assertIsNone(settings.provider_base_url)

    def test_env_conversion_and_secret_exclusion(self):
        settings = Settings.from_env({
            "ROVER_AGENT_MOTION_ENABLED": "TrUe",
            "ROVER_AGENT_MAX_PULSE_MS": "1000",
            "ROVER_AGENT_DEVICE_TIMEOUT_S": "1.25",
            "ROVER_AGENT_CAMERA_MCP_URL": "https://CAM.local:443/mcp",
            "ROVER_AGENT_CAMERA_CAPTURE_URL": "https://cam.local/capture.jpg",
            "ROVER_AGENT_ROVER_TOKEN": "rover-bearer",
            "ROVER_AGENT_CAMERA_TOKEN": "camera-bearer",
            "ROVER_AGENT_PROVIDER_API_KEY": "provider-secret",
            "ROVER_AGENT_PROVIDER_BASE_URL": "http://localhost:9000/v1",
            "ROVER_AGENT_PROVIDER_MODEL": "vision",
        })
        self.assertIs(settings.motion_enabled, True)
        self.assertIs(type(settings.max_pulse_ms), int)
        self.assertEqual(settings.max_pulse_ms, 1000)
        self.assertEqual(settings.device_timeout_s, 1.25)
        self.assertEqual(settings.provider_model, "vision")
        for field in ("rover_token", "camera_token", "provider_api_key"):
            secret = getattr(settings, field).get_secret_value()
            self.assertNotIn(field, settings.model_dump())
            self.assertNotIn(secret, settings.model_dump_json())
            self.assertNotIn(secret, repr(settings))

    def test_invalid_environment_values_are_redacted(self):
        for field, value in (
            ("MOTION_ENABLED", "bad-secret"),
            ("MAX_WHEEL_COMMAND", "NaN"),
            ("MAX_WHEEL_COMMAND", "1.1"),
            ("MAX_PULSE_MS", "3.0"),
            ("MAX_PULSE_MS", "3001"),
            ("MAX_DECISIONS", "0"),
            ("TASK_TIMEOUT_S", "inf"),
            ("DEVICE_TIMEOUT_S", "0"),
            ("MAX_IMAGE_BYTES", "-1"),
            ("ROVER_MCP_URL", "ftp://bad-secret.example/mcp"),
            ("ROVER_MCP_URL", "http://user:bad-secret@cam.local/mcp"),
            ("PROVIDER_BASE_URL", "https://api.example/v1?key=bad-secret"),
            ("CAMERA_TOKEN", "bad-secret\r\nX-Forged: value"),
        ):
            with self.subTest(field=field, value=value):
                with self.assertRaises(ConfigurationError) as caught:
                    Settings.from_env({"ROVER_AGENT_" + field: value})
                self.assertIn("ROVER_AGENT_" + field, str(caught.exception))
                self.assertNotIn(value, str(caught.exception))
                self.assertNotIn("bad-secret", str(caught.exception))

    def test_rejects_different_camera_origin(self):
        for capture_url in (
            "https://m5camera.local/capture.jpg",
            "http://m5camera.local:8080/capture.jpg",
            "http://other-camera.local/capture.jpg",
        ):
            with self.subTest(capture_url=capture_url), self.assertRaises(ConfigurationError):
                Settings.from_env({"ROVER_AGENT_CAMERA_CAPTURE_URL": capture_url})

    def test_accepts_explicit_default_ports_on_the_same_camera_origin(self):
        for mcp_url, capture_url in (
            ("HTTP://CAM.local:80/mcp", "http://cam.local/capture.jpg"),
            ("hTTps://CAM.local:443/mcp", "https://cam.local/capture.jpg"),
        ):
            with self.subTest(mcp_url=mcp_url):
                settings = Settings.from_env({
                    "ROVER_AGENT_CAMERA_MCP_URL": mcp_url,
                    "ROVER_AGENT_CAMERA_CAPTURE_URL": capture_url,
                })
                self.assertEqual(settings.camera_capture_url, capture_url)


class ModelTests(unittest.TestCase):
    def test_action_includes_a_discriminant(self):
        actions = TypeAdapter(Action)
        result = actions.validate_python({
            "kind": "move", "linear": 1, "angular": -0.5, "duration_ms": 3000,
        })
        self.assertIsInstance(result, MoveAction)
        self.assertEqual(result.model_dump(), {
            "kind": "move", "linear": 1, "angular": -0.5, "duration_ms": 3000,
        })

    def test_actions_reject_invalid_types_bounds_and_extras(self):
        actions = TypeAdapter(Action)
        move = {"kind": "move", "linear": 0.5, "angular": 0, "duration_ms": 100}
        for payload in (
            move | {"linear": True},
            move | {"linear": "0.5"},
            move | {"linear": float("nan")},
            move | {"angular": float("inf")},
            move | {"angular": -1.01},
            move | {"duration_ms": True},
            move | {"duration_ms": 1.0},
            move | {"duration_ms": "1"},
            move | {"duration_ms": 0},
            move | {"duration_ms": 3001},
            move | {"speed": 0.5},
            {"kind": "observe", "arguments": {}},
            {"kind": "finish", "message": " "},
            {"kind": "stop"},
        ):
            with self.subTest(payload=payload), self.assertRaises(ValidationError):
                actions.validate_python(payload)
        self.assertEqual(FinishAction(message=" complete ").message, "complete")

    def test_task_request_requires_a_bounded_goal_only_for_agent(self):
        self.assertEqual(TaskRequest(kind="agent", goal=" check the floor ").goal, "check the floor")
        self.assertIsNone(TaskRequest(kind="look_around").goal)
        for payload in (
            {"kind": "agent"},
            {"kind": "agent", "goal": " "},
            {"kind": "agent", "goal": "x" * 2001},
            {"kind": "look_around", "goal": "look"},
            {"kind": "look_around", "file": "unexpected"},
        ):
            with self.subTest(kind=payload["kind"]), self.assertRaises(ValidationError):
                TaskRequest.model_validate(payload)

    def test_public_result_contains_metadata_without_binary_data(self):
        frame = CapturedFrame(jpeg=b"example-image-bytes", request_started_at=10, received_at=10.4)
        result = RunResult(
            request=TaskRequest(kind="look_around"),
            observations=(Observation(
                status=RoverStatus(motors={"left": 0, "right": 0, "emergency_stop": False}),
                frame=frame,
            ),),
            stop=StopOutcome(acknowledged=True),
        )
        self.assertEqual(result.frames, (frame,))
        summary = result.summary()
        self.assertEqual(summary["observations"][0]["frame"], {
            "size_bytes": 19,
            "request_started_at": 10.0,
            "received_at": 10.4,
        })
        self.assertNotIn("example-image-bytes", json.dumps(summary))
        self.assertNotIn("example-image-bytes", result.model_dump_json())
        with self.assertRaises(ValidationError):
            frame.received_at = 11
