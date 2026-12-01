import asyncio
import json
import unittest

import httpx

from rover_agent.devices import (
    CameraClient,
    DeviceHTTPError,
    DevicePayloadError,
    DeviceRPCError,
    DeviceTimeoutError,
    DeviceToolError,
    DeviceTransportError,
    RoverClient,
)
from rover_agent.models import MoveAction


ROVER_URL = "http://rover.local/mcp"
CAMERA_URL = "http://camera.local/mcp"
JPEG_URL = "http://camera.local/capture.jpg"
MOVE = MoveAction(linear=0.1, angular=0, duration_ms=20)
MOVE_RESULT = {
    "ok": True, "action": "move_complete", "linear": 0.1000000015,
    "angular": 0, "duration_ms": 20,
}
STATUS = {
    "ok": True, "state": "idle", "firmware": {"name": "wave_rover", "version": "1.0"},
    "motors": {"left": 0.25, "right": -0.125, "emergency_stop": False},
    "power": {"present": True, "voltage": 12, "current_ma": 100, "charging": False,
              "low_battery": True},
    "imu": {"present": False}, "uptime_ms": 3824, "free_heap": 16388, "last_error": None,
}


def rpc(request_id, result):
    return {"jsonrpc": "2.0", "id": request_id, "result": result}


def text_result(payload, **metadata):
    return {"content": [{"type": "text", "text": json.dumps(payload)}]} | metadata


class DeviceTests(unittest.IsolatedAsyncioTestCase):
    def client(self, handler, **kwargs):
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler), **kwargs)
        self.addAsyncCleanup(client.aclose)
        return client

    def rover(self, handler, **kwargs):
        return RoverClient(self.client(handler, follow_redirects=True), ROVER_URL, **kwargs)

    async def test_rover_extracts_commanded_outputs_even_when_idle(self):
        def handler(request):
            self.assertEqual(request.method, "POST")
            self.assertEqual(str(request.url), ROVER_URL)
            self.assertEqual(request.headers["Authorization"], "Bearer rover-token")
            envelope = json.loads(request.content)
            self.assertEqual(envelope, {
                "jsonrpc": "2.0", "id": 1, "method": "tools/call",
                "params": {"name": "rover.get_status", "arguments": {}},
            })
            return httpx.Response(200, json=rpc(1, text_result(STATUS)))

        status = await self.rover(handler, token="rover-token").get_status()
        self.assertEqual(status.state, "idle")
        self.assertEqual(status.motors.left, 0.25)
        self.assertEqual(status.motors.right, -0.125)
        self.assertIs(status.motors.emergency_stop, False)
        self.assertIs(status.power.low_battery, True)

    async def test_move_and_stop_match_current_firmware(self):
        requests = []

        def handler(request):
            envelope = json.loads(request.content)
            requests.append(envelope)
            response = MOVE_RESULT if len(requests) == 1 else {"ok": True, "action": "stopped"}
            return httpx.Response(200, json=rpc(envelope["id"], text_result(response)))

        rover = self.rover(handler)
        self.assertEqual(await rover.move(MOVE), MOVE_RESULT)
        self.assertIsNone(await rover.stop())
        self.assertEqual(requests, [
            {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {
                "name": "rover.move", "arguments": {"linear": 0.1, "angular": 0, "duration_ms": 20},
            }},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {
                "name": "rover.stop", "arguments": {},
            }},
        ])

    async def test_camera_lists_tools_and_reads_status_via_post(self):
        tool = {"name": "camera_status", "description": "Get diagnostics",
                "inputSchema": {"type": "object", "properties": {}, "required": []}}
        status = {"ok": True, "device": "M5Camera", "uptime_ms": 1792, "camera_initialized": True}
        requests = []

        def handler(request):
            self.assertEqual(request.method, "POST")
            self.assertEqual(str(request.url), CAMERA_URL)
            self.assertEqual(request.headers["Authorization"], "Bearer camera-token")
            envelope = json.loads(request.content)
            requests.append(envelope)
            data = {"tools": [tool]} if envelope["method"] == "tools/list" else text_result(status)
            return httpx.Response(200, json=rpc(envelope["id"], data))

        camera = CameraClient(self.client(handler), CAMERA_URL, JPEG_URL, token="camera-token")
        self.assertEqual(await camera.list_tools(), [tool])
        self.assertEqual(await camera.get_status(), status)
        self.assertEqual([x["method"] for x in requests], ["tools/list", "tools/call"])
        self.assertEqual(requests[1]["params"], {"name": "camera_status", "arguments": {}})

    async def test_rejects_each_envelope_error_without_exposing_body(self):
        for body, error in (
            (rpc(2, text_result(STATUS)), DeviceRPCError),
            (rpc(True, text_result(STATUS)), DeviceRPCError),
            (rpc(1.0, text_result(STATUS)), DeviceRPCError),
            (rpc(1, text_result(STATUS)) | {"jsonrpc": "1.0"}, DeviceRPCError),
            ({"jsonrpc": "2.0", "id": 1, "error": {"code": -32000, "message": "raw-secret"}},
             DeviceRPCError),
            (rpc(1, text_result(STATUS)) | {"error": {}}, DeviceRPCError),
            (rpc(1, text_result({"detail": "raw-secret"}, isError=True)), DeviceToolError),
            (rpc(1, text_result({"ok": False, "error": "raw-secret"})), DeviceToolError),
            (rpc(1, text_result({"ok": 1})), DevicePayloadError),
            (rpc(1, text_result(STATUS, isError="false")), DevicePayloadError),
            (rpc(1, {"content": [{"type": "image", "data": "raw-secret"}]}), DevicePayloadError),
            (rpc(1, {"content": [{"type": "text", "text": "{}"}, {"type": "text", "text": "{}"}]}),
             DevicePayloadError),
            (rpc(1, {"content": [{"type": "text", "text": "raw-secret"}]}), DevicePayloadError),
            (rpc(1, text_result({})), DevicePayloadError),
        ):
            with self.subTest(body=body, error=error.__name__):
                rover = self.rover(lambda request: httpx.Response(200, json=body))
                with self.assertRaises(error) as caught:
                    await rover.get_status()
                self.assertNotIn("raw-secret", str(caught.exception))

    async def test_rejects_invalid_json_and_duplicate_object_members(self):
        for content in (
            b"raw-secret",
            b'{"jsonrpc":"2.0","id":9,"id":1,"result":{}}',
            b'{"jsonrpc":"2.0","id":1,"result":{"content":[{"type":"text","text":"{\\"ok\\":false,\\"ok\\":true}"}]}}',
        ):
            with self.subTest(content=content), self.assertRaises(DevicePayloadError):
                await self.rover(lambda request: httpx.Response(200, content=content)).get_status()

    async def test_status_rejects_invalid_motor_and_power_telemetry(self):
        for status in (
            {"ok": True, "state": "idle"},
            STATUS | {"motors": STATUS["motors"] | {"left": True}},
            STATUS | {"motors": STATUS["motors"] | {"right": "0"}},
            STATUS | {"motors": STATUS["motors"] | {"left": float("inf")}},
            STATUS | {"motors": STATUS["motors"] | {"emergency_stop": 0}},
            STATUS | {"power": {"low_battery": "false"}},
        ):
            with self.subTest(status=status), self.assertRaises(DevicePayloadError):
                rover = self.rover(lambda request: httpx.Response(200, json=rpc(1, text_result(status))))
                await rover.get_status()

    async def test_command_acknowledgements_are_complete(self):
        for operation, payload in (
            ("move", {"ok": True}),
            ("move", MOVE_RESULT | {"action": "queued"}),
            ("move", MOVE_RESULT | {"duration_ms": 20.0}),
            ("move", MOVE_RESULT | {"linear": False}),
            ("stop", {"ok": True}),
            ("stop", {"ok": True, "action": "move_complete"}),
        ):
            with self.subTest(operation=operation, payload=payload):
                rover = self.rover(lambda request: httpx.Response(200, json=rpc(1, text_result(payload))))
                with self.assertRaises(DevicePayloadError):
                    if operation == "move":
                        await rover.move(MOVE)
                    else:
                        await rover.stop()

    async def test_movement_inner_error_is_not_retried(self):
        for payload in (
            {"ok": False, "error": "emergency_stop_active"},
            MOVE_RESULT | {"ok": False, "action": "preempted"},
        ):
            with self.subTest(payload=payload):
                attempts = []

                def handler(request):
                    attempts.append(request)
                    return httpx.Response(200, json=rpc(1, text_result(payload)))

                with self.assertRaises(DeviceToolError):
                    await self.rover(handler).move(MOVE)
                self.assertEqual(len(attempts), 1)

    async def test_http_and_auth_errors_are_typed_and_redacted(self):
        for status in (401, 403, 503):
            with self.subTest(status=status):
                def handler(request):
                    return httpx.Response(status, content=request.headers["Authorization"])

                with self.assertRaises(DeviceHTTPError) as caught:
                    await self.rover(handler, token="raw-secret").get_status()
                self.assertEqual(caught.exception.status_code, status)
                self.assertNotIn("raw-secret", str(caught.exception))

    async def test_transport_timeout_never_retries_movement(self):
        attempts = 0

        async def handler(request):
            nonlocal attempts
            attempts += 1
            await asyncio.Event().wait()

        with self.assertRaises(DeviceTimeoutError):
            await self.rover(handler, timeout_s=0.02).move(MOVE)
        self.assertEqual(attempts, 1)

    async def test_transport_error_is_redacted(self):
        def handler(request):
            raise httpx.ConnectError("raw-secret", request=request)

        with self.assertRaises(DeviceTransportError) as caught:
            await self.rover(handler).get_status()
        self.assertNotIn("raw-secret", str(caught.exception))

    async def test_cancellation_reaches_transport_and_propagates(self):
        entered = asyncio.Event()
        exited = asyncio.Event()

        async def handler(request):
            entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                exited.set()

        task = asyncio.create_task(self.rover(handler).move(MOVE))
        await asyncio.wait_for(entered.wait(), 1)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertTrue(exited.is_set())


JPEG = b"\xff\xd8\xffimage\xff\xd9"


class Chunks(httpx.AsyncByteStream):
    def __init__(self, chunks):
        self.chunks = chunks
        self.yielded = 0
        self.closed = False

    async def __aiter__(self):
        for chunk in self.chunks:
            self.yielded += 1
            yield chunk

    async def aclose(self):
        self.closed = True


class CameraCaptureTests(unittest.IsolatedAsyncioTestCase):
    def camera(self, handler, *, mcp_url=CAMERA_URL, capture_url=JPEG_URL, **kwargs):
        client = httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            follow_redirects=True,
            headers={"Authorization": "Bearer unrelated-client-token"},
            params={"key": "unrelated-client-key"},
        )
        self.addAsyncCleanup(client.aclose)
        return CameraClient(client, mcp_url, capture_url, **kwargs)

    async def test_one_get_records_monotonic_request_and_full_receive(self):
        events = []
        ticks = iter((12.0, 12.35))
        stream = Chunks((JPEG[:4], JPEG[4:]))

        def clock():
            events.append(f"clock at {stream.yielded} chunks")
            return next(ticks)

        def handler(request):
            events.append("network")
            self.assertEqual(request.method, "GET")
            self.assertEqual(str(request.url), JPEG_URL)
            self.assertEqual(request.headers["Authorization"], "Bearer camera-token")
            self.assertEqual(request.headers["Accept"], "image/jpeg")
            return httpx.Response(200, headers={
                "Content-Type": "image/jpeg; charset=binary",
                "X-Capture-Timestamp": "91234",
            }, stream=stream)

        frame = await self.camera(handler, token="camera-token", clock=clock).capture()
        self.assertEqual(frame.jpeg, JPEG)
        self.assertEqual((frame.request_started_at, frame.received_at), (12, 12.35))
        self.assertEqual(events, ["clock at 0 chunks", "network", "clock at 2 chunks"])
        self.assertTrue(stream.closed)

    async def test_rejects_non_jpeg_content_and_incomplete_signature(self):
        for mime, data in (
            ("text/html", JPEG),
            ("application/octet-stream", JPEG),
            ("image/jpeg", b"raw-secret"),
            ("image/jpeg", b"\xff\xd8\xfftruncated"),
        ):
            with self.subTest(mime=mime, data=data):
                camera = self.camera(lambda request: httpx.Response(
                    200, headers={"Content-Type": mime}, content=data,
                ))
                with self.assertRaises(DevicePayloadError) as caught:
                    await camera.capture()
                self.assertNotIn("raw-secret", str(caught.exception))

    async def test_capture_size_bound_stops_reading_and_closes_stream(self):
        for content_length, expected_yields in ((None, 2), ("30", 0)):
            with self.subTest(content_length=content_length):
                stream = Chunks((JPEG[:4], JPEG[4:], b"more"))
                headers = {"Content-Type": "image/jpeg"}
                if content_length is not None:
                    headers["Content-Length"] = content_length
                camera = self.camera(lambda request: httpx.Response(200, headers=headers, stream=stream),
                                     max_image_bytes=6)
                with self.assertRaises(DevicePayloadError):
                    await camera.capture()
                self.assertEqual(stream.yielded, expected_yields)
                self.assertTrue(stream.closed)

    def test_adapter_rejects_camera_origin_mismatch_even_without_settings(self):
        with self.assertRaises(ValueError):
            self.camera(lambda request: self.fail("unexpected request"),
                        capture_url="http://other-camera.local/capture.jpg", token="camera-token")

    def test_adapter_accepts_same_origin_default_ports_even_without_settings(self):
        for mcp_url, capture_url in (
            ("HTTP://CAMERA.local:80/mcp", JPEG_URL),
            ("HTTPS://CAMERA.local:443/mcp", "https://camera.local/capture.jpg"),
        ):
            with self.subTest(mcp_url=mcp_url):
                camera = self.camera(lambda request: self.fail("unexpected request"),
                                     mcp_url=mcp_url, capture_url=capture_url)
                self.assertIsInstance(camera, CameraClient)

    async def test_redirect_is_rejected_without_forwarding_credentials(self):
        requests = []

        def handler(request):
            requests.append((str(request.url), request.headers["Authorization"]))
            return httpx.Response(307, headers={"Location": "http://other-camera.local/steal"})

        with self.assertRaises(DeviceHTTPError) as caught:
            await self.camera(handler, token="camera-token").capture()
        self.assertEqual(caught.exception.status_code, 307)
        self.assertNotIn("camera-token", str(caught.exception))
        self.assertNotIn("other-camera", str(caught.exception))
        self.assertEqual(requests, [(JPEG_URL, "Bearer camera-token")])

    async def test_capture_failures_are_typed_and_client_auth_is_ignored(self):
        for status in (206, 401, 503):
            with self.subTest(status=status):
                def handler(request):
                    self.assertNotIn("Authorization", request.headers)
                    self.assertEqual(str(request.url), JPEG_URL)
                    return httpx.Response(status, content=JPEG, headers={"Content-Type": "image/jpeg"})

                with self.assertRaises(DeviceHTTPError) as caught:
                    await self.camera(handler).capture()
                self.assertEqual(caught.exception.status_code, status)

    async def test_total_capture_deadline_includes_stream_read(self):
        class BlockedStream(Chunks):
            async def __aiter__(self):
                yield JPEG[:4]
                await asyncio.Event().wait()

        stream = BlockedStream(())
        camera = self.camera(lambda request: httpx.Response(
            200, headers={"Content-Type": "image/jpeg"}, stream=stream,
        ), timeout_s=0.02)

        with self.assertRaises(DeviceTimeoutError):
            await camera.capture()
        self.assertTrue(stream.closed)
