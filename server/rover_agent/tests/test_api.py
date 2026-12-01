"""Offline tests for HTTP task ownership and the service lifespan."""

import asyncio
import gc
import json
import unittest
import weakref
from contextlib import AsyncExitStack
from unittest.mock import patch

import httpx

from rover_agent.api import create_app
from rover_agent.config import Settings
from rover_agent.models import MoveAction, Observation, RunResult, StopOutcome
from rover_agent.runtime import RoverRuntime

from tests.fakes import FakeCamera, FakeClock, FakeProvider, FakeRover, IDLE


async def wait_for_status(client, task_id, status):
    async with asyncio.timeout(1):
        while True:
            response = await client.get(f"/tasks/{task_id}")
            if response.json()["status"] == status:
                return response
            await asyncio.sleep(0)


class ControlledRuntime:
    def __init__(self):
        self.entered = asyncio.Event()
        self.finish = asyncio.Event()
        self.cleanup_started = asyncio.Event()
        self.cleanup_finish = asyncio.Event()
        self.cleanup_finish.set()
        self.stop_entered = asyncio.Event()
        self.stop_finish = asyncio.Event()
        self.stop_finish.set()
        self.runs = 0
        self.stops = 0
        self.fail = False
        self.result = None

    async def run(self, request, *, cancel_event):
        self.runs += 1
        self.entered.set()
        try:
            await self.finish.wait()
            if self.fail:
                raise RuntimeError("untrusted-secret-from-provider")
            frame = await FakeCamera([], FakeClock()).capture()
            result = RunResult(
                request=request,
                observations=(Observation(status=IDLE, frame=frame),),
                stop=StopOutcome(acknowledged=True),
            )
            self.result = weakref.ref(result)
            return result
        finally:
            self.cleanup_started.set()
            await asyncio.wait_for(self.cleanup_finish.wait(), 1)

    async def best_effort_stop(self):
        self.stops += 1
        self.stop_entered.set()
        await asyncio.wait_for(self.stop_finish.wait(), 1)
        return StopOutcome(acknowledged=True)


class TaskServiceTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.runtime = ControlledRuntime()
        self.app = create_app(runtime=self.runtime)
        self.stack = await self.enterAsyncContext(AsyncExitStack())
        self.lifespan = AsyncExitStack()
        await self.stack.enter_async_context(self.lifespan)
        await self.lifespan.enter_async_context(self.app.router.lifespan_context(self.app))
        self.client = await self.stack.enter_async_context(httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app), base_url="http://service.test",
        ))

    async def start(self):
        response = await self.client.post("/tasks", json={"kind": "look_around"})
        self.assertEqual(response.status_code, 202)
        self.assertEqual(response.json()["status"], "queued")
        return response.json()["id"]

    async def test_accepts_without_waiting_and_keeps_only_summary_after_completion(self):
        self.assertEqual((await self.client.get("/health")).json(), {"status": "ok"})
        self.assertEqual((await self.client.get("/state")).json(), {"status": "idle", "active_task": None})
        self.assertEqual((self.runtime.runs, self.runtime.stops), (0, 0))

        task_id = await asyncio.wait_for(self.start(), 1)
        await asyncio.wait_for(self.runtime.entered.wait(), 1)
        state = (await self.client.get("/state")).json()
        self.assertEqual(state["active_task"]["id"], task_id)
        self.assertEqual(state["active_task"]["status"], "running")
        self.assertEqual((await self.client.post("/tasks", json={"kind": "look_around"})).status_code, 409)

        self.runtime.finish.set()
        done = await wait_for_status(self.client, task_id, "succeeded")
        frame = done.json()["result"]["observations"][0]["frame"]
        self.assertEqual(frame, {"size_bytes": 5, "request_started_at": 100.0, "received_at": 100.0})
        gc.collect()
        self.assertIsNone(self.runtime.result())
        response = await self.client.post(f"/tasks/{task_id}/cancel")
        self.assertEqual(response.json(), done.json())
        self.assertEqual((await self.client.get("/state")).json()["status"], "idle")

    async def test_missing_and_invalid_requests_do_not_echo_request_values(self):
        self.assertEqual((await self.client.get("/tasks/missing")).status_code, 404)
        self.assertEqual((await self.client.post("/tasks/missing/cancel")).status_code, 404)
        for payload in [
            {"kind": "agent", "goal": " "},
            {"kind": "look_around", "goal": "secret-input"},
            {"kind": "look_around", "api_key": "secret-input"},
        ]:
            with self.subTest(payload=payload):
                response = await self.client.post("/tasks", json=payload)
                self.assertEqual(response.status_code, 422)
                self.assertNotIn("secret-input", response.text)
        self.assertEqual(self.runtime.runs, 0)

    async def test_failure_is_sanitized_and_remains_terminal(self):
        self.runtime.fail = True
        self.runtime.finish.set()
        task_id = await self.start()
        response = await wait_for_status(self.client, task_id, "failed")
        self.assertEqual(response.json()["error"]["code"], "internal_error")
        self.assertNotIn("untrusted-secret", response.text)
        self.assertEqual((await self.client.post(f"/tasks/{task_id}/cancel")).json(), response.json())

    async def test_cancel_before_first_coroutine_step_releases_ownership(self):
        task_id = await self.start()
        response = await self.client.post(f"/tasks/{task_id}/cancel")
        self.assertTrue(response.json()["cancel_requested"])
        await wait_for_status(self.client, task_id, "cancelled")
        self.assertEqual(self.runtime.runs, 0)
        await self.start()

    async def test_cancel_keeps_ownership_and_repeated_cancel_does_not_cut_cleanup_short(self):
        task_id = await self.start()
        await asyncio.wait_for(self.runtime.entered.wait(), 1)
        self.runtime.cleanup_finish.clear()
        self.addCleanup(self.runtime.cleanup_finish.set)
        first = await self.client.post(f"/tasks/{task_id}/cancel")
        self.assertTrue(first.json()["cancel_requested"])
        await asyncio.wait_for(self.runtime.cleanup_started.wait(), 1)
        repeated = await self.client.post(f"/tasks/{task_id}/cancel")
        self.assertEqual(repeated.json()["status"], "running")
        self.assertEqual((await self.client.post("/tasks", json={"kind": "look_around"})).status_code, 409)
        self.runtime.cleanup_finish.set()
        done = await wait_for_status(self.client, task_id, "cancelled")
        self.assertEqual((await self.client.post(f"/tasks/{task_id}/cancel")).json(), done.json())

    async def test_stop_cancels_active_work_and_owns_admission_until_acknowledged(self):
        idle = await self.client.post("/stop")
        self.assertEqual(idle.json(), {"acknowledged": True})
        task_id = await self.start()
        await asyncio.wait_for(self.runtime.entered.wait(), 1)
        self.runtime.stop_entered.clear()
        self.runtime.stop_finish.clear()
        self.addCleanup(self.runtime.stop_finish.set)
        stopping = asyncio.create_task(self.client.post("/stop"))
        await asyncio.wait_for(self.runtime.stop_entered.wait(), 1)
        await wait_for_status(self.client, task_id, "cancelled")
        self.assertEqual((await self.client.post("/tasks", json={"kind": "look_around"})).status_code, 409)
        self.runtime.stop_finish.set()
        self.assertEqual((await asyncio.wait_for(stopping, 1)).json(), {"acknowledged": True})
        self.assertEqual(self.runtime.stops, 2)
        await self.start()

    async def test_concurrent_idle_stops_keep_admission_closed_after_first_caller_cancels(self):
        self.runtime.stop_finish.clear()
        first = asyncio.create_task(self.client.post("/stop"))
        try:
            await asyncio.wait_for(self.runtime.stop_entered.wait(), 1)
            second = asyncio.create_task(self.client.post("/stop"))
            await asyncio.sleep(0)
            first.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await first
            self.assertEqual(self.runtime.stops, 1)
            self.assertEqual((await self.client.get("/state")).json()["status"], "stopping")
            self.assertEqual((await self.client.post("/tasks", json={"kind": "look_around"})).status_code, 409)
        finally:
            self.runtime.stop_finish.set()
        self.assertEqual((await asyncio.wait_for(second, 1)).json(), {"acknowledged": True})
        self.assertEqual(self.runtime.stops, 1)
        await self.start()

    async def test_keeps_only_last_eight_terminal_summaries(self):
        self.runtime.finish.set()
        ids = []
        for _ in range(10):
            task_id = await self.start()
            await wait_for_status(self.client, task_id, "succeeded")
            ids.append(task_id)
        for task_id in ids[:2]:
            self.assertEqual((await self.client.get(f"/tasks/{task_id}")).status_code, 404)
        for task_id in ids[2:]:
            self.assertEqual((await self.client.get(f"/tasks/{task_id}")).status_code, 200)


class LifespanTests(unittest.IsolatedAsyncioTestCase):
    async def test_shutdown_prevents_late_model_movement_and_restart_is_idle(self):
        events = []
        clock = FakeClock()
        rover = FakeRover(events)
        camera = FakeCamera(events, clock)
        provider = FakeProvider(events, [MoveAction(linear=0.1, angular=0, duration_ms=100)])
        deciding = asyncio.Event()
        late_reply = asyncio.Event()
        returned = asyncio.Event()
        stop_started = asyncio.Event()
        stop_finish = asyncio.Event()

        async def late_decision():
            deciding.set()
            try:
                await late_reply.wait()
            except asyncio.CancelledError:
                await late_reply.wait()
            finally:
                returned.set()

        async def delayed_stop():
            stop_started.set()
            await stop_finish.wait()

        provider.decide_handler = late_decision
        rover.stop_handler = delayed_stop
        runtime = RoverRuntime(
            Settings(motion_enabled=True, device_timeout_s=0.1), rover, camera, provider, clock=clock,
        )
        app = create_app(runtime=runtime)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://service.test") as client:
            lifespan = app.router.lifespan_context(app)
            await lifespan.__aenter__()
            self.assertEqual(events, [])
            task_id = (await client.post("/tasks", json={"kind": "agent", "goal": "Check room"})).json()["id"]
            await asyncio.wait_for(deciding.wait(), 1)
            shutdown = asyncio.create_task(lifespan.__aexit__(None, None, None))
            try:
                await asyncio.wait_for(stop_started.wait(), 1)
                self.assertEqual((await client.post("/tasks", json={"kind": "look_around"})).status_code, 409)
                self.assertEqual((await client.get(f"/tasks/{task_id}")).json()["status"], "running")
                self.assertFalse(shutdown.done())
                # The runtime's I/O deadline must bound both stop requests even when neither responds.
                await asyncio.wait_for(shutdown, 1)
                await wait_for_status(client, task_id, "cancelled")
            finally:
                late_reply.set()
                stop_finish.set()
            await asyncio.wait_for(returned.wait(), 1)
            self.assertEqual(rover.moves, [])
            previous_events = list(events)
            async with app.router.lifespan_context(app):
                self.assertEqual((await client.get("/state")).json()["status"], "idle")
                self.assertEqual((await client.get(f"/tasks/{task_id}")).status_code, 404)
                self.assertEqual(events, previous_events)

    async def test_owned_client_is_direct_and_closed_injected_client_is_borrowed(self):
        def stop_only(request):
            payload = json.loads(request.content)
            self.assertEqual(payload["params"], {"name": "rover.stop", "arguments": {}})
            return httpx.Response(200, json={
                "jsonrpc": "2.0", "id": payload["id"], "result": {
                    "content": [{"type": "text", "text": '{"ok":true,"action":"stopped"}'}],
                },
            })

        settings = Settings(provider_base_url="https://model.test/v1", provider_model="fixture")
        client_type = httpx.AsyncClient
        owned = []

        def make_client(**kwargs):
            client = client_type(transport=httpx.MockTransport(stop_only), **kwargs)
            owned.append(client)
            return client

        with patch("rover_agent.composition.httpx.AsyncClient", side_effect=make_client) as constructor:
            app = create_app(settings)
            async with app.router.lifespan_context(app):
                self.assertEqual(constructor.call_count, 2)
                self.assertFalse(constructor.call_args_list[0].kwargs["trust_env"])
                self.assertTrue(all(not client.is_closed for client in owned))
            self.assertTrue(all(client.is_closed for client in owned))

        async with (
            httpx.AsyncClient(transport=httpx.MockTransport(stop_only)) as device,
            httpx.AsyncClient(transport=httpx.MockTransport(stop_only)) as provider,
        ):
            app = create_app(settings, device_client=device, provider_client=provider)
            async with app.router.lifespan_context(app):
                self.assertFalse(device.is_closed)
                self.assertFalse(provider.is_closed)
            self.assertFalse(device.is_closed)
            self.assertFalse(provider.is_closed)
