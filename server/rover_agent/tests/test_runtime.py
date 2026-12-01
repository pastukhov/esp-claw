import asyncio
import json
import time
import unittest

from rover_agent.config import ConfigurationError, Settings
from rover_agent.devices import DeviceError, DevicePayloadError, DeviceTimeoutError
from rover_agent.models import FinishAction, MoveAction, ObserveAction, RoverStatus, TaskRequest
from rover_agent.provider import ProviderTimeoutError
from rover_agent.runtime import (
    DecisionLimitError,
    MotionGuardError,
    RoverRuntime,
    RuntimeBusyError,
    RunTimeoutError,
    StaleObservationError,
)
from tests.fakes import FakeCamera, FakeClock, FakeProvider, FakeRover, IDLE


AGENT = TaskRequest(kind="agent", goal="Scan the desk")
LOOK_AROUND = TaskRequest(kind="look_around")
MOVE = MoveAction(linear=0.1, angular=0, duration_ms=100)
FINISH = FinishAction(message="Desk scanned")


class RuntimeTests(unittest.IsolatedAsyncioTestCase):
    def setup_ports(self, actions=(MOVE, FINISH), *, with_provider=True, **settings):
        self.events = []
        self.clock = FakeClock()
        self.rover = FakeRover(self.events)
        self.camera = FakeCamera(self.events, self.clock)
        self.provider = FakeProvider(self.events, actions) if with_provider else None
        self.runtime = RoverRuntime(
            Settings(**({"motion_enabled": True} | settings)),
            self.rover, self.camera, self.provider, clock=self.clock,
        )

    async def test_observes_between_each_decision_and_returns_completed_records(self):
        self.setup_ports((MOVE, ObserveAction(), FINISH))
        result = await self.runtime.run(AGENT)

        self.assertEqual(self.events, [
            "status", "capture", "decide", "status", "move", "status", "capture",
            "decide", "status", "capture", "decide", "stop",
        ])
        self.assertEqual(result.request, AGENT)
        self.assertEqual([entry.action.kind for entry in result.actions], ["move", "observe", "finish"])
        self.assertEqual([len(history) for _, _, history in self.provider.calls], [0, 1, 2])
        self.assertEqual(self.provider.calls[-1][1].frame.jpeg, b"\xff\xd8\x03\xff\xd9")
        self.assertEqual(len(result.frames), 3)
        self.assertEqual(result.message, "Desk scanned")
        self.assertTrue(result.stop.acknowledged)
        self.assertNotIn("jpeg", json.dumps(result.summary()))

    async def test_missing_agent_provider_is_rejected_before_io(self):
        self.setup_ports(with_provider=False)
        with self.assertRaises(ConfigurationError):
            await self.runtime.run(AGENT)
        self.assertEqual(self.events, [])

    async def test_observe_returns_status_and_frame_without_acquiring_run_or_moving(self):
        self.setup_ports(with_provider=False)
        observation = await self.runtime.observe()
        self.assertEqual(observation.status, IDLE)
        self.assertEqual(observation.frame.jpeg, b"\xff\xd8\x01\xff\xd9")
        self.assertEqual(self.events, ["status", "capture"])

    async def test_rejects_disabled_motion_mixed_wheel_overflow_and_excess_duration(self):
        for action, settings in (
            (MOVE, {"motion_enabled": False}),
            (MoveAction(linear=0.2, angular=0.2, duration_ms=100), {}),
            (MoveAction(linear=0.2, angular=-0.2, duration_ms=100), {}),
            (MoveAction(linear=0.1, angular=0, duration_ms=251), {}),
        ):
            with self.subTest(action=action, settings=settings):
                self.setup_ports((action,), **settings)
                with self.assertRaises(MotionGuardError):
                    await self.runtime.run(AGENT)
                self.assertEqual(self.events, ["status", "capture", "decide", "stop"])

    async def test_pulse_uses_fresh_motor_and_power_telemetry_even_when_idle(self):
        for left, right, emergency_stop, low_battery in (
            (0.001, 0, False, False),
            (0, -0.001, False, False),
            (0, 0, True, False),
            (0, 0, False, True),
        ):
            with self.subTest(left=left, right=right, emergency_stop=emergency_stop, low_battery=low_battery):
                self.setup_ports()
                new_status = RoverStatus(
                    state="idle", motors={"left": left, "right": right, "emergency_stop": emergency_stop},
                    power={"low_battery": low_battery},
                )

                async def status():
                    if self.events.count("status") == 1:
                        return IDLE
                    return new_status

                self.rover.status_handler = status
                with self.assertRaises(MotionGuardError):
                    await self.runtime.run(AGENT)
                self.assertEqual(self.events, ["status", "capture", "decide", "status", "stop"])

    async def test_age_includes_camera_transfer_and_model_delay(self):
        self.setup_ports(observation_max_age_s=1)

        async def advance():
            self.clock.advance(0.6)

        self.camera.capture_handler = advance
        self.provider.decide_handler = advance
        with self.assertRaises(StaleObservationError):
            await self.runtime.run(AGENT)
        self.assertEqual(self.events, ["status", "capture", "decide", "stop"])

    async def test_rechecks_same_observation_after_status_await(self):
        self.setup_ports(observation_max_age_s=1)

        async def status():
            if self.events.count("status") == 2:
                await asyncio.sleep(0)
                self.clock.advance(1.1)
            return IDLE

        self.rover.status_handler = status
        with self.assertRaises(StaleObservationError):
            await self.runtime.run(AGENT)
        self.assertEqual(self.events, ["status", "capture", "decide", "status", "stop"])

    async def test_refuses_pulse_that_does_not_fit_deadline_after_status_await(self):
        self.setup_ports(task_timeout_s=1)

        async def status():
            if self.events.count("status") == 2:
                self.clock.advance(0.95)
            return IDLE

        self.rover.status_handler = status
        with self.assertRaises(RunTimeoutError):
            await self.runtime.run(AGENT)
        self.assertEqual(self.events, ["status", "capture", "decide", "status", "stop"])

    async def test_limits_decisions_and_retains_only_the_latest_four_observations(self):
        self.setup_ports((ObserveAction(), ObserveAction(), FINISH), max_decisions=2)
        with self.assertRaises(DecisionLimitError):
            await self.runtime.run(AGENT)
        self.assertEqual(len(self.provider.calls), 2)
        self.assertEqual(self.events[-1], "stop")

        self.setup_ports((ObserveAction(),) * 5 + (FINISH,), max_decisions=6)
        result = await self.runtime.run(AGENT)
        self.assertEqual(len(result.actions), 6)
        self.assertEqual(self.camera.captures, 6)
        self.assertEqual([frame.jpeg[2] for frame in result.frames], [3, 4, 5, 6])

    async def test_acknowledged_move_crossing_deadline_fails_before_capture_or_decision_limit(self):
        for decisions in (1, 2):
            with self.subTest(max_decisions=decisions):
                self.setup_ports(max_decisions=decisions, task_timeout_s=1)

                async def move(action):
                    self.clock.advance(1.1)

                self.rover.move_handler = move
                with self.assertRaises(RunTimeoutError):
                    await self.runtime.run(AGENT)
                self.assertEqual(self.events, ["status", "capture", "decide", "status", "move", "stop"])

    async def test_invalid_move_acknowledgment_from_port_fails_without_continuing(self):
        valid = {"ok": True, "action": "move_complete", "linear": 0.1, "angular": 0, "duration_ms": 100}
        for changes in ({"ok": 1}, {"action": "queued"}, {"duration_ms": 100.0}):
            with self.subTest(changes=changes):
                self.setup_ports()

                async def move(action):
                    return valid | changes

                self.rover.move_handler = move
                with self.assertRaises(DevicePayloadError):
                    await self.runtime.run(AGENT)
                self.assertEqual(self.events, ["status", "capture", "decide", "status", "move", "stop"])

    async def test_event_cancels_blocked_provider_and_ignores_a_late_decision(self):
        self.setup_ports()
        entered, interrupted, release, exited = (asyncio.Event() for _ in range(4))
        cancel = asyncio.Event()

        async def decide():
            entered.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                interrupted.set()
                await release.wait()
            exited.set()

        self.provider.decide_handler = decide
        run = asyncio.create_task(self.runtime.run(AGENT, cancel_event=cancel))
        try:
            await asyncio.wait_for(entered.wait(), 1)
            cancel.set()
            with self.assertRaises(asyncio.CancelledError):
                await asyncio.wait_for(run, 0.5)
            self.assertTrue(interrupted.is_set())
            self.assertEqual(self.events, ["status", "capture", "decide", "stop"])
        finally:
            release.set()
            await asyncio.wait_for(exited.wait(), 1)
        self.assertEqual(self.rover.moves, [])

    async def test_cancellation_inside_fresh_status_prevents_a_move(self):
        self.setup_ports()
        cancel = asyncio.Event()

        async def status():
            if self.events.count("status") == 2:
                cancel.set()
                await asyncio.sleep(0)
            return IDLE

        self.rover.status_handler = status
        with self.assertRaises(asyncio.CancelledError):
            await self.runtime.run(AGENT, cancel_event=cancel)
        self.assertEqual(self.events, ["status", "capture", "decide", "status", "stop"])

    async def test_direct_cancel_scheduled_after_status_wins_before_dispatch(self):
        self.setup_ports()
        loop = asyncio.get_running_loop()

        async def status():
            if self.events.count("status") == 2:
                # Let the completed status wake the owner, then cancel before the move task starts.
                loop.call_soon(lambda: loop.call_soon(lambda: loop.call_soon(run.cancel)))
            return IDLE

        self.rover.status_handler = status
        run = asyncio.create_task(self.runtime.run(AGENT))
        with self.assertRaises(asyncio.CancelledError):
            await asyncio.wait_for(run, 1)
        self.assertEqual(self.events, ["status", "capture", "decide", "status", "stop"])

    async def test_cancellation_already_handled_by_caller_does_not_cancel_new_run(self):
        self.setup_ports()
        asyncio.current_task().cancel()
        with self.assertRaises(asyncio.CancelledError):
            await asyncio.sleep(0)
        result = await self.runtime.run(AGENT)
        self.assertEqual(result.message, FINISH.message)
        self.assertEqual(self.rover.moves, [MOVE])

    async def test_direct_cancellation_during_move_owns_runtime_until_stop_finishes(self):
        self.setup_ports()
        moving, stopping, release_stop = (asyncio.Event() for _ in range(3))

        async def move(action):
            moving.set()
            await asyncio.Event().wait()

        async def stop():
            stopping.set()
            await release_stop.wait()

        self.rover.move_handler = move
        self.rover.stop_handler = stop
        run = asyncio.create_task(self.runtime.run(AGENT))
        try:
            await asyncio.wait_for(moving.wait(), 1)
            run.cancel()
            await asyncio.wait_for(stopping.wait(), 1)
            run.cancel()
            with self.assertRaises(RuntimeBusyError):
                await self.runtime.run(AGENT)
            self.assertEqual(self.rover.moves, [MOVE])
            self.assertFalse(run.done())
        finally:
            release_stop.set()
            with self.assertRaises(asyncio.CancelledError):
                await asyncio.wait_for(run, 1)
        self.assertEqual(self.events, ["status", "capture", "decide", "status", "move", "stop"])
        self.assertEqual((await self.runtime.run(AGENT)).message, FINISH.message)

    async def test_whole_task_timeout_interrupts_camera_io_and_bounds_cleanup(self):
        self.setup_ports(task_timeout_s=0.03, device_timeout_s=0.08)
        capture_interrupted = asyncio.Event()
        stop_interrupted = asyncio.Event()

        async def block(interrupted):
            try:
                await asyncio.Event().wait()
            finally:
                interrupted.set()

        self.camera.capture_handler = lambda: block(capture_interrupted)
        self.rover.stop_handler = lambda: block(stop_interrupted)
        with self.assertRaises(RunTimeoutError):
            await asyncio.wait_for(self.runtime.run(AGENT), 1)
        self.assertTrue(capture_interrupted.is_set())
        self.assertTrue(stop_interrupted.is_set())
        self.assertEqual(self.events, ["status", "capture", "stop"])

    async def test_does_not_retry_timed_out_movement_or_mask_the_error_with_stop_failure(self):
        self.setup_ports(device_timeout_s=0.02)

        async def move(action):
            await asyncio.Event().wait()

        async def stop():
            raise DeviceError("Stop failed")

        self.rover.move_handler = move
        self.rover.stop_handler = stop
        with self.assertRaises(DeviceTimeoutError):
            await asyncio.wait_for(self.runtime.run(AGENT), 1)
        self.assertEqual(self.rover.moves, [MOVE])
        self.assertEqual(len(self.provider.calls), 1)
        self.assertEqual(self.events[-1], "stop")

    async def test_model_timeout_is_distinct_from_task_timeout(self):
        self.setup_ports(model_timeout_s=0.02)
        self.provider.decide_handler = asyncio.Event().wait
        with self.assertRaises(ProviderTimeoutError):
            await asyncio.wait_for(self.runtime.run(AGENT), 1)
        self.assertEqual(self.events, ["status", "capture", "decide", "stop"])

    async def test_late_model_result_is_discarded_even_when_io_timer_cannot_run_first(self):
        self.setup_ports(model_timeout_s=0.01)

        async def block_loop():
            time.sleep(0.03)

        self.provider.decide_handler = block_loop
        with self.assertRaises(ProviderTimeoutError):
            await self.runtime.run(AGENT)
        self.assertEqual(self.events, ["status", "capture", "decide", "stop"])

    async def test_stop_reports_acknowledgment_or_error_code(self):
        self.setup_ports(with_provider=False)
        self.assertTrue((await self.runtime.best_effort_stop()).acknowledged)

        async def stop():
            raise DeviceError("raw response")

        self.rover.stop_handler = stop
        outcome = await self.runtime.best_effort_stop()
        self.assertFalse(outcome.acknowledged)
        self.assertEqual(outcome.error_code, "device_error")
        self.assertNotIn("raw response", outcome.model_dump_json())

    async def test_cancel_during_terminal_cleanup_keeps_stop_running(self):
        self.setup_ports((FINISH,))
        cancel, stopping, release_stop = (asyncio.Event() for _ in range(3))

        async def stop():
            stopping.set()
            await release_stop.wait()

        self.rover.stop_handler = stop
        run = asyncio.create_task(self.runtime.run(AGENT, cancel_event=cancel))
        try:
            await asyncio.wait_for(stopping.wait(), 1)
            cancel.set()
            await asyncio.sleep(0)
            self.assertFalse(run.done())
        finally:
            release_stop.set()
            with self.assertRaises(asyncio.CancelledError):
                await asyncio.wait_for(run, 1)
        self.assertEqual(self.events.count("stop"), 1)

    async def test_look_around_acquires_four_frames_and_makes_three_bounded_turns(self):
        self.setup_ports(with_provider=False, max_wheel_command=0.125, max_pulse_ms=75)
        result = await self.runtime.run(LOOK_AROUND)
        self.assertEqual(self.events, ["status", "capture"] + ["status", "move", "status", "capture"] * 3 + ["stop"])
        self.assertEqual(self.rover.moves, [MoveAction(linear=0, angular=0.125, duration_ms=75)] * 3)
        self.assertEqual(len(result.actions), 3)
        self.assertEqual([frame.jpeg[2] for frame in result.frames], [1, 2, 3, 4])

    async def test_look_around_applies_motion_guards(self):
        self.setup_ports(with_provider=False, motion_enabled=False)
        with self.assertRaises(MotionGuardError):
            await self.runtime.run(LOOK_AROUND)
        self.assertEqual(self.events, ["status", "capture", "stop"])

    async def test_look_around_stops_after_first_failed_turn(self):
        self.setup_ports(with_provider=False)

        async def failed_move(action):
            raise DeviceError("Turn failed")

        self.rover.move_handler = failed_move
        with self.assertRaises(DeviceError):
            await self.runtime.run(LOOK_AROUND)
        self.assertEqual(self.events, ["status", "capture", "status", "move", "stop"])

    async def test_look_around_stops_after_cancellation_during_first_turn(self):
        self.setup_ports(with_provider=False)
        cancel = asyncio.Event()

        async def cancel_move(action):
            cancel.set()
            await asyncio.sleep(0)

        self.rover.move_handler = cancel_move
        with self.assertRaises(asyncio.CancelledError):
            await self.runtime.run(LOOK_AROUND, cancel_event=cancel)
        self.assertEqual(self.events, ["status", "capture", "status", "move", "stop"])
