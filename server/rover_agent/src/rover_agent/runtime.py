"""Bounded task execution and the shared movement guard."""

import asyncio
import time
from collections import deque
from collections.abc import Callable, Coroutine
from typing import Any, TypeVar

from .config import ConfigurationError, Settings
from .devices import DeviceError, DeviceTimeoutError, parse_move_acknowledgment
from .models import (
    Action,
    ActionRecord,
    FinishAction,
    MoveAction,
    Observation,
    ObserveAction,
    RunResult,
    StopOutcome,
    TaskRequest,
)
from .ports import CameraPort, DecisionProvider, RoverPort
from .provider import ProviderError, ProviderResponseError, ProviderTimeoutError


_RETAINED_OBSERVATIONS = 4
_LOOK_AROUND_TURNS = 3
_LOOK_AROUND_ANGULAR = 0.2
_LOOK_AROUND_PULSE_MS = 150
T = TypeVar("T")


class RunError(RuntimeError):
    """Execution failure with an operator-facing error code."""

    code = "run_error"


class RuntimeBusyError(RunError):
    code = "runtime_busy"


class MotionGuardError(RunError):
    code = "motion_guard"


class StaleObservationError(RunError):
    code = "stale_observation"


class RunTimeoutError(RunError):
    code = "task_timeout"


class DecisionLimitError(RunError):
    code = "decision_limit"


def _check_cancellation(event: asyncio.Event | None) -> None:
    if event is not None and event.is_set():
        raise asyncio.CancelledError


def _retrieve_exception(task: asyncio.Task) -> None:
    if not task.cancelled():
        task.exception()


async def _bounded_io(
    operation: Callable[[], Coroutine[Any, Any, T]],
    timeout_s: float,
    timeout_error: Exception,
    cancel_event: asyncio.Event | None,
) -> T:
    _check_cancellation(cancel_event)
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_s

    async def invoke() -> T:
        _check_cancellation(cancel_event)
        if loop.time() >= deadline:
            raise timeout_error
        return await operation()

    work = asyncio.create_task(invoke())
    pending = {work}
    if cancel_event is not None:
        pending.add(asyncio.create_task(cancel_event.wait()))
    try:
        done, _ = await asyncio.wait(pending, timeout=timeout_s, return_when=asyncio.FIRST_COMPLETED)
        _check_cancellation(cancel_event)
        if work not in done or loop.time() >= deadline:
            raise timeout_error
        return work.result()
    finally:
        for task in pending:
            if not task.done():
                task.cancel()
            # A port that suppresses cancellation cannot resume the run or delay its cleanup.
            task.add_done_callback(_retrieve_exception)


class RoverRuntime:
    """Owns one run and its terminal stop on the calling asyncio event loop."""

    def __init__(
        self,
        settings: Settings,
        rover: RoverPort,
        camera: CameraPort,
        provider: DecisionProvider | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._settings = settings
        self._rover = rover
        self._camera = camera
        self._provider = provider
        self._clock = clock
        self._running = False

    async def observe(self) -> Observation:
        """Read current rover status and one frame using device I/O deadlines."""
        return await self._observe(None)

    async def best_effort_stop(self) -> StopOutcome:
        """Request a stop and report the device acknowledgment."""
        try:
            await self._device_io(self._rover.stop)
        except DeviceError as error:
            return StopOutcome(acknowledged=False, error_code=error.code)
        return StopOutcome(acknowledged=True)

    async def run(self, request: TaskRequest, *, cancel_event: asyncio.Event | None = None) -> RunResult:
        if self._running:
            raise RuntimeBusyError("Another rover task is already running")
        if request.kind == "agent" and self._provider is None:
            raise ConfigurationError("Agent tasks require a model provider")
        self._running = True
        try:
            try:
                deadline = self._clock() + self._settings.task_timeout_s
                async with asyncio.timeout(self._settings.task_timeout_s):
                    actions, observations, message = await self._execute(request, deadline, cancel_event)
            except TimeoutError:
                raise RunTimeoutError("Rover task exceeded its deadline") from None
            finally:
                stop, interrupted = await self._cleanup()
            if interrupted:
                raise asyncio.CancelledError
            _check_cancellation(cancel_event)
            return RunResult(
                request=request, actions=tuple(actions), observations=tuple(observations),
                stop=stop, message=message,
            )
        finally:
            self._running = False

    async def _cleanup(self) -> tuple[StopOutcome, bool]:
        stop = asyncio.create_task(self.best_effort_stop())
        interrupted = False
        while True:
            try:
                return await asyncio.shield(stop), interrupted
            except asyncio.CancelledError:
                if stop.cancelled():
                    return StopOutcome(acknowledged=False, error_code=DeviceError.code), interrupted
                interrupted = True

    async def _execute(
        self, request: TaskRequest, deadline: float, cancel_event: asyncio.Event | None,
    ) -> tuple[list[ActionRecord], deque[Observation], str | None]:
        observations = deque([await self._observe(cancel_event)], maxlen=_RETAINED_OBSERVATIONS)
        actions: list[ActionRecord] = []
        if request.kind == "look_around":
            turn = MoveAction(
                linear=0,
                angular=min(_LOOK_AROUND_ANGULAR, self._settings.max_wheel_command),
                duration_ms=min(_LOOK_AROUND_PULSE_MS, self._settings.max_pulse_ms),
            )
            for _ in range(_LOOK_AROUND_TURNS):
                actions.append(await self._move(turn, observations[-1], deadline, cancel_event))
                observations.append(await self._observe(cancel_event))
            self._remaining(deadline)
            return actions, observations, None

        assert request.goal is not None
        for index in range(self._settings.max_decisions):
            self._remaining(deadline)
            action = await self._decide(request.goal, observations[-1], tuple(actions), cancel_event)
            self._remaining(deadline)
            if isinstance(action, MoveAction):
                actions.append(await self._move(action, observations[-1], deadline, cancel_event))
            else:
                now = self._clock()
                actions.append(ActionRecord(action=action, started_at=now, completed_at=now))
                if isinstance(action, FinishAction):
                    return actions, observations, action.message
            if index + 1 < self._settings.max_decisions:
                observations.append(await self._observe(cancel_event))
        raise DecisionLimitError("Rover task reached its decision limit")

    async def _observe(self, cancel_event: asyncio.Event | None) -> Observation:
        status = await self._device_io(self._rover.get_status, cancel_event)
        frame = await self._device_io(self._camera.capture, cancel_event)
        return Observation(status=status, frame=frame)

    async def _device_io(
        self, operation: Callable[[], Coroutine[Any, Any, T]], cancel_event: asyncio.Event | None = None,
    ) -> T:
        timeout = DeviceTimeoutError("Device operation timed out")
        try:
            return await _bounded_io(operation, self._settings.device_timeout_s, timeout, cancel_event)
        except (DeviceError, RunError):
            raise
        except TimeoutError:
            raise timeout from None
        except Exception:
            raise DeviceError("Device operation failed") from None

    async def _decide(
        self, goal: str, observation: Observation, history: tuple[ActionRecord, ...],
        cancel_event: asyncio.Event | None,
    ) -> Action:
        provider = self._provider
        assert provider is not None
        timeout = ProviderTimeoutError("Model provider request timed out")
        try:
            action = await _bounded_io(
                lambda: provider.decide(goal, observation, history),
                self._settings.model_timeout_s, timeout, cancel_event,
            )
        except ProviderError:
            raise
        except TimeoutError:
            raise timeout from None
        except Exception:
            raise ProviderError("Model provider request failed") from None
        if not isinstance(action, (MoveAction, ObserveAction, FinishAction)):
            raise ProviderResponseError("Model provider returned an invalid decision")
        return action

    def _remaining(self, deadline: float) -> float:
        remaining = deadline - self._clock()
        if remaining <= 0:
            raise RunTimeoutError("Rover task exceeded its deadline")
        return remaining

    def _check_pulse_timing(self, action: MoveAction, observation: Observation, deadline: float) -> None:
        if self._remaining(deadline) < action.duration_ms / 1000:
            raise RunTimeoutError("Movement pulse does not fit the remaining task deadline")
        age = self._clock() - observation.frame.request_started_at
        if not 0 <= age <= self._settings.observation_max_age_s:
            raise StaleObservationError("The movement decision's observation is stale")

    async def _move(
        self, action: MoveAction, observation: Observation, deadline: float, cancel_event: asyncio.Event | None,
    ) -> ActionRecord:
        _check_cancellation(cancel_event)
        if not self._settings.motion_enabled:
            raise MotionGuardError("Rover motion is disabled")
        if not 1 <= action.duration_ms <= self._settings.max_pulse_ms:
            raise MotionGuardError("Movement pulse exceeds the configured duration limit")
        left = action.linear - action.angular
        right = action.linear + action.angular
        if not (abs(left) <= self._settings.max_wheel_command and abs(right) <= self._settings.max_wheel_command):
            raise MotionGuardError("Mixed wheel command exceeds the configured limit")
        self._check_pulse_timing(action, observation, deadline)
        owner = asyncio.current_task()
        assert owner is not None
        previous_cancellations = owner.cancelling()
        status = await self._device_io(self._rover.get_status, cancel_event)
        if status.motors.emergency_stop:
            raise MotionGuardError("Rover emergency stop is active")
        if status.low_battery:
            raise MotionGuardError("Rover reports low battery")
        if status.motors.left != 0 or status.motors.right != 0:
            raise MotionGuardError("Rover reports nonzero motor commands")

        async def pulse() -> ActionRecord:
            # A direct cancel may already be pending on the owner while this I/O task starts.
            if owner.cancelling() > previous_cancellations:
                raise asyncio.CancelledError
            _check_cancellation(cancel_event)
            self._check_pulse_timing(action, observation, deadline)
            started_at = self._clock()
            acknowledgment = parse_move_acknowledgment(await self._rover.move(action))
            return ActionRecord(
                action=action, started_at=started_at, completed_at=self._clock(),
                acknowledged_move=acknowledgment,
            )

        record = await self._device_io(pulse, cancel_event)
        self._remaining(deadline)
        return record
