"""Offline ports with observable calls and optional asynchronous handlers."""

from collections import deque

from rover_agent.models import CapturedFrame, RoverStatus


IDLE = RoverStatus(state="idle", motors={"left": 0, "right": 0, "emergency_stop": False})


class FakeClock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class FakeRover:
    def __init__(self, events):
        self.events = events
        self.moves = []
        self.status_handler = None
        self.move_handler = None
        self.stop_handler = None

    async def get_status(self):
        self.events.append("status")
        if self.status_handler is not None:
            return await self.status_handler()
        return IDLE

    async def move(self, action):
        self.events.append("move")
        self.moves.append(action)
        if self.move_handler is not None:
            acknowledgment = await self.move_handler(action)
            if acknowledgment is not None:
                return acknowledgment
        return {
            "ok": True, "action": "move_complete", "linear": action.linear,
            "angular": action.angular, "duration_ms": action.duration_ms,
        }

    async def stop(self):
        self.events.append("stop")
        if self.stop_handler is not None:
            await self.stop_handler()


class FakeCamera:
    def __init__(self, events, clock):
        self.events = events
        self.clock = clock
        self.capture_handler = None
        self.captures = 0

    async def get_status(self):
        return {"ok": True, "camera_initialized": True}

    async def capture(self):
        self.events.append("capture")
        self.captures += 1
        start = self.clock()
        if self.capture_handler is not None:
            await self.capture_handler()
        return CapturedFrame(
            jpeg=b"\xff\xd8" + bytes([self.captures]) + b"\xff\xd9",
            request_started_at=start, received_at=self.clock(),
        )


class FakeProvider:
    def __init__(self, events, actions):
        self.events = events
        self.actions = deque(actions)
        self.calls = []
        self.decide_handler = None

    async def decide(self, goal, observation, history):
        self.events.append("decide")
        self.calls.append((goal, observation, tuple(history)))
        if self.decide_handler is not None:
            await self.decide_handler()
        return self.actions.popleft()
