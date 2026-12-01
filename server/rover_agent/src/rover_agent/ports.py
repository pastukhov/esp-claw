"""Async boundaries consumed by orchestration and implemented by adapters."""

from collections.abc import Sequence
from typing import Protocol

from .models import Action, ActionRecord, CapturedFrame, MoveAction, Observation, RoverStatus


class RoverPort(Protocol):
    async def get_status(self) -> RoverStatus: ...

    async def move(self, action: MoveAction) -> dict:
        """Return ok: true, action: move_complete, and the acknowledged command parameters."""
        ...

    async def stop(self) -> None: ...


class CameraPort(Protocol):
    async def get_status(self) -> dict: ...
    async def capture(self) -> CapturedFrame: ...


class DecisionProvider(Protocol):
    async def decide(
        self, goal: str, observation: Observation, history: Sequence[ActionRecord]
    ) -> Action: ...
