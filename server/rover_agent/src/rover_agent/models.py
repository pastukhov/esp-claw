"""Domain inputs, observations, and public run metadata."""

from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    computed_field,
    model_validator,
)

from .config import MAX_PULSE_MS


MAX_GOAL_LENGTH = 2000
MAX_MESSAGE_LENGTH = 2000
FiniteFloat = Annotated[float, Field(allow_inf_nan=False)]
NormalizedFloat = Annotated[FiniteFloat, Field(ge=-1, le=1)]
PulseMilliseconds = Annotated[int, Field(ge=1, le=MAX_PULSE_MS)]
Goal = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_GOAL_LENGTH)]
Message = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_MESSAGE_LENGTH)]


class _DomainModel(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid", hide_input_in_errors=True)


class MoveAction(_DomainModel):
    kind: Literal["move"] = "move"
    linear: NormalizedFloat
    angular: NormalizedFloat
    duration_ms: PulseMilliseconds


class ObserveAction(_DomainModel):
    kind: Literal["observe"] = "observe"


class FinishAction(_DomainModel):
    kind: Literal["finish"] = "finish"
    message: Message


Action = Annotated[MoveAction | ObserveAction | FinishAction, Field(discriminator="kind")]


class _Telemetry(_DomainModel):
    model_config = ConfigDict(extra="ignore")


class MoveAcknowledgment(_Telemetry):
    """Firmware-reported command parameters after its own limits are applied."""

    linear: NormalizedFloat
    angular: NormalizedFloat
    duration_ms: PulseMilliseconds


class MotorStatus(_Telemetry):
    left: FiniteFloat
    right: FiniteFloat
    emergency_stop: bool


class PowerStatus(_Telemetry):
    present: bool | None = None
    voltage: FiniteFloat | None = None
    current_ma: FiniteFloat | None = None
    charging: bool | None = None
    low_battery: bool | None = None


class RoverStatus(_Telemetry):
    motors: MotorStatus
    power: PowerStatus | None = None
    state: str | None = None

    @property
    def low_battery(self) -> bool | None:
        return self.power.low_battery if self.power is not None else None


class CapturedFrame(_DomainModel):
    jpeg: bytes = Field(exclude=True, repr=False, min_length=1)
    request_started_at: FiniteFloat
    received_at: FiniteFloat

    @model_validator(mode="after")
    def _ordered(self) -> "CapturedFrame":
        if self.received_at < self.request_started_at:
            raise ValueError("receive time precedes the request")
        return self

    @computed_field
    @property
    def size_bytes(self) -> int:
        return len(self.jpeg)


class Observation(_DomainModel):
    status: RoverStatus
    frame: CapturedFrame


class ActionRecord(_DomainModel):
    action: Action
    started_at: FiniteFloat
    completed_at: FiniteFloat
    acknowledged_move: MoveAcknowledgment | None = None

    @model_validator(mode="after")
    def _validate_record(self) -> "ActionRecord":
        if self.completed_at < self.started_at:
            raise ValueError("completion time precedes the action start")
        if self.acknowledged_move is not None and not isinstance(self.action, MoveAction):
            raise ValueError("movement acknowledgment requires a move action")
        return self


class TaskRequest(_DomainModel):
    kind: Literal["agent", "look_around"]
    goal: Goal | None = None

    @model_validator(mode="after")
    def _validate_goal(self) -> "TaskRequest":
        if self.kind == "agent" and self.goal is None:
            raise ValueError("agent tasks require a goal")
        if self.kind == "look_around" and self.goal is not None:
            raise ValueError("look_around tasks do not accept a goal")
        return self


class StopOutcome(_DomainModel):
    """Acknowledgment of the stop request from the device."""

    acknowledged: bool
    error_code: str | None = None


class RunResult(_DomainModel):
    request: TaskRequest
    actions: tuple[ActionRecord, ...] = ()
    observations: tuple[Observation, ...] = ()
    stop: StopOutcome
    message: Message | None = None

    @property
    def frames(self) -> tuple[CapturedFrame, ...]:
        return tuple(observation.frame for observation in self.observations)

    def summary(self) -> dict:
        return self.model_dump(mode="json", exclude_none=True)
