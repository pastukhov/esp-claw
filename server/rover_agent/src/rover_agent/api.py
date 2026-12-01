"""Loopback HTTP interface and single-task ownership on one asyncio event loop."""

import asyncio
from collections import OrderedDict
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from http import HTTPStatus
from typing import Protocol
from uuid import uuid4

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from .composition import error_code, open_runtime
from .config import Settings
from .models import RunResult, StopOutcome, TaskRequest


_TERMINAL_LIMIT = 8


class TaskRuntime(Protocol):
    async def run(self, request: TaskRequest, *, cancel_event: asyncio.Event) -> RunResult: ...
    async def best_effort_stop(self) -> StopOutcome: ...


@dataclass
class _ActiveTask:
    id: str
    kind: str
    cancellation: asyncio.Event = field(default_factory=asyncio.Event)
    status: str = "queued"
    owner: asyncio.Task[dict] = field(init=False)

    def summary(self) -> dict:
        return {
            "id": self.id,
            "kind": self.kind,
            "status": self.status,
            "cancel_requested": self.cancellation.is_set(),
        }

    def cancel(self) -> None:
        if not self.cancellation.is_set() and not self.owner.done():
            self.cancellation.set()
            self.owner.cancel()


class _TaskService:
    def __init__(self, runtime: TaskRuntime) -> None:
        self._runtime = runtime
        self._active: _ActiveTask | None = None
        self._terminal: OrderedDict[str, dict] = OrderedDict()
        self._stop_task: asyncio.Task[StopOutcome] | None = None
        self._shutting_down = False

    def _stopping(self) -> bool:
        return self._stop_task is not None and not self._stop_task.done()

    def state(self) -> dict:
        active = self._active
        if active is not None:
            return {"status": active.status, "active_task": active.summary()}
        return {"status": "stopping" if self._stopping() else "idle", "active_task": None}

    def start(self, request: TaskRequest) -> dict:
        # Route admission and publication contain no await, so other handlers see either state.
        if self._shutting_down or self._active is not None or self._stopping():
            raise HTTPException(HTTPStatus.CONFLICT, "Rover task service is busy")
        task = _ActiveTask(id=uuid4().hex, kind=request.kind)
        summary = task.summary()
        task.owner = asyncio.create_task(self._run(task, request))
        self._active = task
        task.owner.add_done_callback(self._finish)
        return summary

    def lookup(self, task_id: str, *, cancel: bool = False) -> dict:
        if self._active is not None and self._active.id == task_id:
            if cancel:
                self._active.cancel()
            return self._active.summary()
        try:
            return self._terminal[task_id]
        except KeyError:
            raise HTTPException(HTTPStatus.NOT_FOUND, "Task not found") from None

    async def _run(self, task: _ActiveTask, request: TaskRequest) -> dict:
        task.status = "running"
        try:
            result = await self._runtime.run(request, cancel_event=task.cancellation)
            if task.cancellation.is_set():
                raise asyncio.CancelledError
            return {"status": "succeeded", "result": result.summary()}
        except Exception as error:
            return {"status": "failed", "error": {"code": error_code(error)}}

    def _finish(self, owner: asyncio.Task[dict]) -> None:
        # The callback also runs if cancellation prevented the coroutine's first step.
        task = self._active
        assert task is not None and task.owner is owner
        summary = task.summary()
        if owner.cancelled():
            summary["status"] = "cancelled"
        else:
            summary.update(owner.result())
        self._terminal[task.id] = summary
        if len(self._terminal) > _TERMINAL_LIMIT:
            self._terminal.popitem(last=False)
        self._active = None

    async def _send_stop(self) -> StopOutcome:
        try:
            return await self._runtime.best_effort_stop()
        except Exception as error:
            return StopOutcome(acknowledged=False, error_code=error_code(error))

    def _begin_stop(self) -> asyncio.Task[StopOutcome]:
        if self._active is not None:
            self._active.cancel()
        if not self._stopping():
            self._stop_task = asyncio.create_task(self._send_stop())
        assert self._stop_task is not None
        return self._stop_task

    async def stop(self) -> dict:
        outcome = await asyncio.shield(self._begin_stop())
        return outcome.model_dump(mode="json", exclude_none=True)

    async def shutdown(self) -> None:
        self._shutting_down = True
        active = self._active
        stop = self._begin_stop()
        if active is None:
            await stop
        else:
            # A cancelled owner completes only after the runtime's terminal cleanup.
            await asyncio.gather(active.owner, stop, return_exceptions=True)


def create_app(
    settings: Settings | None = None,
    *,
    runtime: TaskRuntime | None = None,
    device_client: httpx.AsyncClient | None = None,
    provider_client: httpx.AsyncClient | None = None,
) -> FastAPI:
    """Create an idle app. An injected runtime or HTTP client remains caller-owned."""
    if runtime is not None and (device_client is not None or provider_client is not None):
        raise ValueError("Inject a runtime or HTTP clients")

    @asynccontextmanager
    async def service_lifespan(app: FastAPI) -> AsyncIterator[None]:
        if runtime is not None:
            async with _task_lifespan(app, runtime):
                yield
            return
        config = settings if settings is not None else Settings.from_env()
        async with open_runtime(config, device_client=device_client, provider_client=provider_client) as parts:
            async with _task_lifespan(app, parts.runtime):
                yield

    app = FastAPI(lifespan=service_lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_request: Request, _error: RequestValidationError) -> JSONResponse:
        return JSONResponse({"detail": "Invalid task request"}, status_code=HTTPStatus.UNPROCESSABLE_ENTITY)

    @app.get("/health")
    async def health() -> dict:
        return {"status": "ok"}

    @app.get("/state")
    async def state() -> dict:
        return app.state.tasks.state()

    @app.post("/tasks", status_code=HTTPStatus.ACCEPTED)
    async def start(request: TaskRequest) -> dict:
        return app.state.tasks.start(request)

    @app.get("/tasks/{id}")
    async def lookup(id: str) -> dict:
        return app.state.tasks.lookup(id)

    @app.post("/tasks/{id}/cancel")
    async def cancel(id: str) -> dict:
        return app.state.tasks.lookup(id, cancel=True)

    @app.post("/stop")
    async def stop() -> dict:
        return await app.state.tasks.stop()

    return app


@asynccontextmanager
async def _task_lifespan(app: FastAPI, runtime: TaskRuntime) -> AsyncIterator[None]:
    service = _TaskService(runtime)
    app.state.tasks = service
    try:
        yield
    finally:
        await service.shutdown()
