"""Operator commands for direct device access and the local HTTP service."""

import argparse
import asyncio
import json
import os
import sys
from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import BinaryIO

import uvicorn
from pydantic import ValidationError

from .api import create_app
from .composition import error_code, open_runtime
from .config import ConfigurationError, Settings
from .models import TaskRequest


_SERVICE_HOST = "127.0.0.1"
_SERVICE_PORT = 8765
_SERVICE_HTTP_DRAIN_S = 1
_SCAN_FILES = ("frame-01.jpg", "frame-02.jpg", "frame-03.jpg", "frame-04.jpg")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rover-agent", description="Operate Wave Rover and M5Camera")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("status", help="read both device statuses")
    observe = commands.add_parser("observe", help="capture one JPEG")
    observe.add_argument("--output", required=True, type=Path, metavar="FILE")
    run = commands.add_parser("run", help="execute a model-driven goal")
    run.add_argument("--goal", required=True, metavar="TEXT")
    scan = commands.add_parser("look-around", help="run three turn pulses and capture four JPEGs")
    scan.add_argument("--output", required=True, type=Path, metavar="DIR")
    commands.add_parser("serve", help=f"start the local service at {_SERVICE_HOST}:{_SERVICE_PORT}")
    return parser


@contextmanager
def _reserve_outputs(paths: Sequence[Path]) -> Iterator[list[BinaryIO]]:
    """Claim every output with exclusive creation before making device requests."""
    reserved = []
    try:
        with ExitStack() as stack:
            for path in paths:
                file = stack.enter_context(path.open("xb"))
                reserved.append((path, os.fstat(file.fileno()), file))
            yield [file for _, _, file in reserved]
    except BaseException:
        for path, original, _ in reserved:
            try:
                if os.path.samestat(original, path.lstat()):
                    path.unlink()
            except OSError:
                # A cleanup error must not replace the original command failure.
                pass
        raise


async def _execute(
    args: argparse.Namespace, settings: Settings, request: TaskRequest | None,
) -> tuple[dict, int]:
    async with open_runtime(settings) as parts:
        if args.command == "status":
            rover = await parts.rover.get_status()
            camera = await parts.camera.get_status()
            return {"rover": rover.model_dump(mode="json", exclude_none=True), "camera": camera}, 0
        if args.command == "observe":
            with _reserve_outputs([args.output]) as files:
                observation = await parts.runtime.observe()
                files[0].write(observation.frame.jpeg)
            return observation.model_dump(mode="json", exclude_none=True) | {"output": str(args.output)}, 0

        assert request is not None
        if args.command == "run":
            result = await parts.runtime.run(request)
            return result.summary(), int(not result.stop.acknowledged)

        args.output.mkdir(parents=True, exist_ok=True)
        paths = [args.output / name for name in _SCAN_FILES]
        with _reserve_outputs(paths) as files:
            result = await parts.runtime.run(request)
            for file, frame in zip(files, result.frames, strict=True):
                file.write(frame.jpeg)
        return result.summary() | {"outputs": [str(path) for path in paths]}, int(not result.stop.acknowledged)


def _fail(code: str, message: str | None = None, *, exit_code: int = 1) -> int:
    error = {"code": code}
    if message is not None:
        error["message"] = message
    print(json.dumps({"error": error}), file=sys.stderr)
    return exit_code


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        settings = Settings.from_env()
    except ConfigurationError as error:
        return _fail("configuration", str(error))

    request = None
    if args.command == "run":
        try:
            request = TaskRequest(kind="agent", goal=args.goal)
        except ValidationError:
            return _fail("invalid_task", "Goal must contain 1–2000 characters after trimming")
        if settings.provider_base_url is None or settings.provider_model is None:
            return _fail("configuration", "Set ROVER_AGENT_PROVIDER_BASE_URL and ROVER_AGENT_PROVIDER_MODEL")
    elif args.command == "look-around":
        request = TaskRequest(kind="look_around")

    try:
        if args.command == "serve":
            uvicorn.run(
                create_app(settings), host=_SERVICE_HOST, port=_SERVICE_PORT, workers=1,
                timeout_graceful_shutdown=_SERVICE_HTTP_DRAIN_S,
            )
            return 0
        result, exit_code = asyncio.run(_execute(args, settings, request))
        print(json.dumps(result, ensure_ascii=False))
        return exit_code
    except (KeyboardInterrupt, asyncio.CancelledError):
        return _fail("cancelled", exit_code=130)
    except FileExistsError:
        return _fail("output_exists", "An output path already exists")
    except OSError:
        return _fail("io_error")
    except Exception as error:
        return _fail(error_code(error))
