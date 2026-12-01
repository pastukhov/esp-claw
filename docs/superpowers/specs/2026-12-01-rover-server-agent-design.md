# Nearby-server runtime for Ai rover

## Decision and scope

Move orchestration, model calls, image handling, and behaviors into a small Python
process on a nearby Linux server. Wave Rover and M5Camera remain independent
device tools. The user requested the plan and delegated implementation to Sol;
this document records the already agreed direction, not a new approval gate.

The first delivery is an installable package under `server/rover_agent`, with a
CLI, a loopback HTTP service, offline tests, and an example systemd unit. It
includes a model-driven goal loop and a deterministic `look_around` behavior.
It does not deploy to hardware, flash firmware, change existing firmware, add
ROS, navigation/SLAM, persistent jobs, a web frontend, or an arbitrary tool/shell
execution framework. Microduck informs the bounded behavior/state separation;
its locomotion, simulation, and training stack is not a dependency.

The existing `application/wave_rover` already boots hardware and MCP without
`claw_core`. Therefore this change adds the server runtime; it need not remove
the general ESP-Claw framework used by other applications in this repository.
The repository's C/ESP-IDF style and firmware build requirements apply to firmware,
not this explicitly requested standalone Python package. General modularity and
ownership rules still apply. Operator documentation belongs in `docs/`.

## Verified device contracts

Wave Rover was inspected at `pastukhov/esp-claw` commit
`b88343315402be779f76411a4d6ddb286ba43055`; M5Camera at
`pastukhov/m5stack-camera-mcp` commit
`8039e505548eab5ada4db22d9873e20492b67197`.

| Device | Default endpoint | Contract used |
| --- | --- | --- |
| Wave Rover | `http://wave-rover.local/mcp` | HTTP POST JSON-RPC `tools/list`, `tools/call` |
| M5Camera | `http://m5camera.local/mcp` | Same HTTP subset; `camera_status` |
| Camera JPEG | `http://m5camera.local/capture.jpg` | One direct bounded GET, JPEG response |

Implement a deliberately small HTTP adapter for the deployed firmware's MCP
subset. Do not claim compatibility with every MCP transport or require SSE,
sessions, or initialization that the current devices/CLI do not require. Keep
transport behind interfaces so a standard MCP SDK adapter can replace it later.

Typical calls use `{"jsonrpc":"2.0","id":1,"method":"tools/call",
"params":{"name":"rover.get_status","arguments":{}}}`. Typical results
contain `result.content` with a `type: text` block whose `text` is serialized JSON.
Validate the HTTP response, JSON-RPC ID/envelope and error, MCP `isError`, and
inner `ok: false`. Reject malformed/ambiguous payloads; do not hide errors behind
empty success objects. Error messages must not expose bearer/API tokens or raw
untrusted response bodies.

`rover.get_status` includes `motors.left`, `motors.right`,
`motors.emergency_stop`, and optional power information. Top-level `state: idle`
does not imply zero motor outputs. Require finite numeric motor values and a
boolean emergency-stop flag before movement. Refuse nonzero commanded outputs,
an asserted emergency stop, or an asserted low-battery flag. These are commanded
outputs, not measured wheel motion or obstacle detection.

`rover.move` takes normalized `linear`, `angular` in [-1, 1], and integer
`duration_ms` in [1, 3000]. They are not metres/second or radians/second. Check
both mixed wheel commands, `linear - angular` and `linear + angular`, against
the runtime limit; individual-axis checks are insufficient. Successful calls
wait for the worker result and return `ok: true, action: move_complete` with the
acknowledged `linear`, `angular`, and `duration_ms`. Firmware may clamp `linear`
to its configured speed limit. These parameters are command telemetry and give
no measurement of physical speed or distance.
Inner failures include `ok: false, error: emergency_stop_active` and
`ok: false, action: preempted`. Only send `rover.stop` with `{}`. Never expose
emergency-stop clearing to the model.

The current motor worker re-applies outputs during an active pulse. `rover.stop`
does not cancel that worker or its queue, and HTTP handling can delay a stop.
Cancellation therefore prevents future pulses and requests a best-effort stop.
Immediate physical preemption is unverified. Duration limits bound the requested
duration. The firmware worker ends the command after it observes the MCU
deadline, sleeping for 50 ms between checks. Scheduler latency can further
delay the next check. Neither the MCU deadline nor the server deadline guarantees
a physical cutoff at that instant. An HTTP movement timeout leaves the physical
outcome unknown. Fail the task and skip any retry or continuation of its plan.

Camera `camera_capture` currently returns URL metadata and ignores advertised
`return_mode`/`timeout_ms`; fetching that URL captures another frame. Avoid the
double acquisition. Fetch the configured JPEG endpoint once and attach the
retrieved bytes to model requests. Do not send a private LAN URL to a cloud model.
Capture and MCP URLs must share the same camera origin, credentials must not be
forwarded through redirects, and JPEG size/MIME/basic signature must be checked.
Record monotonic request-start and receive times. They support local acquisition
deadlines but do not establish sensor exposure time; camera buffering and its
uptime timestamp must not be presented as precise frame-age evidence.

Relevant source files:

- `application/wave_rover/components/wave_rover_mcp/wave_rover_mcp.c`
- `application/wave_rover/components/wave_rover_mcp/wave_rover_mcp_tools.c`
- `application/wave_rover/components/wave_rover_mcp/wave_rover_mcp_state.c`
- `application/wave_rover/components/wave_rover_hal/wave_rover_motor.c`
- `application/wave_rover/components/wave_rover_config/wave_rover_config.c`
- Camera repository: `src/mcp_server.cpp`, `src/http_routes.cpp`, `include/config.h`

## Package and interfaces

Use Python >=3.12, `asyncio`, `httpx`, Pydantic, FastAPI, and uvicorn. Use standard
library `unittest` / `IsolatedAsyncioTestCase`; HTTP fixtures use MockTransport or
ASGITransport. These are available in the implementation environment. Keep runtime
dependencies in `pyproject.toml` and avoid a mandatory MCP SDK/provider SDK.

Modules own configuration, domain types, device transport, decision provider,
execution, API task lifecycle, and CLI composition respectively. Importing any
module must not open sockets or access hardware. Clients have explicit ownership
and close on shutdown. Accept injected clients/clocks/fakes for meaningful tests.

The task-1 public seam, also consumed by subsequent tasks:

```python
Settings.from_env(environ: Mapping[str, str] | None = None) -> Settings
RoverClient.get_status() -> Awaitable[RoverStatus]
RoverClient.move(action: MoveAction) -> Awaitable[dict]
RoverClient.stop() -> Awaitable[None]
CameraClient.get_status() -> Awaitable[dict]
CameraClient.capture() -> Awaitable[CapturedFrame]
DecisionProvider.decide(goal: str, observation: Observation,
                        history: Sequence[ActionRecord]) -> Awaitable[Action]
```

Domain types include validated `MoveAction`, `ObserveAction`, `FinishAction`,
`RoverStatus`, immutable `CapturedFrame` (JPEG bytes and monotonic bounds),
`Observation`, `ActionRecord`, `TaskRequest`, and `RunResult`. Action inputs reject
unknown fields, booleans as numbers, nonfinite values, and invalid durations.
Telemetry may contain additional fields. Task requests accept `kind: agent` with
a nonempty bounded goal, or `kind: look_around` without a goal. Run results contain
bounded action/observation metadata and captured frames; public JSON summaries
exclude binary data, configuration secrets, and model payloads.
An `ActionRecord` keeps the requested `action`. A completed move includes the
validated `acknowledged_move` parameters in provider history and result summaries.

## Execution and model contract

`RoverRuntime.run(request, *, cancel_event=None) -> RunResult` owns a task from
initial observation to terminal cleanup. It rejects a second concurrent run.
`RoverRuntime.observe() -> Observation` obtains device status and one image;
`RoverRuntime.best_effort_stop() -> StopOutcome` returns whether the stop request
was acknowledged, without claiming physical preemption. Cancellation is driven
by an event and/or asyncio task cancellation. Cleanup is bounded, preserves the
original outcome, and keeps the single-run lock until cleanup finishes.

For `agent`, acquire an observation, ask the provider for one action, validate and
execute it, and obtain another observation before the next decision. The model
never calls devices directly. It may request only `move`, `observe`, or `finish`.
Use a non-streaming OpenAI-compatible `/chat/completions` endpoint with a model
name and optional API key configured by the operator. Supply actual JPEG data as
a data URI, compact status and bounded action history, and explicit normalized
units. Include the effective motion permission, mixed-wheel command limit, and
requested duration limit in the model context. Advertise `move` only when
motion is enabled. Cap its schema's individual axes at the wheel limit and
`duration_ms` at the duration limit. Explain the mixed-wheel calculation in the
model instructions. Keep executor enforcement independent of the model schema.
Accept exactly one recognized function call or a nonempty plain-text completion.
Reject multiple, unknown, or malformed calls. Do not add a cloud-provider
fallback, movement retry, or arbitrary remote tool execution.

Immediately before sending any pulse, check cancellation, remaining task deadline,
the observation's monotonic acquisition age, action bounds, motion enablement,
and fresh motor/power status. Recheck age/cancellation after the status await.
Use the capture request-start time to conservatively include transfer latency.
Do not silently re-observe and then execute a decision made from the old frame.
A stale decision fails the task. Device, provider, and whole-task deadlines are
separate. Whole-task cancellation includes blocked network/model operations.
Recheck the task deadline after each move acknowledgment before any next capture
or decision-limit exit.

`look_around` is a deterministic state machine: observe, then repeat three bounded
positive-angular pulses followed by observations. Choose the turn command within
configured wheel/pulse limits. Produce four frames when successful; do not claim
a calibrated angle, 360-degree scan, or return to an exact heading. It uses the
same executor and guards as model actions and does not require an LLM.

Defaults (all documented and validated): motion disabled; max mixed wheel command
0.25; max pulse 250 ms; max 8 agent decisions; task deadline 120 s; model request
deadline 30 s; observation acquisition age 15 s; device I/O deadline 3 s; image
limit 2 MiB. Configurable pulse duration cannot exceed firmware's 3000 ms. Limits
and deadlines must be positive finite values with reasonable bounded counts.
All environment names use `ROVER_AGENT_`, with a supplied `.env.example` that
contains no secrets. An example configuration is not loaded implicitly.

## Operator interfaces and process lifecycle

CLI entrypoint `rover-agent`:

- `status`: query and print both device status objects.
- `observe --output FILE`: save the received JPEG and print capture/status metadata.
- `run --goal TEXT`: execute one agent goal and print a JSON result.
- `look-around --output DIR`: run the deterministic behavior and save its four JPEGs.
- `serve`: run one HTTP worker on `127.0.0.1:8765` by default.

Exit nonzero on configuration, protocol, execution, or cancellation failures;
never leak tokens in errors. SIGINT for an active CLI task follows the same
bounded cancellation/stop path. Saving a file is explicit and must not silently
overwrite existing output files.

HTTP API:

| Method | Route | Behavior |
| --- | --- | --- |
| GET | `/health` | Local liveness only; no device request |
| GET | `/state` | Current active task/idle summary; no device request |
| POST | `/tasks` | Validate request, accept 202, or reject 409 if occupied |
| GET | `/tasks/{id}` | Task summary; 404 if unknown/evicted |
| POST | `/tasks/{id}/cancel` | Mark cancellation and stop future work; 404 if unknown |
| POST | `/stop` | Cancel active work, issue bounded best-effort stop, report acknowledgment |

Task states: queued/running, succeeded, failed, cancelled. One process owns one
active task; there is no queued backlog. Retain at most eight completed summaries
and no completed images in the HTTP manager. Do not block request handling on
model inference. Acceptance/cancellation and state publication must be race-safe.
Shutdown rejects new work, cancels and joins the active task, requests bounded
stop, and closes owned clients. Startup is idle, performs no motor action, and
does not replay tasks. Use one uvicorn worker; the runtime cannot arbitrate other
independent physical controllers.

The systemd example starts `serve`, uses an EnvironmentFile, and restarts the
idle service rather than an old goal. Bind loopback by default and document an
SSH tunnel for remote use. External authenticated ingress is outside the MVP.

## Acceptance evidence and delivery

All tests use fixtures/fakes. Required evidence covers real wire envelopes,
error layers, image byte transfer, strict action validation, differential mixing,
stale decisions, nonzero motor outputs despite `state: idle`, cancellation during
provider/transport work, whole-task timeout, no movement retries, single-task
HTTP ownership, shutdown cleanup, idle restart, output files, and package/CLI
installation. Include a Python-only CI workflow scoped to changed package/docs.

Deliver a feature branch and draft PR, with test commands and observed results.
Do not merge, deploy, flash, or run network calls against physical devices.
Document unverified hardware behavior and the current stop/frame-time limitations.
Follow-up firmware work can add interruptible motor jobs/watchdog, an exclusive
controller lease, and capture IDs/timestamps; these are separate future changes.
