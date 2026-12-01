# Rover Agent operator guide

Rover Agent runs on a Linux host on the same network as Wave Rover and M5Camera.
It reads their status, captures JPEGs, and runs either a deterministic scan or a
goal interpreted by a configured vision model. The same execution limits apply
to the CLI and the local HTTP service.

Use one controller per rover. Run the direct CLI and the HTTP service at
separate times, and coordinate with any other controller that can reach the
firmware. A service worker owns only its own tasks. The rover firmware has no
exclusive controller lease.

## Install and test

From the repository root with Python 3.12 or newer:

```bash
python3.12 -m venv .venv-rover
. .venv-rover/bin/activate
python -m pip install ./server/rover_agent
rover-agent --help
(cd server/rover_agent && python -m unittest discover -s tests -v)
```

The test suite uses in-process fixtures for the devices, model, and API. Live
operation requires that the Linux host resolve the device names or use
configured addresses. The device clients connect directly and ignore
environment proxies.

## Configuration

The CLI reads environment variables at invocation. The service reads them at
startup. The example file is optional and is loaded only when sourced
explicitly or referenced by systemd.

```bash
install -m 0600 server/rover_agent/.env.example ./rover-agent.env
# Edit the device URLs and any needed model settings or tokens.
set -a
. ./rover-agent.env
set +a
```

| Variable | Default | Meaning |
| --- | --- | --- |
| `ROVER_AGENT_ROVER_MCP_URL` | `http://wave-rover.local/mcp` | Wave Rover MCP endpoint |
| `ROVER_AGENT_CAMERA_MCP_URL` | `http://m5camera.local/mcp` | M5Camera MCP endpoint |
| `ROVER_AGENT_CAMERA_CAPTURE_URL` | `http://m5camera.local/capture.jpg` | Direct JPEG URL on the camera MCP origin |
| `ROVER_AGENT_ROVER_TOKEN` | Unset | Optional Wave Rover bearer token |
| `ROVER_AGENT_CAMERA_TOKEN` | Unset | Optional M5Camera bearer token for MCP and JPEG requests |
| `ROVER_AGENT_PROVIDER_BASE_URL` | Unset | OpenAI-compatible base URL, for example `http://127.0.0.1:8000/v1` |
| `ROVER_AGENT_PROVIDER_MODEL` | Unset | Vision model name, 1–256 characters |
| `ROVER_AGENT_PROVIDER_API_KEY` | Unset | Optional model provider bearer token |
| `ROVER_AGENT_MOTION_ENABLED` | `false` | Permit movement pulses |
| `ROVER_AGENT_MAX_WHEEL_COMMAND` | `0.25` | Absolute limit on both mixed wheel commands, in (0, 1] |
| `ROVER_AGENT_MAX_PULSE_MS` | `250` | Maximum requested pulse duration, 1–3000 ms |
| `ROVER_AGENT_MAX_DECISIONS` | `8` | Integer agent decision limit, 1–64 |
| `ROVER_AGENT_TASK_TIMEOUT_S` | `120` | Whole task execution deadline, in (0, 3600] seconds |
| `ROVER_AGENT_MODEL_TIMEOUT_S` | `30` | Per-model-request deadline, in (0, 300] seconds |
| `ROVER_AGENT_OBSERVATION_MAX_AGE_S` | `15` | Age limit from the start of JPEG acquisition, in (0, 3600] seconds |
| `ROVER_AGENT_DEVICE_TIMEOUT_S` | `3` | Per-device-operation deadline, including each stop attempt, in (0, 300] seconds |
| `ROVER_AGENT_MAX_IMAGE_BYTES` | `2097152` (2 MiB) | Integer JPEG byte limit, 1–8,388,608 bytes |

URLs use absolute HTTP(S) addresses with no embedded credentials, queries, or
fragments. Use the same scheme, host, and effective port for both camera URLs.
An empty value unsets an optional field. Booleans accept `true`/`false`,
`yes`/`no`, `on`/`off`, and `1`/`0`.

Set both provider base URL and model for an agent task. The provider must accept
a non-streaming `POST /chat/completions` relative to the base URL and support
image input. The request sends the current JPEG as a data URI, the goal, compact
rover status, recent action history, and the configured motion permission and
limits. A decision is one supported tool call or plain finish text. `observe`
and `finish` are always available. `move` is offered when motion is enabled,
and the executor independently enforces the motion settings. A configured
external provider receives the image bytes and goal. The deterministic scan and
device commands work without model settings.

## Direct CLI

```bash
rover-agent status
rover-agent observe --output ./observation.jpg
rover-agent run --goal 'Describe the visible area and finish.'
ROVER_AGENT_MOTION_ENABLED=true rover-agent look-around --output ./scan
```

- `status` prints normalized rover telemetry and the camera status object.
- `observe` writes one JPEG and prints the path, rover status, and local
  acquisition metadata. Its parent directory must exist.
- `run` prints action and observation metadata, the finish message if present,
  and the terminal stop acknowledgment.
- `look-around` creates the output directory if needed. It captures one frame,
  then captures another after each of three positive-angular, zero-linear
  pulses. Each pulse uses the smaller of 0.2 or the configured wheel command
  limit and the smaller of 150 ms or the configured pulse duration limit. Output
  files are `frame-01.jpg` through `frame-04.jpg`.

Successful commands print JSON on standard output. The CLI reserves every
requested JPEG path before contacting the devices and refuses existing paths.
An interrupted or failed write removes files created by the command when
possible. An abrupt process exit can leave incomplete files.

Configuration, protocol, and runtime failures produce an error code on
standard error and a nonzero exit. An otherwise completed run with an
unacknowledged stop still prints its result and exits nonzero. SIGINT during a
task sends it through bounded stop cleanup and exits with status 130.

## HTTP service

```bash
rover-agent serve
```

The service starts idle at `127.0.0.1:8765` and uses one uvicorn worker.
The local API is unauthenticated. Reach it from a remote workstation through an
SSH tunnel to the Linux host:

```bash
ssh -N -L 8765:127.0.0.1:8765 rover-host
```

Send these requests from the host or through the tunnel:

```bash
base=http://127.0.0.1:8765
curl -fsS "$base/health"
curl -fsS "$base/state"
task_id=$(curl -fsS -X POST "$base/tasks" \
  -H 'Content-Type: application/json' \
  --data '{"kind":"agent","goal":"Describe the visible area and finish."}' \
  | python3 -c 'import json, sys; print(json.load(sys.stdin)["id"])')
curl -fsS "$base/tasks/$task_id"
curl -fsS -X POST "$base/tasks/$task_id/cancel"
curl -fsS -X POST "$base/stop"
```

| Method and route | Behavior |
| --- | --- |
| `GET /health` | Local liveness, without calling the devices |
| `GET /state` | `status` and `active_task`. If there is no active task, reports `idle` or `stopping` while an explicit stop is in flight |
| `POST /tasks` | Accepts a valid task with 202 and its `id`. Returns 409 while a task, explicit stop, or shutdown owns control. Invalid input returns 422 |
| `GET /tasks/{id}` | Task summary. Returns 404 for an unknown or evicted task |
| `POST /tasks/{id}/cancel` | Requests cancellation. Returns the current summary and leaves a terminal summary unchanged. Returns 404 for an unknown or evicted task |
| `POST /stop` | Requests active task cancellation and issues a bounded stop. Returns `acknowledged` and an `error_code` on failure |

An `agent` request requires a goal of 1–2000 characters after trimming.
`{"kind":"look_around"}` runs the deterministic scan with no goal. Enable
movement in the service environment before submitting scans. The API has one
active task and no backlog. Status progresses through `queued` and `running`
to `succeeded`, `failed`, or `cancelled`. A `cancel_requested` flag can
appear while terminal cleanup is still running. A success includes `result`
and its stop outcome. A failure includes an `error.code`. A running task
keeps ownership through cleanup, and an explicit stop holds admission until
its request completes.

The service retains only the eight most recent terminal summaries in memory.
Summaries contain metadata and omit JPEG bytes. Use the direct CLI to save
captures. Each completed move in the model history and successful CLI or API
result keeps the requested `action` and the firmware's `acknowledged_move`
parameters. Firmware can clamp `linear` to its own limit. These fields describe
commands and provide no measurement of wheel speed or distance.

On shutdown, uvicorn allows one second for pending HTTP requests to drain
before service cleanup starts. The service then cancels active work, waits for
cleanup, and requests a bounded stop. Restart begins with an empty task history.

## systemd example

On the Linux host, install the package in the location used by the example
unit. Run the installation commands from the repository root.

```bash
sudo useradd --system --user-group --no-create-home --shell /usr/sbin/nologin rover-agent
sudo python3.12 -m venv /opt/rover-agent
sudo /opt/rover-agent/bin/python -m pip install ./server/rover_agent
sudo install -d -m 0750 /etc/rover-agent
sudo install -m 0600 server/rover_agent/.env.example /etc/rover-agent/rover-agent.env
sudoedit /etc/rover-agent/rover-agent.env
sudo install -m 0644 server/rover_agent/deploy/rover-agent.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now rover-agent.service
systemctl status rover-agent.service
```

The unit starts `rover-agent serve` as the dedicated user with the configured
EnvironmentFile. A restart returns the service to idle. To apply changes to the
environment file, use `sudo systemctl restart rover-agent.service`.

## Physical limits

- Movement inputs are normalized commands in [-1, 1]. The executor checks both
  `linear - angular` and `linear + angular` against the wheel command limit,
  checks recent observation age and current motor/power status, and refuses
  motion when reported outputs are nonzero, the emergency stop is active, or
  low battery is reported. The telemetry describes commanded outputs and
  supplies no measured wheel speed or obstacle detection.
- The scan has no odometry or calibrated turn angle. It cannot guarantee a
  full rotation or a return to the same heading.
- The camera timestamp fields are local monotonic times for request start and
  receive completion. Camera buffering and transfer time make sensor exposure
  time uncertain.
- Cancellation prevents future pulses. The current firmware motor worker can
  keep reapplying outputs for an accepted pulse after `rover.stop`. HTTP
  processing may delay a stop request. Duration settings bound the requested
  duration. The firmware worker ends the command when it observes the MCU
  deadline. It sleeps for 50 ms between checks, and scheduling can delay the
  next check. Neither the MCU deadline nor the server deadline guarantees a
  physical cutoff at that instant.
- A movement timeout leaves the physical outcome unknown. The runtime fails
  the task, attempts a bounded stop, and neither retries the move nor continues
  the plan. Check the physical rover state before starting another task.
- Verification uses offline protocol fixtures. On-device timing, movement,
  and stop behavior require hardware validation.
