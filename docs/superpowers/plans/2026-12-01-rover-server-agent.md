# Ai rover nearby-server runtime Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace embedded agent orchestration with a reviewable Python service beside the rover, retaining the existing independent rover and camera tools.

**Architecture:** Small typed HTTP device adapters feed an observation/action runtime; a bounded executor owns all movement. An OpenAI-compatible vision provider chooses one typed action. CLI and loopback HTTP entrypoints share the runtime. One active task, no replay, no firmware change.

**Tech Stack:** Python >=3.12, asyncio, httpx, Pydantic, FastAPI, uvicorn, setuptools, stdlib unittest.

**Spec:** `docs/superpowers/specs/2026-12-01-rover-server-agent-design.md`

## Global Constraints

- Use an isolated worktree on branch `feat/rover-server-agent`, based on `b88343315402be779f76411a4d6ddb286ba43055`.
- The user has accepted server-side Python and requested Sol implementation. The controller writes this plan, dispatches fresh Sol implementers sequentially, reviews each task and the complete branch, and prepares a draft PR. No repeated approval gate is needed for this authorized scope.
- Root AGENTS.md modularity rules apply. Firmware-specific C style/build rules do not apply to the separately requested Python package. No existing firmware, site pages, or device configuration changes.
- Never call physical devices or a paid model endpoint in tests. No deployment, flashing, merge, or robot motion. Use injected httpx MockTransport/ASGITransport and fakes.
- Use only the current devices' HTTP JSON-RPC subset; the SDK/streaming transport is not required. Camera capture is a single direct same-origin GET. Read the spec's verified wire/stop/timestamp limitations.
- No arbitrary tools/shell, no model-controlled emergency-stop reset, no movement retries, no unbounded task/image/history retention, and no secret-bearing logs/errors.
- Runtime motion is disabled by default. Before dispatching a move, the runtime checks mixed wheel commands, requested duration, current status, observation age, cancellation, and the whole-task deadline.
- Add user-facing documentation in `docs/`; package README may link to it. Do not update bilingual website mirrors or build the unrelated website.
- Use meaningful behavioral tests before implementation. Baseline `python3 tools/rover_cli.py --help` succeeded; no existing server test suite exists. Each task records commands and commits in its report; no blanket firmware tests.
- Follow module interfaces below. If a necessary interface adjustment is discovered, notify the controller with evidence and update dependent interfaces together before continuing; do not silently diverge.

## Review Focus

1. **Wire and image truth:** error envelopes, token redaction, response IDs, byte/MIME limits, same-origin capture, and one real JPEG embedded in the model request (tasks 1/2).
2. **Physical command guards:** normalized units, differential wheel mixing, strict numeric types, finite values, active motor outputs, emergency stop/low battery, no retry after unknown outcomes (tasks 1/2).
3. **Await-boundary races:** cancellation/stale decisions after provider/status awaits, blocked I/O deadlines, lock ownership through cleanup, no next pulse after cancel (tasks 2/3).
4. **Lifecycle and retention:** one active task, 409 conflicts, bounded terminal summaries, no completed image retention, idle startup/restart, shutdown cancellation/client cleanup (task 3).
5. **Operational usability:** installable package, CLI/config defaults, read-only status, explicit image output, systemd idle startup, truthful limits and executable examples (task 3 and final review).

---

### Task 1: Package, validated contracts, and current-device adapters

**Files:**

- Create `server/rover_agent/pyproject.toml`, `server/rover_agent/.gitignore`.
- Create `server/rover_agent/src/rover_agent/{__init__,config,models,ports,devices}.py`.
- Create `server/rover_agent/tests/{__init__,test_config,test_devices}.py` and narrowly useful fixture helpers.

**Interfaces:**

- Produces `Settings.from_env(environ=None)` using `ROVER_AGENT_` names and defaults/bounds in the spec. Secrets must be excluded from serialized config/errors. Validate HTTP URLs and camera same-origin capture; allow optional bearer credentials for both devices and optional provider API key.
- Produces strict action types `MoveAction(linear, angular, duration_ms)`, `ObserveAction`, `FinishAction(message)`, union `Action`; domain `RoverStatus`, `CapturedFrame(jpeg, request_started_at, received_at)`, `Observation(status, frame)`, `ActionRecord`, `TaskRequest`, `RunResult`, `StopOutcome`. Use a clear discriminant and JSON summaries without image bytes.
- Produces protocol interfaces `RoverPort.get_status/move/stop`, `CameraPort.get_status/capture`, and `DecisionProvider.decide(goal, observation, history)` with async methods matching the spec. Document constructor/client ownership and exact fields in the implementation report so task 2 can consume them without guessing.
- Produces `RoverClient` and `CameraClient`, using an explicitly injected httpx AsyncClient. Transport client ownership remains with the composition layer. Protocol errors are typed and do not contain raw device bodies/tokens. No retry layer.
- Consumes existing firmware contracts from the spec and source; no new firmware dependencies.

- [x] Step 1: Write focused failing tests for defaults/environment conversion; finite/strict numeric validation and extra action arguments; camera-origin mismatch; successful text-JSON wire responses; mismatched IDs, JSON-RPC errors, MCP `isError`, inner `ok:false`, malformed payloads, HTTP/auth failures.
- [x] Step 2: Run `PYTHONPATH=src python3 -m unittest discover -s tests -v` from `server/rover_agent`; confirm the new tests fail due to missing behavior.
- [x] Step 3: Implement config, models, ports, and package metadata. Put setuptools source discovery under `src`; declare the CLI entrypoint for task 3 or add it there when implemented. Keep implementation small and typed.
- [x] Step 4: Implement tools/list and tools/call against the deployed POST-only JSON-RPC subset. Rover status must parse actual motor outputs; move uses the current normalized fields; stop sends `{}`. Validate complete successful move/stop responses. Do not swallow cancellation.
- [x] Step 5: Add and run failing image tests for one direct GET, request/receive clock metadata, JPEG MIME/signature, bounded streaming size, redirects, failures, and absence of bearer leakage. Implement bounded capture without a preceding `camera_capture` request. Do not interpret camera uptime as Unix or exposure time.
- [x] Step 6: Run the complete new package suite, inspect the diff for scope/secret issues, and commit `feat(rover-agent): add typed device adapters and configuration`. Write a detailed task report with tests, ownership, interface fields, and any justified deviation.

### Task 2: Vision decisions, bounded executor, and deterministic behavior

**Files:**

- Create `server/rover_agent/src/rover_agent/{provider,runtime}.py`.
- Create `server/rover_agent/tests/{test_provider,test_runtime}.py` and reusable fakes.
- Modify task-1 models/ports only when a necessary contract detail is coordinated with the controller.

**Interfaces:**

- Consumes task-1 Settings/domain/ports and injected httpx client.
- Produces `ChatCompletionProvider.decide(goal, observation, history) -> Action`; OpenAI-compatible `/chat/completions`, configured model/key, nonstreaming, one of move/observe/finish or nonempty text completion. Embed `data:image/jpeg;base64,...`, not the camera URL. No SDK requirement.
- Produces `RoverRuntime(settings, rover, camera, provider=None, ...)`, `run(request, *, cancel_event=None) -> RunResult`, `observe() -> Observation`, and `best_effort_stop() -> StopOutcome`. Keep an injectable monotonic clock and explicit single-run ownership. Typed execution errors distinguish configuration/guard/staleness/device/provider/timeout from cancellation without exposing raw payloads.
- RunResult retains at most the bounded observations/frames needed by CLI; service task summaries can omit all bytes. Runtime does not persist files or create HTTP task IDs.
- Consumed by task-3 CLI and HTTP lifecycle manager; report exact public signatures and result/exception fields.

- [x] Step 1: Add failing provider tests verifying model/key/base URL, bounded history, actual JPEG data URI, recognized single calls/text completion, rejection of multiple/unknown tools, bad JSON, invalid actions, nonfinite/bool numerics, provider errors/timeouts, and redacted failures. Implement provider and pass these tests.
- [x] Step 2: Add failing runtime tests for successful observe/decide/move/observe/finish, motion disabled, differential mix overflow (e.g. 0.2 + 0.2 > 0.25), duration bounds, `state:idle` with nonzero motors, emergency stop/low battery, and stale observation before or after a delayed status call. Implement deterministic action validation and execution; do not clip unsafe model requests silently.
- [x] Step 3: Add failing tests for cancellation during a blocked provider and during a movement call; check that a bounded stop is attempted and no later movement is sent. Cover a cancellation event set inside a delayed status await, a whole-task timeout during I/O, a device move timeout with exactly one move request, and busy rejection until cleanup ends. Implement bounded cleanup without masking the original error/cancellation. Stop acknowledgment is not physical preemption.
- [x] Step 4: Implement agent decision-count/task limits and bounded history/frames. A model decision based on an old frame must fail, not be executed against a silently replaced observation. Refuse to start a pulse whose configured duration does not fit the remaining deadline. Any unknown move outcome terminates the task without replay/retry.
- [x] Step 5: Add failing `look_around` tests expecting four observations and exactly three bounded turns, no LLM use, the same guards, and early termination on cancel/failure. Implement the explicit deterministic behavior; make no calibrated angle/distance claim.
- [x] Step 6: Run the full package suite, inspect the diff, and commit `feat(rover-agent): execute bounded vision-driven tasks`. Write the detailed report including cancellation semantics and task-3 contracts.

### Task 3: CLI, task service, deployment example, and operator documentation

**Files:**

- Create `server/rover_agent/src/rover_agent/{api,cli,__main__}.py` (a focused composition helper is allowed if needed).
- Create `server/rover_agent/tests/{test_api,test_cli}.py`.
- Create `server/rover_agent/{README.md,.env.example,deploy/rover-agent.service}`.
- Create `docs/rover_server_agent.md`, `.github/workflows/rover-agent.yml`.
- Update `server/rover_agent/pyproject.toml` for the working `rover-agent` entrypoint.

**Interfaces:**

- Consumes task-2 RoverRuntime/provider and task-1 config/device contracts.
- Produces CLI `status`, `observe --output FILE`, `run --goal TEXT`, `look-around --output DIR`, `serve`; `--help` works without devices/provider configuration. JSON outputs and nonzero error exits; explicit image writes refuse collisions.
- Produces `create_app(...) -> FastAPI` with injected runtime/client ownership for tests. GET `/health`, GET `/state`, POST `/tasks`, GET `/tasks/{id}`, POST `/tasks/{id}/cancel`, POST `/stop` exactly as in the spec. Task acceptance returns 202; concurrent start 409; missing/evicted tasks 404; validated bad requests 422.
- One active asyncio task, a cancellation event, bounded eight terminal summaries, no completed image retention. Publish terminal states only after cleanup; cancellation must not permit a late provider response to start movement. Shutdown cancels/joins work and closes only owned clients. Import/startup never moves hardware.
- Service binds loopback and one worker. systemd starts idle `serve`; documentation covers configuration, installation, one-controller assumption, SSH access, unknown outcomes, no odometry, camera timestamp uncertainty, and firmware stop limits.

- [x] Step 1: Write failing API tests with a controllable fake runtime for nonblocking acceptance, active-task conflict, running/succeeded/failed/cancelled states, unknown IDs, idempotent terminal cancellation, `/stop` without/with active work, rejection during shutdown, bounded retention, and no image/secret serialization. Implement task ownership and routes.
- [x] Step 2: Test lifespan shutdown during a blocked task, bounded cancellation/cleanup, owned-client closure, and idle fresh startup with no task replay or motor call. Implement explicit composition/lifespan; verify integration with the real fake-backed RoverRuntime, not only mocked route responses.
- [x] Step 3: Write failing CLI tests for argument parsing/help, environment errors, status calls to both devices, one JPEG written only to explicit output, file collision protection, model task result/error exit, four scan frames, and cancellation cleanup. Implement CLI and entrypoint. No action runs on import.
- [x] Step 4: Add a secret-free env example and systemd service. Write complete operator docs with copyable install/test/run/serve commands, exact defaults/env names/routes, failure behavior and acknowledged implementation limitations. README links to operator docs. Do not add a pending deployment or obsolete mandatory review gate to the product flow.
- [x] Step 5: Add Python-only CI scoped to package/workflow/operator docs. Install the package with its declared runtime dependencies and run the offline suite under Python 3.12; avoid physical smoke tests and unrelated firmware builds.
- [x] Step 6: Run the full suite, `python3 -m compileall -q src`, build/install the package using available setuptools without unnecessary network access, and verify installed `rover-agent --help`. Check the unit/docs against the actual entrypoint and options. Commit `feat(rover-agent): add local service CLI and operations guide`, and write the task report.

## Final integration and delivery (controller)

- [x] Verify each task review passed or was repaired; record heads and rulings in the plan-specific SDD ledger.
- [x] Commission a broad final review of the complete branch; repair verified issues through Sol and rerun only the affected meaningful checks plus the final package gate.
- [x] Run the final offline suite and installed CLI check, inspect `git diff --check`, verify firmware unchanged and worktree clean, and record observed evidence.
- Publication target: push `feat/rover-server-agent` and create a draft PR against `pastukhov/esp-claw:master`, linking this plan and documenting purpose, changed behavior, test results, and physical limitations.
- Delivery report: report the plan, PR, implementation status, and hardware/deployment boundary to the user in Russian. Do not merge or deploy.

## Verification record — 2026-12-01

All three Sol implementation stages passed their scoped reviews. The complete
branch passed final architecture review after a coordinated fix for effective
model limits, firmware-acknowledged command history, physical timing wording,
and post-move deadline classification.

The controller verified 90 offline tests from source and the same 90 tests
against a newly built and installed wheel on Python 3.12.14. Compilation, both
installed help entrypoints outside the source directory without PYTHONPATH,
and Git diff checks passed. Firmware, existing device tools, and repository
instructions are unchanged. No real device/model requests, deployment, flash,
or merge were part of verification. Remote CI and publication are recorded in
the draft pull request.
