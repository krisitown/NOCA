# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One lifecycle owner for planning, async steps and short persistence commits."""

from __future__ import annotations

import asyncio
from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path
import re
from uuid import uuid4

from pydantic import SecretStr
from pydantic_ai import RunUsage
from pydantic_ai.exceptions import UsageLimitExceeded

from .audit import redact
from .clients import ServiceClients, ServiceError, operation_finished
from .compaction import referenced_archives
from .ledger import NOTE as LEDGER_NOTE, dependencies, ledger
from .config import Settings
from .executor import (NON_EVIDENCE_TOOLS, ExecutionResult, Observation, SubstepLimitExceeded, execute_step, needs_approval,
                       pending_approvals, screenshot_bytes)
from .planner import Assessment, Clarification, Plan, PlanStep, assess_task, create_plan
from .skill_library import catalog, verification_checks
from .store import Store, StoreError


def resources(profile: str) -> set[str]:
    # Desktop tools can affect browser and terminal windows. Terminal steps share
    # cwd/process/files; browser-only work can overlap independent terminal work.
    return {"computer_use": {"desktop", "terminal", "workspace"},
            "browser_use": {"desktop"}, "terminal_use": {"terminal", "workspace"}}[profile]


# Gaps in citations rather than in the work: the assessor can correct these itself.
CORRECTABLE_GAPS = {"requirement_coverage", "missing_evidence", "unsupported_evidence"}
MAX_ASSESSMENT_CORRECTIONS = 2
# Uncertain actions an unattended run may replan past before asking for help.
MAX_UNATTENDED_RECOVERIES = 3
UNATTENDED_SERVICE_PAUSE_SECONDS = 15


def eligible_evidence(results: dict) -> dict[str, list[str]]:
    """Observation IDs completion checks accept, by settled and verified step."""
    # Another step's history (step_details) and skill instructions (load_capability) are not evidence.
    return {step_id: [o.id for o in result.observations
                      if o.tool not in NON_EVIDENCE_TOOLS and all(Path(p).is_file() for p in o.artifacts)]
            for step_id, result in results.items()
            if (result is not None and result.status == "completed" and not result.uncertain_call_id
                and not result.error and not result.operation_ids and not result.human_request
                and result.output and result.output.status == "completed")}


def rejected_evidence(assessment: Assessment, results: dict) -> list[dict]:
    eligible = eligible_evidence(results)
    return [{"requirement_id": outcome.requirement_id, "step_id": reference.step_id,
             "observation_id": reference.observation_id}
            for outcome in assessment.requirements for reference in outcome.evidence
            if reference.observation_id not in eligible.get(reference.step_id, ())]


def completion_errors(assessment: Assessment, requirements: list[str], results: dict) -> list[str]:
    errors = []
    outcomes = assessment.requirements
    if len(outcomes) != len(requirements) or {r.requirement_id for r in outcomes} != {
        f"r{i+1}" for i in range(len(requirements))
    }:
        errors.append("requirement_coverage")
    for outcome in outcomes:
        if outcome.status != "satisfied":
            errors.append("unmet_requirement")
        elif not outcome.evidence:
            # Missing references do not establish that the requested work is unfinished.
            errors.append("missing_evidence")
    if rejected_evidence(assessment, results):
        errors.append("unsupported_evidence")
    return sorted(set(errors))


async def _settle_operations(clients, results):
    settled = []
    for result in results:
        if not result.operation_ids:
            continue
        observations = list(result.observations)
        for operation_id in result.operation_ids:
            state = await clients.terminal("operation", operation_id=operation_id)
            # Cancellation/timeout labels do not prove remote process termination.
            if state.get("status") not in {"completed", "failed", "cancelled", "timeout"}:
                await clients.terminal("cancel", operation_id=operation_id)
                state = await clients.terminal("operation", operation_id=operation_id)
            if not operation_finished(state):
                raise StoreError("operation_not_settled", retryable=True)
            observations.append(Observation("obs-" + uuid4().hex, "terminal", "control-" + uuid4().hex,
                                            {"operation_id": operation_id, "state": state}))
        settled.append(replace(result, operation_ids=[], observations=observations, model_requests=0))
    return settled


LOW_BUDGET_FRACTION = 0.15
ACTION_BUDGET_NOTE = (
    "The host allows a limited number of actions (executor model requests) for the whole task; work "
    "that is not finished and saved when they run out is lost. Save deliverables as soon as they "
    "are produced.")
LOW_BUDGET_NOTICE = (
    "Only {remaining} of {limit} actions remain for the whole task. Save every deliverable now in its "
    "required form and location. Do not start rework that removes or replaces saved work; finish "
    "the remaining requirements in the fewest actions.")


class Orchestrator:
    def __init__(self, settings: Settings, store: Store, clients: ServiceClients, *,
                 approval_required, planner_model=None, executor_model=None, approve_tools=False, before_prediction=None, execution_context: str = "",
                 unattended: bool = False, action_budget=None):
        if not callable(approval_required):
            raise ValueError("An explicit approval policy is required")
        self.settings, self.store, self.clients = settings, store, clients
        self.approval_required = approval_required
        self.planner_model, self.executor_model = planner_model, executor_model
        self.approve_tools = approve_tools
        self.before_prediction = before_prediction
        # Host-supplied capabilities/constraints are separate from user requirements.
        self.execution_context = execution_context
        # No human answers recovery questions; uncertain outcomes are verified by replanning.
        self.unattended = unattended
        # Host-imposed action limit beyond this agent's own, as `() -> (used, limit)`.
        self.action_budget = action_budget

    def _initialize(self, task_id, token, query):
        self.task_id, self.token = task_id, token
        self.results, self.continuations = {}, {}
        self.plan = None
        self.requirements, self.responses = [query], []
        self.attempted, self.in_flight = 0, []
        self.replan_reason, self.needs_plan = "initial_plan", True
        self.plan_generation, self.request_plans = None, {}
        # Every step definition activated in any plan generation, by step ID.
        self.step_definitions = {}
        self.target = {}
        self.recovery = None
        self.require_reapproval = False
        self.reviewed_interruptions = []
        self.unattended_recoveries = 0
        # Citation corrections for the current plan's completion assessment.
        self.assessment_feedback, self.assessment_corrections = None, 0
        # Whether dropped completed steps were restored for their citations (once per task).
        self.evidence_recovery_used = False
        self.request_limit = self.settings.limits.max_model_requests
        self.step_limit = self.settings.limits.max_steps
        self.substep_limit = self.settings.limits.max_substeps

    def _configuration(self):
        # Bind continuation to execution settings without persisting credentials/URLs.
        data = self.settings.model_dump(mode="json", exclude={"state_dir", "limits"})
        # Adding opt-in MCP support must not invalidate existing non-MCP tasks.
        if not self.settings.mcp.servers:
            data.pop("mcp", None)
        # Preserve fingerprints of existing Chat checkpoints; changing protocol
        # must still reject continuation against incompatible execution settings.
        if self.execution_context:
            data["execution_context"] = self.execution_context
        # A pre-upgrade approval in pixels cannot authorize a grid action.
        scale = self.settings.compatibility_for("computer_use").coordinate_scale
        if scale is not None:
            data["computer_coordinate_scale"] = scale
        for model in data["models"].values():
            if model.get("profile_model") is None:
                model.pop("profile_model", None)
            if model.get("schema_compatibility") == "native":
                model.pop("schema_compatibility")
            if model.get("api") == "chat":
                model.pop("api")
            # Only Chat uses the stream flag when selecting the transport.
            if model.get("api") == "responses" or model.get("stream") is False:
                model.pop("stream", None)
        return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()

    async def run(self, task_id: str, query: str, mode: str) -> dict:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", task_id):
            raise ValueError("Invalid task ID")
        with self.store.runner(task_id, new_task=(query, mode)) as token:
            self._initialize(task_id, token, query)
            await self._drive(query, mode)
        return self.store.read_task(task_id)

    async def _drive(self, query, mode):
        try:
            await self._loop(query, mode)
        except asyncio.CancelledError:
            self._save("interrupted", "runner_cancelled")
            raise
        await self._release_browser()

    async def _release_browser(self):
        if self._state()["status"] in {"succeeded", "failed", "stopped"} and self.clients.browser_session_id:
            error = None
            try:
                await self.clients.browser("cleanup")
            except ServiceError:
                error = "browser_cleanup_failed"
            self.store.record_cleanup(self.task_id, self.token, error=error)

    async def _target_state(self):
        state = {}
        profiles = {s.profile for s in self.plan.steps} if self.plan else set()
        if "computer_use" in profiles:
            result = await self.clients.observe_computer()
            screenshot_bytes(result.get("screenshot") or "")
            header = result.get("header")
            if not isinstance(header, dict) or not isinstance(header.get("state_id"), str) or not header["state_id"]:
                raise ServiceError("invalid_computer_state")
            # Capture IDs, timestamps and pixels (clocks, cursors) change on every
            # read. Bind recovery to the target identity and geometry only.
            state["computer_use"] = {
                "target": {key: header.get(key) for key in (
                    "service_instance_id", "lane", "root_id", "root_generation",
                    "resource_key", "resource_epoch")},
                **{key: result.get(key) for key in ("geometry", "root_bounds", "focused_window")},
            }
        if "browser_use" in profiles:
            try:
                result = (await self.clients.browser("state")).get("result", {}) if self.clients.browser_session_id else {}
            except ServiceError as error:
                if error.code == "service_http_404":
                    raise ServiceError("browser_session_lost") from error
                raise
            state["browser_use"] = {"session_id": self.clients.browser_session_id,
                                    **{k: result.get(k) for k in ("url", "title", "current_target_id", "interactive_elements")}}
        if "terminal_use" in profiles:
            result = await self.clients.terminal("state")
            state["terminal_use"] = {"working_directory": result.get("working_directory")}
        return {k: hashlib.sha256(json.dumps(v, sort_keys=True).encode()).hexdigest() for k, v in state.items()}

    async def _remember_target(self):
        try:
            self.target = await self._target_state()
        except ServiceError:
            self.target = {}

    async def resume(self, task_id, *, approve_tools: bool | None = None, unattended: bool = False):
        state = self.store.read_task(task_id)
        checkpoint = state["checkpoint"]
        if state["status"] in {"succeeded", "failed", "stopped"}:
            raise StoreError("terminal_task")
        if not checkpoint:
            raise StoreError("recovery_required")
        if (state["status"] in {"interrupted", "planning", "running", "pausing"} or checkpoint["in_flight"]) and checkpoint.get("recovery_version") != 1:
            raise StoreError("recovery_required")
        if checkpoint["configuration"] != self._configuration():
            raise StoreError("configuration_changed")
        if state["missing_artifacts"]:
            raise StoreError("missing_artifact")
        with self.store.runner(task_id, resume_revision=state["revision"], recover=True) as token:
            state = self.store.read_task(task_id)
            self._initialize(task_id, token, state["query"])
            self.plan = Plan.model_validate(state["plan"]) if state["plan"] else None
            for name in ("requirements", "responses", "attempted", "replan_reason", "needs_plan",
                         "plan_generation", "request_plans", "target"):
                setattr(self, name, checkpoint[name])
            self.request_limit = min((n for n in (self.request_limit, checkpoint["request_limit"])
                                      if n is not None), default=None)
            self.step_limit = min(self.step_limit, checkpoint["step_limit"])
            self.substep_limit = min(self.substep_limit, checkpoint.get("substep_limit", self.substep_limit))
            self.unattended = bool(self.unattended or unattended or checkpoint.get("unattended", False))
            self.approve_tools = True if approve_tools is True else checkpoint["approve_tools"]
            self.in_flight = list(checkpoint["in_flight"])
            self.recovery = checkpoint.get("recovery")
            self.reviewed_interruptions = list(checkpoint.get("reviewed_interruptions", []))
            self.unattended_recoveries = checkpoint.get("unattended_recoveries", 0)
            self.require_reapproval = False if approve_tools is True else checkpoint.get("require_reapproval", False)
            # The correction bound is per plan, not per run, or each resume would renew it.
            self.assessment_feedback = checkpoint.get("assessment_feedback")
            self.assessment_corrections = checkpoint.get("assessment_corrections", 0)
            self.evidence_recovery_used = checkpoint.get("evidence_recovery_used", False)
            self.step_definitions = checkpoint.get("step_definitions") or {
                s.id: s.model_dump(exclude={"reuse"}) for s in (self.plan.steps if self.plan else [])}
            if approve_tools is True:
                self.approval_required = lambda tool, args: False
            elif self.require_reapproval:
                self.approval_required = needs_approval
            self.clients.browser_session_id = checkpoint["browser_session_id"]
            self.results = {r["step_id"]: self.store.latest_result(task_id, r["step_id"]) for r in state["steps"]}
            # Results saved before archive tracking don't list the archives their
            # history depends on. Check them before any continuation acts.
            artifacts = (self.store.root / "workspace" / task_id).resolve() / "artifacts"
            if any(not Path(path).is_file() for result in self.results.values()
                   for path in referenced_archives(result.history, artifacts)):
                raise StoreError("missing_artifact")
            controls = self._controls()
            if any(r["kind"] == "stop" for r in controls):
                await self._handle_controls()
                await self._release_browser()
                return self._state()
            if state["status"] == "interrupted" and any(r["kind"] == "pause" for r in controls):
                # The runner died before applying the pause. Nothing is running,
                # and the explicit resume supersedes it; recovery follows below.
                self._save("interrupted", "pause_superseded_by_resume",
                           superseded_requests=[r["id"] for r in controls if r["kind"] == "pause"])
                controls = self._controls()
            if any(r["kind"] == "pause" for r in controls):
                await self._handle_controls()
                return self._state()
            consumed_approvals = {r["id"] for r in state["requests"]
                                 if r["status"] == "consumed" and r["payload"].get("approvals")}
            affected = sorted(set(self.in_flight) | {
                r.step_id for r in self.results.values()
                if (r.uncertain_call_id or r.operation_ids or (state["status"] == "interrupted" and (
                    r.status == "interrupted" or (r.human_request and r.human_request.request_id in consumed_approvals))))
                and r.step_id not in self.reviewed_interruptions})
            if affected and not self.recovery:
                await self._prepare_recovery("interrupted_execution", affected)
                return self._state()
            # Replanning can replace ordinary input, but never bypass unresolved
            # crash reconciliation or authorize replay of an uncertain action.
            if not self.recovery and any(r["kind"] == "replan" for r in controls):
                if await self._handle_controls() == "exit":
                    await self._release_browser()
                    return self._state()
                state = self._state()
            if any(r["kind"] == "input" and r["status"] == "pending" for r in state["requests"]):
                raise StoreError("unanswered_input")
            try:
                fresh = await self._target_state()
            except ServiceError as error:
                if error.code == "browser_session_lost":
                    self.clients.browser_session_id = None
                    await self._prepare_recovery("browser_session_lost", [])
                    return self._state()
                raise StoreError("target_revalidation_failed", retryable=True) from error
            if self.recovery:
                row = next(r for r in state["requests"] if r["id"] == self.recovery["request_id"])
                if row["status"] != "answered":
                    raise StoreError("unanswered_input")
                # Recovery context is bound to the target observed when requested.
                # Replanning must not consume an answer about an older target.
                if fresh != self.target:
                    await self._prepare_recovery("target_changed", self.recovery["steps"])
                    return self._state()
                self.reviewed_interruptions = sorted(set(self.reviewed_interruptions) | set(self.recovery["steps"]))
                self.replan_reason = "Recovery context supplied; verify current outcomes before new work. " + row["response"]["answer"]
                self.recovery = None
                self.needs_plan = True
            elif state["status"] == "interrupted" and not self.plan:
                self.needs_plan = True
            if any(r["kind"] == "replan" for r in controls):
                self.needs_plan = True
            requests = {r["id"]: r for r in self._state()["requests"] if r["kind"] == "input"}
            consumed, superseded = [], []
            active = {s.id for s in self.plan.steps} if self.plan else set()
            changed = fresh != self.target
            renew = [r for r in self.results.values() if r.step_id in active and r.human_request
                     and r.human_request.approvals and not self.needs_plan
                     and requests.get(r.human_request.request_id, {}).get("status") in {"answered", "consumed"}
                     and requests[r.human_request.request_id]["response"].get("decision") == "approve"
                     and (not self.target or changed)]
            if renew:
                self.target = fresh
                # Invalidate old approval atomically before controls can save the
                # fresh target. This is bookkeeping, not authorization to execute.
                self._save("awaiting_input", "approval_target_changed",
                           results=[replace(r, human_request=replace(r.human_request, request_id="request-" + uuid4().hex),
                                            model_requests=0) for r in renew],
                           superseded_requests=[r.human_request.request_id for r in renew])
                if self._controls():
                    if await self._handle_controls() != "exit":
                        await self._drive(state["query"], state["mode"])
                    await self._release_browser()
                return self._state()
            if self.target and changed and not self.needs_plan:
                await self._prepare_recovery("target_changed", [])
                return self._state()
            for result in self.results.values():
                request = result.human_request
                if request is None:
                    if result.step_id in active and result.status == "interrupted" and result.step_id not in self.reviewed_interruptions:
                        self.continuations[result.step_id] = result
                    continue
                row = requests.get(request.request_id)
                if row is None or row["status"] not in {"answered", "consumed"}:
                    continue
                if request.approvals and (self.request_plans.get(request.request_id) != self.plan_generation or self.needs_plan):
                    superseded.append(request.request_id)
                    continue
                if result.step_id in active:
                    self.continuations[result.step_id] = result
            # Check every continuation before consuming responses or launching siblings.
            for step_id, result in self.continuations.items():
                try:
                    pending = pending_approvals(
                        result.history, step_id, result.profile,
                        coordinate_scale=self.settings.compatibility_for(result.profile).coordinate_scale,
                    )
                except ValueError as error:
                    raise StoreError("invalid_continuation") from error
                expected = result.human_request.approvals if result.human_request else []
                if pending != expected:
                    raise StoreError("invalid_continuation")
            for row in requests.values():
                if row["status"] != "answered" or row["id"] in superseded:
                    continue
                response = row["response"]
                self.responses.append({"request_id": row["id"], "question": row["payload"]["question"], **response})
                if "answer" in response:
                    self.requirements.append("User response to " + row["payload"]["question"] + ": " + response["answer"])
                consumed.append(row["id"])
            # The target is compared only against the state recorded at rest (pause,
            # question, recovery). Once this runner acts, its own effects change the
            # target, so a later crash resumes like a first pass instead of reporting
            # a false target change.
            self.target = {}
            self._save("planning" if self.needs_plan else "running", "responses_accepted",
                       consumed_responses=consumed, superseded_requests=superseded)
            await self._drive(state["query"], state["mode"])
        return self.store.read_task(task_id)

    async def _recover_unattended(self, reason, affected):
        """Nobody can answer a recovery question in an unattended run. Record the
        uncertainty for the planner instead: nothing is assumed done or undone, and
        the replan must verify the current state before repeating any action."""
        try:
            settled = await _settle_operations(self.clients, self.results.values())
        except (ServiceError, StoreError) as error:
            self._save("interrupted", "operation_reconciliation_required")
            if isinstance(error, StoreError):
                raise
            raise StoreError("operation_settlement_failed", retryable=True) from error
        updates = {r.step_id: r for r in settled}
        for step_id in affected:
            previous = updates.get(step_id, self.results[step_id])
            updates[step_id] = replace(previous, status="interrupted", output=None,
                                       error=previous.error or "result_not_persisted",
                                       human_request=None, model_requests=0)
        self.results.update(updates)
        self.in_flight = []
        self.unattended_recoveries += 1
        self.reviewed_interruptions = sorted(set(self.reviewed_interruptions) | set(affected))
        self.replan_reason = (
            f"Unattended recovery ({reason}): the last action of step(s) {', '.join(affected)} may or "
            "may not have taken effect, and nobody is available to confirm. Observe the current target "
            "state and verify what happened before any new work; do not repeat an action whose effect "
            "is unknown without checking first.")
        self.needs_plan = True
        self._save("planning", "unattended_recovery", results=list(updates.values()))

    async def _prepare_recovery(self, reason, affected):
        # We own the local lock now, but a lost worker's external actions may
        # still have happened. Never turn a missing result into success or replay.
        affected = sorted(set(affected) | set((self.recovery or {}).get("steps", [])))
        try:
            settled = await _settle_operations(self.clients, self.results.values())
        except (ServiceError, StoreError) as error:
            self._save("interrupted", "operation_reconciliation_required")
            if isinstance(error, StoreError):
                raise
            raise StoreError("operation_settlement_failed", retryable=True) from error
        updates = {r.step_id: r for r in settled}
        steps = {step.id: step for step in self.plan.steps} if self.plan else {}
        for step_id in affected:
            previous = updates.get(step_id, self.results.get(step_id))
            if previous is None:
                previous = ExecutionResult(step_id, steps[step_id].profile, "interrupted", None,
                                           "result_not_persisted", [], RunUsage(), 0, [])
            updates[step_id] = replace(previous, status="interrupted", output=None,
                                       error=previous.error or "result_not_persisted",
                                       human_request=None, model_requests=0)
        self.results.update(updates)
        self.in_flight = []
        self.approve_tools = False
        self.require_reapproval = True
        self.approval_required = needs_approval
        request_id = "recovery-" + uuid4().hex
        self.recovery = {"request_id": request_id, "steps": affected, "reason": reason}
        await self._remember_target()
        superseded = [r["id"] for r in self._state()["requests"]
                      if r["kind"] == "input" and r["status"] in {"pending", "answered", "consumed"}
                      and (r["payload"].get("approvals") or r["id"].startswith("recovery-"))]
        self._save("awaiting_input", "recovery_input_required", results=list(updates.values()),
                   superseded_requests=superseded, input_requests=[{
                       "request_id": request_id,
                       "question": "Recovery required (" + reason + "). Interrupted steps: " + (", ".join(affected) or "none")
                       + ". Inspect the target and ensure prior background work has settled. Describe which effects occurred, "
                         "what remains unknown, and the acceptable next steps. No action is assumed undone. "
                         "Continuation will replan and require fresh approval for tool actions; do not approve a repeat while its outcome is unknown."}])
        if any(r["kind"] == "stop" for r in self._controls()):
            await self._handle_controls()

    def _state(self):
        return self.store.read_task(self.task_id)

    def _audit(self, phase, step_id=None):
        secrets = []
        def collect(value):
            if isinstance(value, SecretStr):
                secrets.append(value.get_secret_value())
            elif isinstance(value, dict):
                for item in value.values():
                    collect(item)
        collect(self.settings.model_dump())
        for server in self.settings.mcp.servers.values():
            for variable in (*server.headers_env.values(), *server.env_vars.values()):
                if value := os.environ.get(variable):
                    secrets.append(value)
        def write(event):
            payload = {"phase": phase, "step_id": step_id, **event}
            if payload["phase"] == "executor":
                payload["substep"] = event.get("turn", 0)
            self.store.record_audit(self.task_id, self.token, redact(payload, secrets))
        return write

    def _reserve_request(self, step_id=None, *, executor=False):
        try:
            if step_id is None:
                return self.store.reserve_model_request(
                    self.task_id, self.token, None if self.request_limit is None else self.request_limit - int(executor))
            previous = self.continuations.get(step_id)
            seed = previous.substeps if previous else 0
            if previous and not seed:
                # Old checkpoints had no prediction counter; include vision/failed
                # requests conservatively instead of granting a fresh allowance.
                seed = sum(r.model_requests for r in self.store.step_history(self.task_id, step_id, load_history=False))
            return self.store.reserve_model_request(
                self.task_id, self.token, None if self.request_limit is None else self.request_limit - 1, step_id=step_id,
                substep_limit=self.substep_limit, previous_substeps=seed)
        except StoreError as error:
            if error.code == "substep_budget_exhausted":
                raise SubstepLimitExceeded(error.code) from error
            if error.code == "model_request_budget_exhausted":
                raise UsageLimitExceeded(error.code) from error
            raise

    def _remaining(self):
        return None if self.request_limit is None else max(0, self.request_limit - self._state()["used_requests"])

    def _controls(self):
        return [r for r in self._state()["requests"]
                if r["kind"] != "input" and r["status"] == "pending"]

    def _save(self, status, reason, **kwargs):
        # A concurrent CLI writer can advance the revision. Retrying the atomic
        # transaction is safe only after a known rollback, never after tool work.
        checkpoint = {name: getattr(self, name) for name in (
            "requirements", "responses", "attempted", "replan_reason", "needs_plan",
            "plan_generation", "request_plans", "target", "request_limit", "step_limit", "substep_limit", "approve_tools",
            "recovery", "reviewed_interruptions", "require_reapproval", "unattended", "unattended_recoveries",
            "assessment_feedback", "assessment_corrections", "evidence_recovery_used", "step_definitions")}
        checkpoint["recovery_version"] = 1
        checkpoint["configuration"] = self._configuration()
        checkpoint["browser_session_id"] = self.clients.browser_session_id
        started = kwargs.get("started_steps", ())
        settled = {r.step_id for r in kwargs.get("results", ())}
        checkpoint["in_flight"] = sorted((set(self.in_flight) | set(started)) - settled)
        checkpoint["attempted"] += sum(s not in self.continuations for s in started)
        checkpoint["request_plans"] = dict(self.request_plans)
        for request in list(kwargs.get("input_requests", ())) + [asdict(r.human_request) for r in kwargs.get("results", ()) if r.human_request]:
            checkpoint["request_plans"].setdefault(request["request_id"], self.plan_generation)
        for _ in range(3):
            try:
                self.store.save_progress(self.task_id, self.token,
                                         expected_revision=self._state()["revision"],
                                         status=status, reason=reason, checkpoint=checkpoint, account_requests=False, **kwargs)
                self.in_flight = checkpoint["in_flight"]
                self.attempted = checkpoint["attempted"]
                self.request_plans = checkpoint["request_plans"]
                return True
            except StoreError as error:
                if error.code == "control_pending" and kwargs.get("require_no_controls"):
                    return False
                if error.code != "stale_revision":
                    raise
        raise StoreError("stale_revision", retryable=True)

    def _fail(self, reason, *, applied_requests=(), **details):
        final = Assessment.model_validate({
            "conclusion": reason,
            "requirements": [{"requirement_id": f"r{i+1}", "requirement": r,
                              "status": "unknown", "reason": reason,
                              "evidence": []} for i, r in enumerate(self.requirements)],
        }).model_dump()
        final["blocked_steps"] = [s.id for s in self.plan.steps if s.id not in self.results
                                  and any(d not in self.results or self.results[d].status != "completed"
                                          for d in s.dependencies)] if self.plan else []
        return self._save("failed", reason, final={**final, **details},
                          require_no_controls=True, applied_requests=applied_requests)

    async def _ask(self, question, *, requests=()):
        self._save("pausing", "human_input_needed")
        try:
            settled = await _settle_operations(self.clients, self.results.values())
        except (ServiceError, StoreError) as error:
            self._save("interrupted", "operation_reconciliation_required")
            raise StoreError("operation_settlement_failed", retryable=True) from error
        if settled:
            self._save("pausing", "operations_settled", results=settled)
            self.results.update({r.step_id: r for r in settled})
        if not requests:
            requests = [{"request_id": "request-" + uuid4().hex, "question": question}]
        await self._remember_target()
        self._save("awaiting_input", "human_input_needed", input_requests=list(requests))
        if any(r["kind"] in {"pause", "stop"} for r in self._controls()):
            await self._handle_controls()

    def _budget(self):
        if self.action_budget is None:
            return None
        used, limit = self.action_budget()
        remaining = max(limit - used, 0)
        return {"used": used, "limit": limit, "remaining": remaining,
                "low": remaining <= limit * LOW_BUDGET_FRACTION}

    def _budget_notice(self):
        budget = self._budget()
        if budget is None or not budget["low"]:
            return None
        return LOW_BUDGET_NOTICE.format(**budget)

    def _context(self, role="planner", step_id=None):
        """Role-specific view. Executors get evidence detail for their dependencies;
        the assessor keeps full observations of current-plan steps it may cite."""
        active = {s.id for s in self.plan.steps} if self.plan else set()
        steps = {**self.step_definitions,
                 **{s.id: s.model_dump(exclude={"reuse"}) for s in (self.plan.steps if self.plan else [])}}
        return {
            "execution_environment": self.execution_context,
            **({"action_budget": {**budget, "note": ACTION_BUDGET_NOTE}} if (budget := self._budget()) else {}),
            "responses": self.responses,
            "recovery_reviewed_steps": self.reviewed_interruptions,
            "requirements": [{"requirement_id": f"r{i+1}", "text": r}
                             for i, r in enumerate(self.requirements)],
            "artifact_location": "Observation artifacts are stored in the agent workspace; target file paths come from target service results.",
            "plan": self.plan.model_dump() if self.plan else None,
            "reason": self.replan_reason,
            "results_note": LEDGER_NOTE,
            "results": ledger(self.results.values(), steps,
                              dependency=dependencies(self.plan, step_id) if role == "executor" else (),
                              full=active if role == "assessor" else ()),
            **({"skills": catalog()} if role == "planner" and self.settings.skills.enabled else {}),
            **({"skill_checks": checks} if role == "assessor" and (checks := self._skill_checks()) else {}),
        }

    def _skill_checks(self):
        """How each current-plan step's kind of work is normally confirmed, from its assigned skills."""
        if not self.settings.skills.enabled or not self.plan:
            return {}
        return {step.id: checks for step in self.plan.steps if (checks := verification_checks(step.skills))}

    async def _handle_controls(self):
        controls = self._controls()
        for kind, state in (("stop", "stopped"), ("pause", "paused")):
            selected = [r["id"] for r in controls if r["kind"] == kind]
            if selected:
                try:
                    settled = await _settle_operations(self.clients, self.results.values())
                except (ServiceError, StoreError) as error:
                    self._save("interrupted", "operation_reconciliation_required")
                    raise StoreError("operation_settlement_failed", retryable=True) from error
                if settled:
                    self._save(self._state()["status"], "operations_settled", results=settled)
                    self.results.update({r.step_id: r for r in settled})
                if kind == "pause":
                    self._save("pausing", "pause_requested")
                    await self._remember_target()
                try:
                    self._save(state, kind + "_applied", applied_requests=selected)
                except StoreError as error:
                    if error.code != "stop_pending":
                        raise
                    return await self._handle_controls()
                return "exit"
        replans = [r for r in controls if r["kind"] == "replan"]
        if replans:
            for request in replans:
                message = request["payload"].get("message", "")
                if not isinstance(message, str) or not message.strip():
                    if self._fail("invalid_replan_context", applied_requests=[r["id"] for r in replans]):
                        return "exit"
                    return await self._handle_controls()
                if message not in self.requirements:
                    self.requirements.append(message)
            self.replan_reason = "user_context: " + "\n".join(self.requirements[1:])
            self.needs_plan = True
            self._save("planning", "user_replan_requested",
                       applied_requests=[r["id"] for r in replans],
                       superseded_requests=[r["id"] for r in self._state()["requests"]
                                            if r["kind"] == "input" and r["status"] in {"pending", "answered"}])
            return "replan"
        return None

    def _evidence_images(self, limit=8):
        """Screenshots for the assessor to examine: each current-plan step's cited
        evidence and its final view, latest last, bounded to keep requests small."""
        def saved_images(observation):
            return [(path, media_type) for path in observation.artifacts
                    if (media_type := observation.artifact_media_type(path))
                    and media_type.startswith("image/") and Path(path).is_file()]

        picks, seen = [], set()
        for step in self.plan.steps if self.plan else []:
            result = self.results.get(step.id)
            if result is None:
                continue
            shots = [(o, images) for o in result.observations if (images := saved_images(o))]
            cited = set(result.output.evidence) if result.output else set()
            for observation, images in [(o, images) for o, images in shots if o.id in cited] + shots[-1:]:
                label = f"{step.id}/{observation.id}"
                if label not in seen:
                    seen.add(label)
                    path, media_type = images[-1]
                    picks.append((label, path, media_type))
        return picks[-limit:]

    def _recorded_definition(self, step_id):
        # A completed step dropped by an intermediate plan can still be reused.
        for step in self.plan.steps if self.plan else ():
            if step.id == step_id:
                return step.model_dump(exclude={"reuse"})
        return self.step_definitions.get(step_id)

    def _resolve_reuse(self, plan):
        """A reused step is a reference: its recorded work is authoritative.

        Dependencies stay as proposed; they passed this plan's graph validation and
        never schedule a completed step.
        """
        for step in plan.steps:
            if step.reuse and (old := self._recorded_definition(step.id)) is not None:
                step.description, step.profile = old["description"], old["profile"]
                step.skills = list(old.get("skills", []))  # Definitions saved before skills existed have none.

    def _review_replacement(self, plan):
        self._resolve_reuse(plan)
        invalid = self._validate_replacement(plan)
        # The orchestrator answers an unchanged recovery plan by asking the user.
        return None if invalid == "unchanged_plan" and self.reviewed_interruptions else invalid

    def _reusable(self, step_id):
        """A completed step whose recorded work and evidence can be referenced again."""
        result = self.results.get(step_id)
        return not (self._recorded_definition(step_id) is None or result is None or result.status != "completed"
                    or result.uncertain_call_id or result.error or result.operation_ids
                    or result.human_request or not result.output or result.output.status != "completed"
                    or not result.output.evidence
                    or not set(result.output.evidence) <= {o.id for o in result.observations}
                    or any(not Path(p).is_file() for o in result.observations for p in o.artifacts))

    def _restorable_steps(self, assessment):
        """Dropped completed steps that hold every rejected citation, or None.

        A replan can omit a step whose work the assessor still cites. Those steps can be
        restored as reused references; nothing re-executes. Each rejected citation must be
        an observation the completion checks accept (same rules as eligible_evidence), so an
        unrelated missing artifact elsewhere in the step does not block it. Any other
        rejected citation (invented, or from a failed or active step) cannot be repaired here.
        """
        active = {s.id for s in self.plan.steps}
        rejected = rejected_evidence(assessment, {step_id: self.results.get(step_id) for step_id in active})
        steps = {r["step_id"] for r in rejected}
        eligible = eligible_evidence(self.results)
        if (not rejected or steps & active or any(self._recorded_definition(s) is None for s in steps)
                or any(r["observation_id"] not in eligible.get(r["step_id"], ()) for r in rejected)):
            return None
        return sorted(steps)

    def _validate_replacement(self, plan):
        previous = {s.id: s for s in self.plan.steps} if self.plan else {}
        for step in plan.steps:
            if step.reuse:
                if not self._reusable(step.id):
                    return "invalid_result_reuse"
            elif step.id in self.results:
                return "step_id_already_attempted"
            if not step.reuse and any(
                old_step.description == step.description and old_step.profile == step.profile
                and self.results.get(old_step.id) is not None
                and self.results[old_step.id].status == "failed"
                for old_step in previous.values()
            ):
                return "unchanged_failed_plan"
        if self.plan and all(s.reuse for s in plan.steps):
            return "unchanged_plan"
        return None

    async def _loop(self, query, mode):
        while True:
            control = await self._handle_controls()
            if control == "exit":
                return
            self.needs_plan |= control == "replan"
            # A clean interruption (no uncertain call) left out of a new plan is
            # abandoned work, not an unresolved effect.
            active = {s.id for s in self.plan.steps} if self.plan else set()
            unresolved = [r.step_id for r in self.results.values()
                          if (r.uncertain_call_id or (r.status == "interrupted" and r.step_id not in self.continuations
                                                      and (r.step_id in active or r.error != "execution_interrupted")))
                          and r.step_id not in self.reviewed_interruptions]
            if unresolved:
                if self.unattended and self.unattended_recoveries < MAX_UNATTENDED_RECOVERIES:
                    await self._recover_unattended("unresolved_action", unresolved)
                    continue
                await self._prepare_recovery("unresolved_action", unresolved)
                return
            if self._remaining() == 0:
                if self._fail("model_request_budget_exhausted"):
                    return
                continue
            if self.needs_plan:
                self._save("planning", self.replan_reason)
                proposal = await create_plan(query, settings=self.settings,
                                             request_budget=self._remaining(), model=self.planner_model,
                                             context=self._context(), review=self._review_replacement,
                                             on_request=self._reserve_request, audit=self._audit("planner"))
                self._save("planning", "planning_returned", model_requests=proposal.model_requests)
                if self._controls():
                    continue
                if proposal.error:
                    if proposal.error == "planning_interrupted":
                        self._save("interrupted", proposal.error)
                        return
                    if self._fail(proposal.error):
                        return
                    continue
                if isinstance(proposal.output, Clarification):
                    await self._ask(proposal.output.question)
                    return
                replacement = proposal.output
                self._resolve_reuse(replacement)
                invalid = self._validate_replacement(replacement)
                if invalid:
                    if invalid == "unchanged_plan" and self.reviewed_interruptions:
                        await self._ask("Recovery verification could not resolve all requirements, and replanning "
                                        "proposed no additional work. Supply evidence or clarify the unresolved requirements: "
                                        + self.replan_reason)
                        return
                    if self._fail(invalid):
                        return
                    continue
                replacement.requirements = list(dict.fromkeys(self.requirements + replacement.requirements))
                generation, requirements = self.plan_generation, self.requirements
                self.requirements = replacement.requirements
                self.plan_generation = uuid4().hex
                self.needs_plan = False
                if not self._save("running", "plan_activated", plan=replacement.model_dump(),
                                  require_no_controls=True):
                    self.plan_generation, self.requirements = generation, requirements
                    self.needs_plan = True
                    continue
                self.plan, self.requirements = replacement, replacement.requirements
                self.step_definitions.update({s.id: s.model_dump(exclude={"reuse"}) for s in replacement.steps})
                self.continuations = {}
                self.assessment_feedback, self.assessment_corrections = None, 0

            completed = {s.id for s in self.plan.steps
                         if s.id in self.results and self.results[s.id].status == "completed"}
            ready = [s for s in self.plan.steps if (s.id not in self.results or s.id in self.continuations)
                     and set(s.dependencies) <= completed]
            if ready:
                if self.attempted >= self.step_limit and not any(s.id in self.continuations for s in ready):
                    if self._fail("step_budget_exhausted"):
                        return
                    continue
                batch, held = [], set()
                maximum = 1 if mode == "sequential" else self.settings.limits.concurrency
                remaining = self._remaining()
                available = None if remaining is None else remaining - 1  # Reserve final assessment only when capped.
                new_steps = max(0, self.step_limit - self.attempted)
                for step in ready:
                    if len(batch) >= (maximum if available is None else min(maximum, available)):
                        break
                    if step.id not in self.continuations and new_steps == 0:
                        continue
                    locks = resources(step.profile)
                    if not held & locks:
                        batch.append(step)
                        held |= locks
                        new_steps -= step.id not in self.continuations
                if not batch:
                    if self._fail("model_request_budget_exhausted"):
                        return
                    continue
                if not self._save("running", "steps_started", started_steps=[s.id for s in batch],
                                  require_no_controls=True):
                    continue
                await self._execute_batch(batch, available)
                if self._controls():
                    continue
                pending_ids = {r["id"] for r in self._state()["requests"] if r["kind"] == "input" and r["status"] in {"pending", "answered"}}
                humans = [asdict(r.human_request) for r in self.results.values() if r.human_request and r.human_request.request_id in pending_ids]
                if humans:
                    await self._ask("Input required", requests=humans)
                    return
                unavailable = {self.results[s.id].error for s in batch if self.results[s.id].error in {
                    "service_transport_error", "service_http_401", "service_http_403"}}
                if unavailable == {"service_transport_error"} and self.unattended \
                        and self.unattended_recoveries < MAX_UNATTENDED_RECOVERIES:
                    # A dropped connection to a busy target is not a lost service; nobody can
                    # restore access in an unattended run. Give it a moment, then verify and replan.
                    await asyncio.sleep(UNATTENDED_SERVICE_PAUSE_SECONDS)
                    await self._recover_unattended("service_transport_error", [
                        s.id for s in batch if self.results[s.id].error == "service_transport_error"])
                    continue
                if unavailable:
                    await self._ask("A target service is unavailable or rejected authentication. Restore service access before continuing.")
                    return
                continue

            failures = [s.id for s in self.plan.steps if s.id not in completed]
            if failures:
                self.replan_reason = "Required steps failed or are blocked: " + ", ".join(failures)
                self.needs_plan = True
                continue
            context = self._context("assessor")
            if self.assessment_feedback:
                context["assessment_feedback"] = self.assessment_feedback
            assessment = await assess_task(query, settings=self.settings,
                                           request_budget=self._remaining(), context=context,
                                           model=self.planner_model, on_request=self._reserve_request, audit=self._audit("assessment"),
                                           images=self._evidence_images())
            self._save("running", "completion_assessed", model_requests=assessment.model_requests)
            if self._controls():
                continue
            if assessment.error:
                if assessment.error == "planning_interrupted":
                    self._save("interrupted", assessment.error)
                    return
                if self._fail(assessment.error):
                    return
                continue
            if isinstance(assessment.output, Clarification):
                await self._ask(assessment.output.question)
                return
            active_results = {s.id: self.results[s.id] for s in self.plan.steps}
            errors = completion_errors(assessment.output, self.requirements, active_results)
            if errors and set(errors) <= CORRECTABLE_GAPS:
                # Only citation or coverage gaps remain. Correct the assessment using
                # recorded observations; the evidence requirement itself is unchanged.
                self.assessment_feedback = {
                    "completion_gaps": errors,
                    "requirement_ids": [f"r{i+1}" for i in range(len(self.requirements))],
                    "missing_evidence_requirements": [o.requirement_id for o in assessment.output.requirements
                                                      if o.status == "satisfied" and not o.evidence],
                    "rejected_evidence": rejected_evidence(assessment.output, active_results),
                    "eligible_evidence": eligible_evidence(active_results),
                }
                if self.assessment_corrections < MAX_ASSESSMENT_CORRECTIONS:
                    self.assessment_corrections += 1
                    self._save("running", "assessment_correction_requested")
                    continue
                # Replanning would reset the correction bound and may replay completed
                # actions. If the rejected citations belong to completed steps a replan
                # dropped, restore those steps as reused references and assess once more,
                # keeping the correction count. This recovery happens once per task.
                restorable = (self._restorable_steps(assessment.output)
                              if errors == ["unsupported_evidence"] and not self.evidence_recovery_used
                              and self._remaining() != 0 else None)
                if restorable:
                    plan = self.plan.model_copy(deep=True)
                    plan.steps.extend(PlanStep(id=step_id, reuse=True) for step_id in restorable)
                    self._resolve_reuse(plan)
                    # Assess the restored plan afresh: the last feedback rejects the very
                    # citations the restored steps now make eligible.
                    feedback = self.assessment_feedback
                    self.evidence_recovery_used, self.assessment_feedback = True, None
                    if self._save("running", "evidence_steps_restored", plan=plan.model_dump(),
                                  require_no_controls=True):
                        self.plan = plan
                    else:
                        self.evidence_recovery_used, self.assessment_feedback = False, feedback
                    continue
                if self.unattended:
                    # Nobody can recover the task later: fail with the last assessment and
                    # its verifiable alternatives, keeping every recorded result.
                    if self._fail("assessment_evidence_invalid", assessment=assessment.output.model_dump(),
                                  assessment_feedback=self.assessment_feedback,
                                  assessment_corrections=self.assessment_corrections):
                        return
                else:
                    # Attended runs pause instead, keeping the work and the correction feedback;
                    # resuming assesses once more. Record the target at rest so resume detects a
                    # target that changed while paused. A control arriving first takes priority.
                    await self._remember_target()
                    if self._save("paused", "assessment_evidence_invalid", require_no_controls=True):
                        return
                continue
            self.assessment_feedback = None
            if errors:
                self.replan_reason = json.dumps({"completion_gaps": errors,
                                                "assessment": assessment.output.model_dump()})
                self.needs_plan = True
                continue
            for outcome in assessment.output.requirements:
                outcome.requirement = self.requirements[int(outcome.requirement_id[1:]) - 1]
            if self._save("succeeded", "completion_checks_passed",
                          final=assessment.output.model_dump(), require_no_controls=True):
                return

    def _continuation(self, step_id):
        result = self.continuations.get(step_id)
        if result is None:
            return {}
        kwargs = {"history": result.history, "observations": result.observations,
                  "operation_ids": result.operation_ids, "substeps": result.substeps or
                  sum(r.model_requests for r in self.store.step_history(self.task_id, step_id, load_history=False))}
        if result.human_request and result.human_request.approvals:
            row = next(r for r in self._state()["requests"] if r["id"] == result.human_request.request_id)
            kwargs.update(approval_request=result.human_request,
                          approval_decisions={c["call_id"]: row["response"]["decision"] == "approve"
                                              for c in result.human_request.approvals})
        return kwargs

    async def _execute_batch(self, batch, allocation):
        cancel = asyncio.Event()
        tasks = [asyncio.create_task(execute_step(
            step_id=step.id, instructions=step.description, profile=step.profile, skills=step.skills,
            settings=self.settings, clients=self.clients,
            workspace=self.store.root / "workspace" / self.task_id,
            approval_required=self.approval_required, task_context=json.dumps(self._context("executor", step.id)),
            prior_observations={r.step_id: r.observations for r in self.results.values() if r.step_id != step.id},
            request_budget=allocation, cancel=cancel, model=self.executor_model,
            on_request=lambda: self._reserve_request(executor=True),
            on_substep=lambda step_id=step.id: self._reserve_request(step_id),
            substep_limit=self.substep_limit, audit=self._audit("executor", step.id),
            before_prediction=(lambda step_id=step.id: self.before_prediction(step_id)) if self.before_prediction else None,
            budget_notice=self._budget_notice if self.action_budget else None,
            **self._continuation(step.id),
        )) for step in batch]
        pending = set(tasks)
        collected = []
        try:
            while pending:
                done, pending = await asyncio.wait(pending, timeout=0.1, return_when=asyncio.FIRST_COMPLETED)
                errors = []
                for result in await asyncio.gather(*done, return_exceptions=True):
                    if isinstance(result, BaseException):
                        errors.append(result)
                        continue
                    collected.append(result)
                    if result.human_request or result.uncertain_call_id:
                        cancel.set()
                if collected:
                    self._save("running", "steps_settled", results=collected)
                    saved, collected = collected, []
                    self.results.update({r.step_id: r for r in saved})
                    for r in saved:
                        self.continuations.pop(r.step_id, None)
                if errors:
                    raise errors[0]
                if self._controls():
                    cancel.set()
        except BaseException:
            cancel.set()
            for task in pending:
                task.cancel()
            settled = await asyncio.gather(*pending, return_exceptions=True)
            # Retain results from the failed save as well as settling siblings.
            collected.extend(r for r in settled if not isinstance(r, BaseException))
            if collected:
                self._save("running", "steps_settled", results=collected)
            raise


async def run_task(settings, task_id, query, mode, *, approval_required, approve_tools=False, unattended=False):
    store = Store(settings.state_dir, create=True)
    async with ServiceClients(settings) as clients:
        runner = Orchestrator(
            settings,
            store,
            clients,
            approval_required=approval_required,
            approve_tools=approve_tools,
            unattended=unattended,
        )
        return await runner.run(task_id, query, mode)


async def resume_task(settings, task_id, *, approve_tools=False, unattended=False):
    store = Store(settings.state_dir)
    state = store.read_task(task_id)
    checkpoint = state["checkpoint"] or {}
    effective_approve = True if approve_tools else bool(checkpoint.get("approve_tools"))
    effective_unattended = bool(unattended or checkpoint.get("unattended", False))
    async with ServiceClients(settings) as clients:
        runner = Orchestrator(
            settings,
            store,
            clients,
            approve_tools=effective_approve,
            approval_required=lambda tool, args: not effective_approve and needs_approval(tool, args),
            unattended=effective_unattended,
        )
        return await runner.resume(
            task_id,
            approve_tools=True if approve_tools else None,
            unattended=effective_unattended,
        )


async def control_task(store, task_id, kind, *, settings=None):
    request_id = kind + "-" + uuid4().hex
    try:
        request = store.queue_control(task_id, request_id, kind)
    except StoreError as error:
        if error.code != "control_pending":
            raise
        request = next((r for r in store.read_task(task_id)["requests"]
                        if r["kind"] == kind and r["status"] == "pending"), None)
        if request is None:
            return await control_task(store, task_id, kind, settings=settings)
        request_id = request["id"]
    if request["status"] == "applied":
        return request
    try:
        with store.runner(task_id, control=True) as token:
            state = store.read_task(task_id)
            controls = [r for r in state["requests"] if r["status"] == "pending" and r["kind"] in {"pause", "stop"}]
            if not controls:
                return {"status": "applied", "task_status": state["status"], "request_id": request_id}
            selected = "stop" if any(r["kind"] == "stop" for r in controls) else "pause"
            if selected == "pause" and state["status"] == "interrupted":
                raise StoreError("recovery_required")
            results = [store.latest_result(task_id, s["step_id"]) for s in state["steps"] if s["operation_ids"]]
            settled = []
            if results:
                if settings is None:
                    raise StoreError("operation_settlement_requires_configuration")
                async with ServiceClients(settings) as clients:
                    try:
                        settled = await _settle_operations(clients, results)
                    except (ServiceError, StoreError) as error:
                        current = store.read_task(task_id)
                        store.save_progress(task_id, token, expected_revision=current["revision"],
                                            status="interrupted", reason="operation_reconciliation_required")
                        raise StoreError("operation_settlement_failed", retryable=True) from error
            # A response or stop may arrive while service operations settle.
            state = store.read_task(task_id)
            controls = [r for r in state["requests"] if r["status"] == "pending" and r["kind"] in {"pause", "stop"}]
            if any(r["kind"] == "stop" for r in controls):
                selected = "stop"
            store.save_progress(task_id, token, expected_revision=state["revision"],
                                status="stopped" if selected == "stop" else "paused", results=settled,
                                reason=selected + "_applied", applied_requests=[r["id"] for r in controls if r["kind"] == selected])
            browser = (state["checkpoint"] or {}).get("browser_session_id")
            if selected == "stop" and browser and settings is not None:
                error = None
                async with ServiceClients(settings, browser_session_id=browser) as clients:
                    try:
                        await clients.browser("cleanup")
                    except ServiceError:
                        error = "browser_cleanup_failed"
                store.record_cleanup(task_id, token, error=error)
    except StoreError as error:
        if error.code not in {"runner_active", "terminal_task", "stale_revision", "stop_pending"}:
            raise
    state = store.read_task(task_id)
    current = next((r for r in state["requests"] if r["id"] == request_id), request)
    return {"status": current["status"], "task_status": state["status"], "request_id": request_id}
