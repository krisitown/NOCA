# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Foreground execution, durable controls and offline task inspection."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import re
import sys
from uuid import uuid4


class CommandError(ValueError):
    pass


class Parser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        raise CommandError(message)


def identifier(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", value):
        raise argparse.ArgumentTypeError("use 1–128 letters, digits, dots, underscores or hyphens, starting with a letter or digit")
    return value


def nonblank(value: str) -> str:
    if not value.strip():
        raise argparse.ArgumentTypeError("must not be blank")
    return value


def nonnegative(value: str) -> int:
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("must be an integer") from None
    if number < 0:
        raise argparse.ArgumentTypeError("must be zero or greater")
    return number


def event_limit(value: str) -> int:
    number = nonnegative(value)
    if not 1 <= number <= 1000:
        raise argparse.ArgumentTypeError("must be between 1 and 1000")
    return number


def request_timeout(value: str) -> float:
    try:
        number = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError("must be a number") from None
    if not 1 <= number <= 600:
        raise argparse.ArgumentTypeError("must be between 1 and 600")
    return number


def model_profiles(value: str) -> dict[str, str]:
    try:
        profiles = json.loads(value)
    except (ValueError, RecursionError):
        profiles = None
    if not isinstance(profiles, dict) or any(
        not isinstance(profile, str) or not re.fullmatch(r"[a-z0-9_-]+:[^\s]+", profile)
        for profile in profiles.values()
    ):
        raise argparse.ArgumentTypeError("expected a JSON mapping of aliases to provider:model profiles")
    return profiles


def build_parser() -> argparse.ArgumentParser:
    parser = Parser(prog="noca-agent", description="NVIDIA-Labs Open Computer Agent (NOCA) agent CLI", allow_abbrev=False)
    parser.add_argument("--config", type=Path, help="Explicit TOML configuration file")
    parser.add_argument("--state-dir", type=Path, help="Persistent local state directory")
    parser.add_argument("--mcp-registry", type=Path, help="Existing local MCP server registry file")
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("config", help="Inspect validated configuration without network access", allow_abbrev=False)
    mode = inspect.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Also require complete execution configuration")
    mode.add_argument("--model-settings", action="store_true", help="Show the effective model settings by role")
    inspect.add_argument("--model-profiles", type=model_profiles, help="Preview router profiles with --model-settings")
    mcp_check = commands.add_parser("mcp-check", help="Check one MCP connection and tool catalog without a model or tool call", allow_abbrev=False)
    mcp_check.add_argument("--server", required=True, type=identifier)
    mcp_login = commands.add_parser("mcp-login", help="Authenticate an MCP server in the local browser", allow_abbrev=False)
    mcp_login.add_argument("--server", required=True, type=identifier)
    mcp_login.add_argument("--timeout", type=event_limit, default=300)
    mcp_login.add_argument("--force", action="store_true", help="Clear saved credentials before login")
    mcp_logout = commands.add_parser("mcp-logout", help="Clear local MCP OAuth credentials", allow_abbrev=False)
    mcp_logout.add_argument("--server", required=True, type=identifier)
    mcp_relay = commands.add_parser("mcp-relay", help="Relay host MCP sessions over managed SSH", allow_abbrev=False)
    mcp_relay.add_argument("--ssh-config", type=Path, required=True)
    mcp_relay.add_argument("--ssh-host", required=True, type=identifier)
    mcp_relay.add_argument("--socket", type=Path, required=True)
    mcp_relay.add_argument("--server", action="append", required=True, type=identifier)
    mcp_relay.add_argument("--sandbox", required=True, type=identifier)
    mcp_relay.add_argument("--instance", required=True, type=identifier)
    commands.add_parser("mcp-control", help="Host-only MCP authorization control over structured stdin", allow_abbrev=False)
    launch = commands.add_parser("secure-launch", help="Launch a protected MCP runtime and return its public identity", allow_abbrev=False)
    launch.add_argument("--scope-id", required=True, type=identifier)
    launch.add_argument("--broker-key", required=True)
    launch.add_argument("--log-file", required=True, type=Path)
    launch.add_argument("--operation", required=True, choices=("run", "resume", "mcp-check"))
    launch.add_argument("--task-id", required=True, type=identifier)
    launch.add_argument("--query", type=nonblank)
    launch.add_argument("--approve-tools", action="store_true", help="Authorize tools for a protected task")
    launch.add_argument("--unattended", action="store_true", help="Allow bounded unattended recovery without pausing for human recovery input")
    launch.add_argument("--server", type=identifier)
    lite_start = commands.add_parser("lite-start", help="Start a Lite session for direct service requests", allow_abbrev=False)
    lite_start.add_argument("--session-id", type=identifier, help="Session identifier; generated when omitted")
    lite_start.add_argument("--force", action="store_true", help="End a running session as interrupted first")
    lite_request = commands.add_parser("lite-request", help="Send one direct request to a target service", allow_abbrev=False)
    lite_request.add_argument("--service", required=True, choices=("computer", "browser", "terminal"))
    lite_request.add_argument("--method", required=True, type=str.upper, choices=("GET", "POST", "DELETE"))
    lite_request.add_argument("--path", required=True, help="Service route, e.g. /screenshot/; see lite-tools")
    lite_request.add_argument("--json", dest="body", help="JSON request body")
    lite_request.add_argument("--param", action="append", default=[], help="Query parameter key=value; may be repeated")
    lite_request.add_argument("--timeout", type=request_timeout, help="Seconds to wait for the response (1..600)")
    commands.add_parser("lite-view", help="Capture and save a screenshot in the Lite session", allow_abbrev=False)
    commands.add_parser("lite-tools", help="List the service routes Lite requests can use", allow_abbrev=False)
    lite_status = commands.add_parser("lite-status", help="Show a Lite session and its recent requests", allow_abbrev=False)
    lite_status.add_argument("--session-id", type=identifier, help="Defaults to the running or latest session")
    lite_status.add_argument("--limit", type=event_limit, default=20, metavar="1..1000")
    lite_terminate = commands.add_parser("lite-terminate", help="End the running Lite session", allow_abbrev=False)
    lite_terminate.add_argument("--status", choices=("succeeded", "failed", "interrupted"), default="succeeded")
    commands.add_parser("list", help="List persisted tasks without executing them", allow_abbrev=False)
    for name in ("run", "status", "result", "events", "pause", "stop", "respond", "resume", "replan"):
        command = commands.add_parser(name, help=f"{name} a task", allow_abbrev=False)
        command.add_argument("--task-id", required=True, type=identifier)
        if name == "run":
            command.add_argument("--query", required=True, type=nonblank)
            command.add_argument("--mode", required=True, choices=("sequential", "parallel"))
            command.add_argument("--approve-tools", action="store_true", help="Authorize profile tool execution for this run; otherwise actions defer for approval")
            command.add_argument("--unattended", action="store_true", help="Allow bounded unattended recovery without pausing for human recovery input")
        elif name == "resume":
            command.add_argument("--approve-tools", action="store_true", help="Re-authorize profile tool execution when resuming a task")
            command.add_argument("--unattended", action="store_true", help="Allow bounded unattended recovery when resuming a task")
        elif name == "events":
            command.add_argument("--after", type=nonnegative, default=0, help="Exclusive event sequence cursor")
            command.add_argument("--limit", type=event_limit, default=100, metavar="1..1000")
        elif name == "respond":
            command.add_argument("--request-id", required=True, type=identifier)
            answer = command.add_mutually_exclusive_group(required=True)
            answer.add_argument("--answer", type=nonblank)
            answer.add_argument("--decision", choices=("approve", "deny"))
        elif name == "replan":
            command.add_argument("--message", required=True, type=nonblank)
    return parser


def emit(command: str | None, task_id: str | None, *, data: dict | None = None, code: str | None = None, message: str | None = None, retryable: bool = False) -> None:
    result = {"command": command, "task_id": task_id, "ok": code is None}
    if code is None:
        result["data"] = data
    else:
        result["error"] = {"code": code, "message": message, "retryable": retryable}
    print(json.dumps(result, ensure_ascii=False))
    if message:
        print(message, file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    try:
        args = build_parser().parse_args(argv)
        if args.command == "config" and args.model_profiles is not None and not args.model_settings:
            raise CommandError("--model-profiles requires --model-settings")
    except CommandError as error:
        emit(None, None, code="invalid_arguments", message=str(error))
        return 2
    # Keep help and imports independent of third-party configuration code.
    from noca_agent.config import ConfigurationError, load_settings

    task_id = getattr(args, "task_id", None)
    try:
        execution = args.command in ("run", "resume") or (
            args.command == "config" and args.check) or (
            args.command == "secure-launch" and args.operation != "mcp-check")
        settings = load_settings(args.config, state_dir=args.state_dir,
                                 mcp_registry_file=args.mcp_registry,
                                 model_profiles=getattr(args, "model_profiles", None),
                                 resolve_credentials=execution)
        if args.command in ("pause", "stop", "lite-request", "lite-view"):
            from .credentials import resolve_settings
            resolve_settings(settings, sections=(settings.services,))
        if args.command in ("run", "resume") or (args.command == "config" and args.check):
            settings.validate_execution()
    except ConfigurationError as error:
        emit(args.command, task_id, code="invalid_configuration", message=str(error))
        return 2
    if args.command == "config":
        emit(args.command, None, data=settings.model_settings() if args.model_settings else settings.model_dump(mode="json"))
        return 0
    if args.command.startswith("lite-"):
        from noca_agent import lite
        try:
            store = lite.LiteStore(settings.state_dir)
            if args.command == "lite-tools":
                data = lite.tool_catalog()
            elif args.command == "lite-start":
                data = store.start(args.session_id, force=args.force)
            elif args.command == "lite-status":
                data = store.status(args.session_id, limit=args.limit)
            elif args.command == "lite-terminate":
                data = store.terminate(args.status)
            elif args.command == "lite-view":
                data = asyncio.run(lite.view(settings, store))
            else:
                try:
                    body = json.loads(args.body) if args.body is not None else None
                except ValueError:
                    raise lite.LiteError("invalid_json") from None
                data = asyncio.run(lite.request(
                    settings, store, service=args.service, method=args.method, path=args.path,
                    params=lite.parse_params(args.param), body=body, timeout=args.timeout))
            emit(args.command, None, data=data)
            return 0
        except lite.LiteError as error:
            emit(args.command, None, code=error.code, message=error.code, retryable=error.retryable)
            return 2 if error.code in lite.INPUT_ERRORS else 4 if error.code in lite.STORAGE_ERRORS else 5
        except KeyboardInterrupt:
            emit(args.command, None, code="interrupted", message="Lite request interrupted; check lite-status.")
            return 130
    if args.command in ("mcp-control", "secure-launch"):
        from .mcp_relay_protocol import MAX_FRAME, RelayError, strict_json
        try:
            if args.command == "mcp-control":
                from .mcp_broker_control import execute
                raw = sys.stdin.buffer.read(MAX_FRAME + 1)
                if len(raw) > MAX_FRAME:
                    raise RelayError("mcp_relay_frame_too_large")
                request = strict_json(raw)
                if not isinstance(request, dict):
                    raise RelayError("mcp_relay_configuration_error")
                data = execute(settings, request)
            else:
                from .mcp_secure_launch import launch
                if (args.operation == "run" and args.query is None) or (args.operation == "mcp-check" and args.server is None):
                    raise RelayError("invalid_arguments")
                if args.operation != "mcp-check":
                    settings.validate_execution()
                data = launch(settings, args)
            emit(args.command, task_id, data=data)
            return 0
        except (KeyError, ValueError, OSError) as error:
            code = error.code if isinstance(error, RelayError) else "mcp_relay_configuration_error"
            emit(args.command, task_id, code=code, message=code)
            return 5
    if args.command == "mcp-relay":
        from .mcp_relay import host_relay
        try:
            asyncio.run(host_relay(settings, args.ssh_config, args.ssh_host, args.socket, args.server, args.sandbox, args.instance))
            return 0
        except KeyboardInterrupt:
            return 130
        except Exception as error:
            # Report the failing check (a relay code or exception type), never its details,
            # which can include host paths or upstream responses.
            reason = getattr(error, "code", None) or type(error).__name__
            emit(args.command, None, code="mcp_relay_unavailable",
                 message=f"Host MCP relay stopped ({reason}); check SSH and agent versions.")
            return 5
    if args.command in ("mcp-check", "mcp-login", "mcp-logout"):
        from noca_agent.mcp import MCPConnectionError, check_server
        try:
            if args.command == "mcp-login":
                from noca_agent.mcp_oauth import login_server
                def progress(message):
                    print(json.dumps(message), flush=True)
                data = asyncio.run(login_server(settings, args.server, timeout=args.timeout, force=args.force, progress=progress))
            elif args.command == "mcp-logout":
                from noca_agent.mcp_oauth import logout_server
                data = logout_server(settings, args.server)
            else:
                data = asyncio.run(check_server(settings, args.server))
            emit(args.command, None, data=data)
            return 0
        except MCPConnectionError as error:
            emit(args.command, None, code=error.code, message=str(error))
            return 5
        except ConfigurationError as error:
            emit(args.command, None, code="invalid_configuration", message=str(error))
            return 2
        except KeyboardInterrupt:
            emit(args.command, None, code="interrupted", message="MCP connection check interrupted.")
            return 130
    if args.command in ("run", "replan", "pause", "stop", "respond", "resume"):
        from noca_agent.store import Store, StoreError
        try:
            if args.command in ("pause", "stop"):
                from noca_agent.orchestrator import control_task
                data = asyncio.run(control_task(Store(settings.state_dir), task_id, args.command, settings=settings))
            elif args.command == "respond":
                response = {"answer": args.answer} if args.answer is not None else {"decision": args.decision}
                data = Store(settings.state_dir).respond(task_id, args.request_id, response)
            elif args.command == "resume":
                from noca_agent.orchestrator import resume_task
                data = asyncio.run(resume_task(
                    settings,
                    task_id,
                    approve_tools=args.approve_tools,
                    unattended=args.unattended,
                ))
            elif args.command == "replan":
                data = Store(settings.state_dir).queue_control(
                    task_id, "replan-" + uuid4().hex, "replan", {"message": args.message})
            else:
                from noca_agent.executor import needs_approval
                from noca_agent.orchestrator import run_task
                data = asyncio.run(run_task(
                    settings, task_id, args.query, args.mode,
                    approval_required=lambda tool, arguments: not args.approve_tools
                    and needs_approval(tool, arguments),
                    approve_tools=args.approve_tools,
                    unattended=args.unattended,
                ))
            emit(args.command, task_id, data=data)
            return 0
        except StoreError as error:
            emit(args.command, task_id, code=error.code, message=error.code,
                 retryable=error.retryable)
            return 4
        except KeyboardInterrupt:
            emit(args.command, task_id, code="interrupted", message="Execution interrupted; inspect persisted task state.")
            return 130
    if args.command in ("list", "status", "result", "events"):
        from noca_agent.store import Store, StoreError
        try:
            store = Store(settings.state_dir)
            if args.command == "list":
                data = {"tasks": store.list_tasks()}
            elif args.command == "events":
                data = {"events": store.events(task_id, after=args.after, limit=args.limit)}
            else:
                data = store.read_task(task_id)
                if args.command == "status":
                    data["steps"] = [{"step_id": r["step_id"], "status": r["status"]} for r in data["steps"]]
                else:
                    for step in data["steps"]:
                        step.pop("history", None)
            emit(args.command, task_id, data=data)
            return 0
        except StoreError as error:
            emit(args.command, task_id, code=error.code, message=error.code,
                 retryable=error.retryable)
            return 4
    raise AssertionError(f"Unhandled command: {args.command}")
