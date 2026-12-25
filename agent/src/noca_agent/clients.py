# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Concrete clients for the existing target services; no provisioning or retries."""

from __future__ import annotations

from pathlib import Path
import ssl
from typing import Any, Literal
from urllib.parse import quote, urlsplit

import httpx2
from pydantic_ai import ModelRetry

from .config import Settings


def operation_finished(state: dict) -> bool:
    """A cancel acknowledgement is not a command-exit observation."""
    result = state.get("result")
    return (state.get("status") in {"completed", "failed"}
            and isinstance(result, dict) and type(result.get("return_code")) is int)


def tls_context(ca_file: Path | None) -> ssl.SSLContext:
    return ssl.create_default_context(cafile=str(ca_file) if ca_file else None)


def model_headers(url: str, model: str) -> dict[str, str]:
    host = urlsplit(url).hostname or ""
    return {"X-Model-Id": model} if host.rstrip(".").lower() == "inference.local" else {}


class ServiceError(Exception):
    def __init__(self, code: str, *, uncertain: bool = False):
        super().__init__(code)
        self.code = code
        self.uncertain = uncertain


def required(**values: Any) -> dict[str, Any]:
    missing = [
        key
        for key, value in values.items()
        if value is None or value == [] or (value == "" and key not in ("text", "content"))
    ]
    if missing:
        raise ModelRetry("Required arguments: " + ", ".join(missing))
    return values


class ServiceClients:
    """Caller owns lifetime across steps; close sessions explicitly at task end.

    Closing HTTP transports does not erase target sessions or cancel operations.
    This permits interruption and later revalidation without silent environment loss.
    """

    def __init__(
        self,
        settings: Settings,
        *,
        transport: httpx2.AsyncBaseTransport | None = None,
        browser_session_id: str | None = None,
    ):
        self.settings = settings
        self.browser_session_id = browser_session_id
        self.operation_ids: set[str] = set()
        from .interaction import ComputerInteraction
        self.interaction = ComputerInteraction(self)
        headers = {}
        if settings.services.auth_token:
            headers[settings.services.auth_header] = (
                "Bearer " + settings.services.auth_token.get_secret_value()
            )
        self.http = httpx2.AsyncClient(
            headers=headers,
            verify=tls_context(settings.services.ca_file),
            timeout=settings.limits.request_timeout_seconds,
            follow_redirects=False,
            transport=transport,
        )
        self.parser_http = httpx2.AsyncClient(
            verify=tls_context(settings.parser.ca_file),
            timeout=settings.parser.timeout_seconds,
            follow_redirects=False,
            transport=transport,
        )

    async def __aenter__(self) -> ServiceClients:
        return self

    async def __aexit__(self, *args: Any) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        try:
            await self.http.aclose()
        finally:
            await self.parser_http.aclose()

    async def request(
        self,
        service: str,
        method: str,
        route: str,
        *,
        data: dict | None = None,
        params: dict | None = None,
        mutating: bool = False,
        read_timeout: float | None = None,
        terminal_result: bool = False,
        interaction_errors: bool = False,
    ) -> dict:
        urls = {
            "computer": self.settings.services.computer_use_url,
            "browser": self.settings.services.browser_url,
            "terminal": self.settings.services.terminal_use_url,
        }
        url = urls[service]
        if not url:
            raise ServiceError("missing_service_url")
        try:
            options = {}
            if read_timeout is not None:
                options["timeout"] = httpx2.Timeout(
                    self.settings.limits.request_timeout_seconds, read=read_timeout
                )
            response = await self.http.request(
                method, url + route, json=data, params=params, **options
            )
        except httpx2.TimeoutException:
            raise ServiceError("service_timeout", uncertain=mutating) from None
        except httpx2.RequestError:
            raise ServiceError("service_transport_error", uncertain=mutating) from None
        if interaction_errors and 400 <= response.status_code < 500:
            try:
                rejected = response.json()
            except ValueError:
                rejected = None
            error = rejected.get("error") if isinstance(rejected, dict) else None
            if (isinstance(rejected, dict) and rejected.get("ok") is False
                    and isinstance(error, dict) and isinstance(error.get("code"), str)):
                # Canonical 4xx envelopes reject admission before dispatch. Auth,
                # policy and capacity failures are definite, but model retries
                # cannot repair them. Unknown rejections also fail without replay.
                code = error["code"]
                refresh = {
                    "state_not_found", "state_stale", "state_expired",
                    "wrong_service_instance", "root_not_found", "root_gone",
                    "target_gone", "visual_target_stale", "visual_geometry_changed",
                    "native_look_stale", "visual_target_occluded",
                    "visual_focus_precondition_failed", "target_ambiguous",
                }
                correct = {
                    "invalid_request", "invalid_target", "validation_error",
                    "mixed_expectation_placement", "continuation_mismatch",
                    "unsupported_capability",
                }
                if code in refresh | correct:
                    guidance = ("Obtain a fresh observation and reassess the target before acting."
                                if code in refresh else
                                "Correct the action arguments using the tool schema and service capabilities.")
                    raise ModelRetry(f"Computer Interaction rejected the request: {code}. {guidance}")
                raise ServiceError(f"service_http_{response.status_code}", uncertain=False)
        if mutating and service in ("browser", "terminal") and response.status_code in (400, 404, 422):
            # Pre-dispatch client rejections (missing element/tab/option/directory/operation)
            # allow the model to correct its arguments without stopping the task.
            try:
                detail = response.json()["detail"]
            except (ValueError, KeyError, TypeError):
                detail = None
            if detail == "Session not found":
                raise ServiceError(f"service_http_{response.status_code}", uncertain=False)
            if isinstance(detail, list):
                detail = "; ".join(
                    f"{'.'.join(map(str, d.get('loc', ())[1:]))}: {d.get('msg')}"
                    for d in detail
                    if isinstance(d, dict)
                )
            raise ModelRetry(
                f"The {service} service did not carry out this call: "
                f"{str(detail or response.status_code)[:300]}"
            )
        if not 200 <= response.status_code < 300:
            # A failed server response is not proof that a submitted action did not happen.
            raise ServiceError(f"service_http_{response.status_code}", uncertain=mutating) from None
        try:
            result = response.json()
        except ValueError:
            raise ServiceError("invalid_service_response", uncertain=mutating) from None
        if not isinstance(result, dict):
            raise ServiceError("invalid_service_response", uncertain=mutating)
        # A completed process can fail while the service request itself succeeded.
        # Keep stdout/stderr, exit code and timeout evidence for the executor.
        command_result = (terminal_result and type(result.get("success")) is bool
                          and "return_code" in result and "output" in result)
        if result.get("ok") is False or (not command_result and (
                result.get("success") is False or result.get("error") or result.get("status") == "error")):
            raise ServiceError("service_reported_failure", uncertain=mutating)
        return result

    async def observe_computer(self) -> dict:
        try:
            result = await self.interaction.computer("screenshot")
        except ModelRetry:
            # Background target checks have no model to receive a retry prompt.
            raise ServiceError("computer_observation_unavailable") from None
        return result["data"].get("state", {})

    async def parse_screenshot(self, image: str) -> dict:
        settings = self.settings.parser
        if not settings.enabled or not settings.base_url:
            raise ServiceError("parser_not_configured")
        headers = model_headers(settings.base_url, settings.model) or {
            "X-Model-Id": settings.model
        }
        if settings.api_key:
            headers["Authorization"] = "Bearer " + settings.api_key.get_secret_value()
        try:
            response = await self.parser_http.post(
                settings.base_url, json={"image": image}, headers=headers
            )
            response.raise_for_status()
            result = response.json()
        except (httpx2.HTTPError, ValueError):
            raise ServiceError("parser_failed") from None
        if not isinstance(result, dict):
            raise ServiceError("invalid_parser_response")
        return result

    async def browser(
        self,
        command: Literal[
            "init",
            "cleanup",
            "navigate",
            "back",
            "refresh",
            "content",
            "state",
            "click",
            "input",
            "scroll",
            "scroll_to_text",
            "dropdown_options",
            "select_dropdown",
            "new_tab",
            "switch_tab",
            "close_tab",
            "download_status",
            "download_progress",
            "downloads",
            "copy_text",
            "paste",
            "clipboard_read",
            "clipboard_clear",
        ],
        url: str | None = None,
        index: int | None = None,
        text: str | None = None,
        x: int = 0,
        y: int = 500,
        option_index: str | None = None,
        target_id: str | None = None,
        download_id: str | None = None,
    ) -> dict:
        """Use the task's browser session. Retain download IDs and verify completion and paths.

        A download being started is not completion. State/content provide fresh page observations.
        """
        routes = {
            "navigate": (
                "/navigation/go_to_url",
                required(url=url) if command == "navigate" else {},
            ),
            "back": ("/navigation/go_back", {}),
            "refresh": ("/navigation/refresh", {}),
            "content": ("/state/get_page_content", {}),
            "state": ("/state/get_current_state", {}),
            "click": ("/interaction/click_element", {}),
            "input": ("/interaction/input_text", {}),
            "scroll": ("/interaction/scroll", {"x": x, "y": y}),
            "scroll_to_text": ("/navigation/scroll_to_text", {}),
            "dropdown_options": ("/interaction/get_dropdown_options", {}),
            "select_dropdown": ("/interaction/select_dropdown_option", {}),
            "new_tab": ("/navigation/create_new_tab", {"url": url}),
            "switch_tab": ("/navigation/switch_tab", {}),
            "close_tab": ("/navigation/close_tab", {}),
            "download_status": ("/download/get_status", {}),
            "download_progress": ("/download/get_progress", {}),
            "downloads": ("/download/get_all", {}),
            "copy_text": ("/interaction/copy_element_text", {}),
            "paste": ("/interaction/paste_text", {}),
            "cleanup": ("/session/cleanup", {}),
        }
        if command not in routes and command not in ("init", "clipboard_read", "clipboard_clear"):
            raise ModelRetry("Unknown browser command")
        data = routes.get(command, ("", {}))[1].copy()
        if command in (
            "click",
            "input",
            "dropdown_options",
            "select_dropdown",
            "copy_text",
            "paste",
        ):
            data.update(required(index=index))
        if command in ("input", "scroll_to_text"):
            data.update(required(text=text))
        if command == "select_dropdown":
            data.update(required(option_index=option_index))
        if command in ("switch_tab", "close_tab"):
            data.update(required(target_id=target_id))
        if command in ("download_status", "download_progress"):
            data.update(required(download_id=download_id))
        if self.browser_session_id is None:
            if command == "cleanup":
                return {"session_id": None, "closed": True}
            result = await self.request(
                "browser",
                "POST",
                "/session/initiate",
                data={"browser_args": ["--enable-clipboard-read", "--enable-clipboard-write"]},
                mutating=True,
            )
            session = result.get("session_id")
            if not isinstance(session, str) or not session:
                raise ServiceError("missing_browser_session", uncertain=True)
            self.browser_session_id = session
        session = self.browser_session_id
        if command == "init":
            return {"session_id": session}
        if command in ("clipboard_read", "clipboard_clear"):
            result = await self.request(
                "browser",
                "GET" if command == "clipboard_read" else "DELETE",
                "/interaction/clipboard/" + quote(session, safe=""),
                mutating=command == "clipboard_clear",
            )
        else:
            data["session_id"] = session
            readonly = command in (
                "content",
                "state",
                "dropdown_options",
                "download_status",
                "download_progress",
                "downloads",
            )
            result = await self.request(
                "browser", "POST", routes[command][0], data=data, mutating=not readonly
            )
        if command == "cleanup":
            self.browser_session_id = None
        return {"session_id": session, **result}

    async def terminal(
        self,
        command: Literal[
            "run",
            "run_async",
            "operation",
            "operations",
            "cancel",
            "output",
            "state",
            "get_cwd",
            "set_cwd",
            "read_file",
            "write_file",
            "exists",
            "is_directory",
        ],
        shell_command: str | None = None,
        timeout: float = 300,
        working_directory: str | None = None,
        operation_id: str | None = None,
        path: str | None = None,
        content: str | None = None,
        encoding: str = "utf-8",
    ) -> dict:
        """Operate the target terminal. Preserve return_code, operation_id, and working_directory.

        Poll asynchronous operations to completion. Output/state are service-wide observations,
        not proof that a particular operation succeeded. Paths belong to the target OS.
        """
        if command in ("run", "run_async"):
            if timeout <= 0:
                raise ModelRetry("timeout must be positive")
            data = required(command=shell_command)
            data.update(timeout=timeout, working_directory=working_directory)
            result = await self.request(
                "terminal",
                "POST",
                "/command/" + ("execute" if command == "run" else "execute-async"),
                data=data,
                mutating=True,
                terminal_result=command == "run",
                read_timeout=(
                    timeout + self.settings.limits.request_timeout_seconds
                    if command == "run"
                    else None
                ),
            )
            if command == "run_async":
                op = result.get("operation_id")
                if not isinstance(op, str) or not op:
                    raise ServiceError("missing_operation_id", uncertain=True)
                self.operation_ids.add(op)
            return result
        if command in ("operation", "cancel"):
            required(operation_id=operation_id)
            result = await self.request(
                "terminal",
                "GET" if command == "operation" else "DELETE",
                "/operation/" + quote(operation_id, safe=""),
                mutating=command == "cancel",
            )
            if command == "operation" and operation_finished(result):
                self.operation_ids.discard(operation_id)
            return result
        if command == "operations":
            return await self.request("terminal", "GET", "/operation/")
        if command in ("output", "state"):
            return await self.request("terminal", "POST", "/operation/" + command)
        if command in ("get_cwd", "set_cwd"):
            return await self.request(
                "terminal",
                "GET" if command == "get_cwd" else "POST",
                "/command/working-directory",
                params=required(path=working_directory) if command == "set_cwd" else None,
                mutating=command == "set_cwd",
            )
        if command in ("read_file", "write_file", "exists", "is_directory"):
            data = required(path=path)
            if command in ("read_file", "write_file"):
                data["encoding"] = encoding
            if command == "write_file":
                if content is None:
                    raise ModelRetry("content is required")
                data["content"] = content
            route = {
                "read_file": "read",
                "write_file": "write",
                "exists": "exists",
                "is_directory": "is-directory",
            }[command]
            return await self.request(
                "terminal", "POST", "/file/" + route, data=data, mutating=command == "write_file"
            )
        raise ModelRetry("Unknown terminal command")
