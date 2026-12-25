# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path
import tempfile
import unittest

import httpx2
from pydantic_ai import ModelRetry

from noca_agent.clients import ServiceClients, ServiceError
from noca_agent.config import load_settings
from test_config import VALID
from noca_agent.interaction_models import Click, PointTarget, Point


class ClientTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        config = self.root / "config.toml"
        config.write_text(VALID)
        self.settings = load_settings(config, environ={})
        self.requests = []
        self.response = {"status": "success"}
        self.status = 200

        def handler(request):
            self.requests.append(request)
            if request.url.path == "/session/initiate":
                return httpx2.Response(200, json={"session_id": "session-1"})
            return httpx2.Response(self.status, json=self.response)

        self.clients = ServiceClients(self.settings, transport=httpx2.MockTransport(handler))
        self.addAsyncCleanup(self.clients.aclose)

    def payload(self, index=-1):
        return json.loads(self.requests[index].content) if self.requests[index].content else None

    async def test_browser_session_payloads_and_explicit_cleanup(self):
        for command, kwargs, route in [
            ("navigate", {"url": "https://example.com"}, "/navigation/go_to_url"),
            ("input", {"index": 4, "text": "hello"}, "/interaction/input_text"),
            (
                "select_dropdown",
                {"index": 3, "option_index": "2"},
                "/interaction/select_dropdown_option",
            ),
            ("new_tab", {"url": "https://example.org"}, "/navigation/create_new_tab"),
            ("switch_tab", {"target_id": "tab-2"}, "/navigation/switch_tab"),
            ("download_status", {"download_id": "download-1"}, "/download/get_status"),
            ("content", {}, "/state/get_page_content"),
        ]:
            with self.subTest(command=command):
                await self.clients.browser(command, **kwargs)
                self.assertEqual(self.requests[-1].url.path, route)
                self.assertEqual(self.payload(), {"session_id": "session-1", **kwargs})
        self.assertEqual(sum(r.url.path == "/session/initiate" for r in self.requests), 1)
        await self.clients.browser("cleanup")
        self.assertIsNone(self.clients.browser_session_id)
        self.assertEqual(self.requests[-1].url.path, "/session/cleanup")

    async def test_invalid_browser_input_does_not_create_session(self):
        with self.assertRaises(ModelRetry):
            await self.clients.browser("input", text="missing index")
        self.assertEqual(self.requests, [])

    async def test_stale_session_is_not_silently_recreated(self):
        await self.clients.browser("init")
        self.status = 404
        with self.assertRaises(ServiceError):
            await self.clients.browser("state")
        self.assertEqual(self.clients.browser_session_id, "session-1")
        self.assertEqual(len(self.requests), 2)

    async def test_main_ax_browser_rejections_preserve_session_without_retry(self):
        await self.clients.browser("init")
        for command, kwargs, status in [
            ("navigate", {"url": "https://example.com"}, 409),
            ("new_tab", {"url": "https://example.com"}, 409),
        ]:
            with self.subTest(command=command):
                self.status = status
                self.response = {"detail": "private provider diagnostic"}
                before = len(self.requests)
                with self.assertRaises(ServiceError) as caught:
                    await self.clients.browser(command, **kwargs)
                self.assertEqual(caught.exception.code, f"service_http_{status}")
                self.assertNotIn("private", str(caught.exception))
                self.assertEqual(len(self.requests), before + 1)
                self.assertEqual(self.clients.browser_session_id, "session-1")

    async def test_pre_dispatch_browser_and_terminal_4xx_raise_model_retry(self):
        from pydantic_ai import ModelRetry
        await self.clients.browser("init")
        for tool, command, kwargs, status, detail in [
            (self.clients.browser, "click", {"index": 99}, 404, "Element 99 not found"),
            (self.clients.browser, "select_dropdown", {"index": 3, "option_index": "99"}, 422, "Option 99 not found"),
            (self.clients.terminal, "set_cwd", {"working_directory": "/missing"}, 400, "Invalid directory"),
        ]:
            with self.subTest(command=command):
                self.status, self.response = status, {"detail": detail}
                with self.assertRaises(ModelRetry) as caught:
                    await tool(command, **kwargs)
                self.assertIn(detail, str(caught.exception))
        # Session not found stays a non-uncertain ServiceError
        self.status, self.response = 404, {"detail": "Session not found"}
        with self.assertRaises(ServiceError) as caught:
            await self.clients.browser("click", index=1)
        self.assertEqual((caught.exception.code, caught.exception.uncertain), ("service_http_404", False))

    async def test_terminal_retains_exit_code_operation_and_cwd(self):
        self.response = {
            "success": True,
            "return_code": 7,
            "output": "failed",
            "working_directory": "C:\\work",
        }
        result = await self.clients.terminal(
            "run", shell_command="build", working_directory="C:\\work"
        )
        self.assertEqual(result["return_code"], 7)
        self.assertEqual(self.payload()["working_directory"], "C:\\work")
        self.assertEqual(self.requests[-1].extensions["timeout"]["read"], 360)
        self.assertEqual(self.requests[-1].extensions["timeout"]["connect"], 60)
        self.response = {"operation_id": "op-1", "status": "started"}
        await self.clients.terminal("run_async", shell_command="build")
        self.assertEqual(self.requests[-1].extensions["timeout"]["read"], 60)
        self.assertEqual(self.clients.operation_ids, {"op-1"})
        self.response = {
            "operation_id": "op-1",
            "status": "completed",
            "result": {"success": True, "return_code": 0},
        }
        result = await self.clients.terminal("operation", operation_id="op-1")
        self.assertEqual(self.clients.operation_ids, set())
        self.assertEqual(result["result"]["return_code"], 0)
        await self.clients.terminal("set_cwd", working_directory="/tmp/new dir")
        self.assertEqual(self.requests[-1].url.params["path"], "/tmp/new dir")

    async def test_cancel_acknowledgement_and_unknown_exit_retain_operation(self):
        self.clients.operation_ids.add("op")
        self.response = {"success": True}
        await self.clients.terminal("cancel", operation_id="op")
        self.assertEqual(self.clients.operation_ids, {"op"})
        for status, result in (("cancelled", {"return_code": 1}), ("timeout", None),
                               ("failed", {"return_code": None}), ("completed", None)):
            self.response = {"status": status, "result": result}
            await self.clients.terminal("operation", operation_id="op")
            self.assertEqual(self.clients.operation_ids, {"op"})
        self.response = {"status": "failed", "result": {"return_code": 7}}
        await self.clients.terminal("operation", operation_id="op")
        self.assertFalse(self.clients.operation_ids)

    async def test_terminal_file_payload_and_missing_operation_id(self):
        await self.clients.terminal("write_file", path="C:\\file.txt", content="")
        self.assertEqual(
            self.payload(), {"path": "C:\\file.txt", "content": "", "encoding": "utf-8"}
        )
        with self.assertRaises(ServiceError) as caught:
            await self.clients.terminal("run_async", shell_command="long job")
        self.assertTrue(caught.exception.uncertain)

    async def test_transport_closure_preserves_remote_resources(self):
        await self.clients.browser("init")
        self.clients.operation_ids.add("still-running")
        await self.clients.aclose()
        self.assertTrue(self.clients.http.is_closed)
        self.assertTrue(self.clients.parser_http.is_closed)
        self.assertEqual(len(self.requests), 1)
        self.assertEqual(self.clients.operation_ids, {"still-running"})

    async def test_failures_not_misreported_or_retried(self):
        for response in ({"success": False, "error": "private detail"}, ["unexpected"]):
            self.response = response
            with self.assertRaises(ServiceError) as caught:
                await self.clients.terminal("run", shell_command="submit")
            self.assertTrue(caught.exception.uncertain)
            self.assertNotIn("private", str(caught.exception))
        self.assertEqual(len(self.requests), 2)

    async def test_failure_matrix_preserves_uncertainty_without_retry_or_redirect(self):
        cases = [
            ("computer", "screenshot", {}, False),
            ("computer_action", "state_test", {"actions": [Click(action="click", target=PointTarget(
                point=Point(space="capture_px", x=1, y=2)))]}, True),
            ("browser", "state", {}, False),
            ("browser", "navigate", {"url": "https://example.com"}, True),
            ("browser", "cleanup", {}, True),
            ("terminal", "read_file", {"path": "/tmp/file"}, False),
            ("terminal", "run", {"shell_command": "submit"}, True),
            ("terminal", "cancel", {"operation_id": "op-1"}, True),
        ]
        for fault, code in [
            ("timeout", "service_timeout"),
            ("transport", "service_transport_error"),
            ("redirect", "service_http_307"),
            ("server", "service_http_500"),
            ("json", "invalid_service_response"),
            ("shape", "invalid_service_response"),
            ("failure", "service_reported_failure"),
        ]:

            def handler(request):
                self.requests.append(request)
                if fault == "timeout":
                    raise httpx2.ReadTimeout("private detail", request=request)
                if fault == "transport":
                    raise httpx2.ReadError("private detail", request=request)
                if fault == "redirect":
                    return httpx2.Response(307, headers={"Location": "https://other.example/"})
                if fault == "server":
                    return httpx2.Response(500, text="private detail")
                if fault == "json":
                    return httpx2.Response(200, text="not JSON")
                return httpx2.Response(200, json=[] if fault == "shape" else {"success": False})

            async with ServiceClients(
                self.settings, transport=httpx2.MockTransport(handler), browser_session_id="saved"
            ) as clients:
                for service, command, kwargs, uncertain in cases:
                    with self.subTest(fault=fault, service=service, command=command):
                        self.requests.clear()
                        clients.operation_ids.add("op-1")
                        with self.assertRaises(ServiceError) as caught:
                            owner = clients.interaction if service in {"computer", "computer_action"} else clients
                            await getattr(owner, service)(command, **kwargs)
                        self.assertEqual(caught.exception.code, code)
                        self.assertEqual(caught.exception.uncertain, uncertain)
                        self.assertEqual(len(self.requests), 1)
                        self.assertNotEqual(self.requests[0].url.host, "other.example")
                        self.assertEqual(clients.browser_session_id, "saved")
                        self.assertIn("op-1", clients.operation_ids)

    async def test_async_terminal_outcomes_keep_failure_evidence(self):
        for status in ("running", "completed", "failed", "cancelled", "timeout", "unknown"):
            with self.subTest(status=status):
                self.clients.operation_ids.add("op-1")
                self.response = {
                    "operation_id": "op-1",
                    "status": status,
                    "result": {"success": False, "return_code": 7, "output": "compiler error"},
                }
                result = await self.clients.terminal("operation", operation_id="op-1")
                self.assertEqual(result["result"]["return_code"], 7)
                self.assertEqual(result["result"]["output"], "compiler error")
                self.assertEqual(
                    "op-1" in self.clients.operation_ids, status not in ("completed", "failed")
                )

    async def test_parser_model_auth_and_advisory_output(self):
        self.settings.parser = self.settings.parser.model_copy(
            update={"enabled": True, "base_url": "https://parser.example/parse"}
        )
        self.response = {
            "parsed_content_list": [{"bbox": [0.1, 0.2, 0.3, 0.4], "content": "button"}]
        }
        parsed = await self.clients.parse_screenshot("base64-image")
        self.assertEqual(self.payload(), {"image": "base64-image"})
        self.assertEqual(self.requests[-1].headers["X-Model-Id"], "noca/parser")
        self.assertNotIn("Authorization", self.requests[-1].headers)
        self.assertEqual(parsed, self.response)

    async def test_configured_ca_is_loaded_not_ignored(self):
        import ssl

        ca = self.root / "invalid-ca.pem"
        ca.write_text("not a certificate")
        self.settings.services.ca_file = ca
        with self.assertRaises(ssl.SSLError):
            ServiceClients(self.settings)
