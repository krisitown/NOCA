"""
Browser service for handling browser operations.
"""

import asyncio
import json
import logging
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any, Optional, Union
from urllib.error import URLError
from urllib.parse import urlparse
from urllib.request import urlopen

from browser_use import Browser, BrowserProfile
from browser_use.browser.events import (
    ClickElementEvent,
    CloseTabEvent,
    GetDropdownOptionsEvent,
    GoBackEvent,
    NavigateToUrlEvent,
    RefreshEvent,
    ScrollEvent,
    ScrollToTextEvent,
    SelectDropdownOptionEvent,
    TypeTextEvent,
)
from bs4 import BeautifulSoup
from cleantext import clean
from core.config import config
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)
_global_cdp_tab_lock: Optional[asyncio.Lock] = None
_global_chromium_start_lock: Optional[asyncio.Lock] = None


def _get_global_cdp_tab_lock() -> asyncio.Lock:
    global _global_cdp_tab_lock
    if _global_cdp_tab_lock is None:
        _global_cdp_tab_lock = asyncio.Lock()
    return _global_cdp_tab_lock


def _get_global_chromium_start_lock() -> asyncio.Lock:
    global _global_chromium_start_lock
    if _global_chromium_start_lock is None:
        _global_chromium_start_lock = asyncio.Lock()
    return _global_chromium_start_lock


def _cdp_version_ready(cdp_url: str, timeout: float = 1.0) -> bool:
    try:
        with urlopen(f"{cdp_url.rstrip('/')}/json/version", timeout=timeout) as response:
            return 200 <= response.status < 300
    except (OSError, URLError, ValueError):
        return False


def _downloads_dir(browser) -> Optional[Path]:
    profile = getattr(browser, "browser_profile", None)
    path = getattr(profile, "downloads_path", None)
    return Path(path).expanduser() if path else None


def _download_snapshot(browser) -> dict[str, float]:
    """Files in the session's downloads folder, by name, with their modification times."""
    folder = _downloads_dir(browser)
    try:
        return {item.name: item.stat().st_mtime for item in folder.iterdir() if item.is_file()} if folder else {}
    except OSError:
        return {}


def _new_downloads(browser, before: dict[str, float]) -> list[str]:
    """Completed files added or rewritten since ``before`` (browser partial files excluded)."""
    folder = _downloads_dir(browser)
    return sorted(
        str(folder / name)
        for name, mtime in _download_snapshot(browser).items()
        if before.get(name) != mtime and not name.endswith((".crdownload", ".part", ".tmp"))
    )


def _package_root() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path.cwd()


def _persistent_chromium_launcher() -> Optional[Path]:
    candidates = []
    if os.getenv("BROWSER_CDP_LAUNCHER"):
        candidates.append(Path(os.getenv("BROWSER_CDP_LAUNCHER")))

    root = _package_root()
    candidates.extend(
        [
            root / "launch-persistent-chromium.sh",
            root / "browser_controller" / "launch-persistent-chromium.sh",
        ]
    )

    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate

    return None


class BrowserOpsResult(BaseModel):
    status_code: int = 500
    output: Union[str, dict, Any] = Field(
        default="", description="Output of the operation"
    )
    error: Optional[str] = Field(
        default=None, description="Error message if the operation fails"
    )
    screenshot: Optional[str] = Field(
        default=None, description="Screenshot of the current page"
    )

    class Config:
        arbitrary_types_allowed = True

    def __str__(self):
        return f"Error: {self.error}" if self.error else self.output


class BrowserUseUtil(BaseModel):
    lock: asyncio.Lock = Field(default_factory=asyncio.Lock)
    browser: Optional[Browser] = Field(default=None, exclude=True)
    session_id: Optional[str] = Field(
        default=None, description="Unique session identifier"
    )
    downloads_path: Optional[str] = Field(
        default=None, description="Path where downloaded files will be stored"
    )
    active_downloads: dict = Field(
        default_factory=dict, description="Track active downloads"
    )
    browser_args: Optional[list] = Field(
        default=None, description="Additional browser arguments for Chromium"
    )
    session_target_id: Optional[str] = Field(
        default=None, description="Dedicated tab target for this API session"
    )

    class Config:
        arbitrary_types_allowed = True

    def _is_linux_shared_cdp_mode(self) -> bool:
        return platform.system() == "Linux" and bool(self._shared_cdp_url())

    def _shared_cdp_url(self) -> Optional[str]:
        configured_cdp_url = (
            getattr(config.browser_config, "cdp_url", None)
            if config.browser_config
            else None
        )
        return configured_cdp_url or os.getenv("BROWSER_CDP_URL")

    async def _ensure_linux_shared_chromium(self) -> bool:
        if not self._is_linux_shared_cdp_mode():
            return False

        cdp_url = self._shared_cdp_url()
        if not cdp_url:
            return False

        if await asyncio.to_thread(_cdp_version_ready, cdp_url):
            return False

        async with _get_global_chromium_start_lock():
            if await asyncio.to_thread(_cdp_version_ready, cdp_url):
                return False

            launcher = _persistent_chromium_launcher()
            if launcher is None:
                raise RuntimeError(
                    "Linux shared Chromium is not reachable and launch-persistent-chromium.sh was not found"
                )

            parsed = urlparse(cdp_url)
            host = parsed.hostname or "127.0.0.1"
            port = parsed.port or 35427
            logs_dir = Path(os.getenv("NOCA_LOG_DIR", str(_package_root() / "logs")))
            logs_dir.mkdir(parents=True, exist_ok=True)
            log_path = logs_dir / "chromium-recovery.log"

            # Imported here: the service module is also loaded without the repository root on sys.path.
            from service_child_env import host_child_environment

            env = host_child_environment()
            env["NO_PROXY"] = "127.0.0.1,localhost"
            env["no_proxy"] = "127.0.0.1,localhost"

            logger.warning(
                "Linux shared Chromium at %s is not reachable; relaunching with %s",
                cdp_url,
                launcher,
            )
            with open(log_path, "ab") as log_file:
                subprocess.Popen(
                    [
                        str(launcher),
                        f"--remote-debugging-address={host}",
                        f"--remote-debugging-port={port}",
                        "about:blank",
                    ],
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    env=env,
                    start_new_session=True,
                )

            for _ in range(30):
                if await asyncio.to_thread(_cdp_version_ready, cdp_url):
                    logger.info("Linux shared Chromium recovered at %s", cdp_url)
                    return True
                await asyncio.sleep(1)

            raise RuntimeError(
                f"Linux shared Chromium did not become ready at {cdp_url}; see {log_path}"
            )

    async def _ensure_session_tab_focus(self, browser: Browser) -> None:
        """Linux shared-CDP mode: keep one owned tab per API session."""
        if not self._is_linux_shared_cdp_mode():
            return

        async with _get_global_cdp_tab_lock():
            state = await browser.get_browser_state_summary()
            tabs = state.tabs if hasattr(state, "tabs") and state.tabs else []
            tab_ids = {tab.target_id for tab in tabs}

            # Reuse session tab if it still exists, else allocate a new one.
            target_id = self.session_target_id if self.session_target_id in tab_ids else None
            if target_id is None:
                cdp_session = await browser.get_or_create_cdp_session()
                cdp_client = cdp_session.cdp_client
                create_result = await cdp_client.send_raw(
                    "Target.createTarget", {"url": "about:blank"}
                )
                target_id = create_result.get("targetId")
                if not target_id:
                    raise RuntimeError("Failed to allocate session tab")
                logger.info(
                    f"Session {self.session_id}: allocated tab {target_id[-6:]}"
                )

            await browser.get_or_create_cdp_session(target_id=target_id, focus=True)
            self.session_target_id = target_id

    async def _ensure_browser(self):
        recovered_shared_chromium = await self._ensure_linux_shared_chromium()
        if recovered_shared_chromium and self.browser is not None:
            logger.info(
                "Discarding stale browser object after shared Chromium relaunch"
            )
            self.browser = None
            self.session_target_id = None

        if self.browser is None:
            browser_config_kwargs = {
                "headless": False,
                "disable_security": True,
                "keep_alive": False,
            }

            browser_root = os.getenv("NOCA_BROWSER_ROOT")
            if not browser_root:
                browser_root = (
                    r"C:\noca-browsers"
                    if platform.system() == "Windows"
                    else str(Path.home() / ".noca-browsers")
                )
            persistent_profile_dir = Path(
                os.getenv("BROWSER_USER_DATA_DIR")
                or str(Path(browser_root) / "profile" / "default")
            )

            # Linux persistent profile mode is fragile when connecting through CDP.
            # In Linux CDP mode, let the external Chromium process own profile lifecycle.
            linux_cdp_mode = self._is_linux_shared_cdp_mode()
            if linux_cdp_mode:
                logger.info(
                    "Linux CDP mode detected; skipping local user_data_dir to avoid profile lock contention"
                )
            else:
                browser_config_kwargs["user_data_dir"] = str(persistent_profile_dir)
                logger.info(
                    f"Using persistent profile directory: {persistent_profile_dir}"
                )

            # Set downloads path if specified
            if self.downloads_path:
                browser_config_kwargs["downloads_path"] = self.downloads_path
                logger.info(f"Using downloads_path: {self.downloads_path}")
            else:
                # Use a default downloads path in the persistent profile directory
                default_downloads_path = persistent_profile_dir / "downloads"
                browser_config_kwargs["downloads_path"] = str(default_downloads_path)
                logger.info(
                    f"Using default downloads_path: {default_downloads_path}"
                )

            if config.browser_config:
                browser_attrs = [
                    "headless",
                    "disable_security",
                    "bypass_csp",
                    "extra_chromium_args",
                    "executable_path",
                    "user_data_dir",
                    "wss_url",
                    "cdp_url",
                    "downloads_path",
                ]

                for attr in browser_attrs:
                    value = getattr(config.browser_config, attr, None)
                    if value is not None:
                        if attr == "user_data_dir" and linux_cdp_mode:
                            logger.info(
                                "Ignoring configured user_data_dir in Linux CDP mode"
                            )
                            continue
                        if not isinstance(value, list) or value:
                            browser_config_kwargs[attr] = value

            # Add session-specific browser_args to extra_chromium_args
            if self.browser_args:
                existing_args = browser_config_kwargs.get("extra_chromium_args", [])
                if not isinstance(existing_args, list):
                    existing_args = []
                browser_config_kwargs["extra_chromium_args"] = (
                    existing_args + self.browser_args
                )
                logger.info(
                    f"Added browser_args to extra_chromium_args: {self.browser_args}"
                )
            elif "extra_chromium_args" not in browser_config_kwargs:
                # Ensure extra_chromium_args is always a list if not set
                browser_config_kwargs["extra_chromium_args"] = []

            # On Linux, prefer host Chromium. The packaged service does not bundle
            # Playwright browser binaries.
            if (
                platform.system() == "Linux"
                and not linux_cdp_mode
                and "executable_path" not in browser_config_kwargs
            ):
                browser_config_kwargs["chromium_sandbox"] = False
                linux_chromium_paths = [
                    "/usr/bin/chromium-browser",
                    "/usr/bin/chromium",
                    "/usr/bin/google-chrome",
                    "/usr/bin/google-chrome-stable",
                ]
                for chromium_path in linux_chromium_paths:
                    if Path(chromium_path).exists():
                        browser_config_kwargs["executable_path"] = chromium_path
                        logger.info(f"Linux: using system Chromium at {chromium_path}")
                        break
                else:
                    logger.warning(
                        "Linux: no system Chromium found at known paths; "
                        "falling back to browser-use default executable resolution. "
                        "Provision Chromium or set BROWSER_EXECUTABLE_PATH."
                    )

            # Debug output
            logger.info(f"Browser config kwargs: {browser_config_kwargs}")
            logger.info(
                f"CDP URL from config: {getattr(config.browser_config, 'cdp_url', None)}"
            )

            # Create browser profile with configuration
            # Map some parameters that may have different names in BrowserProfile
            profile_kwargs = {}

            # Map browser_config_kwargs to BrowserProfile parameters
            param_mapping = {
                "headless": "headless",
                "disable_security": "disable_security",
                "bypass_csp": "bypass_csp",
                "user_data_dir": "user_data_dir",
                "downloads_path": "downloads_path",
                "executable_path": "executable_path",
                "profile_directory": "profile_directory",
                "cdp_url": "cdp_url",
                "wss_url": "wss_url",
                "extra_chromium_args": "args",
                "chromium_sandbox": "chromium_sandbox",
                "keep_alive": "keep_alive",
            }

            for old_key, new_key in param_mapping.items():
                if old_key in browser_config_kwargs:
                    profile_kwargs[new_key] = browser_config_kwargs[old_key]

            # In Linux CDP mode, do not pass launch-only options that can trigger
            # profile contention with the external persistent Chromium process.
            if linux_cdp_mode:
                for key in ("user_data_dir", "executable_path", "chromium_sandbox"):
                    profile_kwargs.pop(key, None)

            logger.info(f"Browser profile kwargs: {profile_kwargs}")
            profile = BrowserProfile(**profile_kwargs)
            self.browser = Browser(browser_profile=profile)

            # Debug: Log available methods and attributes
            logger.info(f"Browser object type: {type(self.browser)}")
            logger.info(
                f"Browser methods: {[method for method in dir(self.browser) if not method.startswith('_')]}"
            )

            # Start the browser session
            await self.browser.start()
            logger.info("Browser session started successfully")

        # In Linux shared-CDP mode, ensure this session always has a valid focused tab.
        await self._ensure_session_tab_focus(self.browser)
        return self.browser

    async def go_to_url(self, url: str) -> BrowserOpsResult:
        async with self.lock:
            if not url:
                return BrowserOpsResult(status_code=422, error="URL is required")
            try:
                browser = await self._ensure_browser()
            except Exception as e:
                logger.error(f"Error navigating to URL: {e}")
                return BrowserOpsResult(error=str(e))
            try:
                # Use browser-use 0.7.0 event-driven API
                navigate_event = NavigateToUrlEvent(url=url)
                await browser.event_bus.dispatch(navigate_event)
                await navigate_event.event_result(raise_if_any=True, raise_if_none=False)

                return BrowserOpsResult(output=f"Navigated to {url}")
            except Exception as e:
                logger.error(f"Error navigating to URL: {e}")
                msg = str(e)
                if msg.startswith("Navigation failed: net::") or "net::ERR_" in msg:
                    # Chrome answered: the page did not load, and its error page is in the tab.
                    reason = msg.removeprefix("Navigation failed: ")
                    if "net::ERR_ABORTED" in reason:
                        reason += " (note: Chrome also reports ERR_ABORTED when a URL triggers a file download)"
                    return BrowserOpsResult(output=f"The page did not load: {reason} ({url})")
                # Chrome refusing the URL itself is a client error, not a service failure.
                invalid = "Cannot navigate to invalid URL" in msg
                return BrowserOpsResult(status_code=422 if invalid else 500, error=msg)

    async def go_back(self) -> BrowserOpsResult:
        async with self.lock:
            try:
                browser = await self._ensure_browser()
                go_back_event = GoBackEvent()
                await browser.event_bus.dispatch(go_back_event)
                await go_back_event.event_result(raise_if_any=True, raise_if_none=False)
                return BrowserOpsResult(output="Navigated back")
            except Exception as e:
                logger.error(f"Error going back: {e}")
                return BrowserOpsResult(error=str(e))

    async def refresh(self) -> BrowserOpsResult:
        async with self.lock:
            try:
                browser = await self._ensure_browser()
                refresh_event = RefreshEvent()
                await browser.event_bus.dispatch(refresh_event)
                await refresh_event.event_result(raise_if_any=True, raise_if_none=False)
                return BrowserOpsResult(output="Refreshed current page")
            except Exception as e:
                logger.error(f"Error refreshing page: {e}")
                return BrowserOpsResult(error=str(e))

    async def _handle_download_async(self, download_task, download_id, initial_files):
        """Handle download completion asynchronously."""
        try:
            # Update status to in_progress
            if download_id in self.active_downloads:
                self.active_downloads[download_id]["status"] = "in_progress"

            # Wait for the download click to complete (this just initiates the download)
            path = await download_task
            if path:
                self.active_downloads[download_id].update(
                    status="completed", path=str(path),
                    completed_at=asyncio.get_event_loop().time(),
                )
                return

            # The click is done, but now we need to monitor for the actual file download
            await self._monitor_download_completion(download_id, initial_files)

        except Exception as e:
            self.active_downloads[download_id] = {
                **self.active_downloads.get(download_id, {}),  # Preserve original info
                "status": "failed",
                "error": str(e),
                "failed_at": asyncio.get_event_loop().time(),
            }
            logger.error(f"Download {download_id} failed: {e}")

    async def _monitor_download_completion(self, download_id, initial_files):
        """Monitor for actual download completion."""
        browser = await self._ensure_browser()
        max_wait_time = 300  # 5 minutes max wait
        check_interval = 2  # Check every 2 seconds
        elapsed_time = 0

        while elapsed_time < max_wait_time:
            await asyncio.sleep(check_interval)
            elapsed_time += check_interval

            # Check for new downloaded files
            current_files = set(getattr(browser, "downloaded_files", []))
            new_files = current_files - initial_files

            if new_files:
                # Found a new downloaded file
                path = list(new_files)[-1]  # Get the most recent
                self.active_downloads[download_id] = {
                    **self.active_downloads[download_id],
                    "status": "completed",
                    "path": str(path),
                    "completed_at": asyncio.get_event_loop().time(),
                }
                logger.info(f"Download {download_id} completed: {path}")
                return

            # Update the download as still in progress
            if download_id in self.active_downloads:
                self.active_downloads[download_id]["status"] = "in_progress"

        # A timeout without an observed file is not a completed download.
        self.active_downloads[download_id] = {
            **self.active_downloads[download_id],
            "status": "failed",
            "error": "Timed out waiting for the downloaded file",
            "failed_at": asyncio.get_event_loop().time(),
        }
        logger.warning(
            f"Download {download_id} timed out without an observed file"
        )

    async def click_element(self, index: int) -> BrowserOpsResult:
        async with self.lock:
            try:
                browser = await self._ensure_browser()
                element = await browser.get_dom_element_by_index(index)

                if not element:
                    return BrowserOpsResult(
                        status_code=404,
                        error=f"Element with index {index} not found"
                    )

                # Check if the element might trigger a download by examining its attributes
                # We can get element info from the DOM element directly
                element_attrs = element.attributes or {}
                element_name = element.node_name.lower() if element.node_name else ""

                # Check if element has download-related attributes or looks like a download link
                has_download_attr = "download" in element_attrs
                is_link = element_name == "a"
                href = element_attrs.get("href", "")

                might_download = has_download_attr or (
                    is_link
                    and href
                    and any(
                        ext in href.lower()
                        for ext in [
                            ".pdf",
                            ".doc",
                            ".docx",
                            ".xls",
                            ".xlsx",
                            ".zip",
                            ".rar",
                            ".exe",
                            ".dmg",
                            ".pkg",
                        ]
                    )
                )

                if might_download:
                    # Start download asynchronously
                    download_id = f"download_{self.session_id}_{int(asyncio.get_event_loop().time() * 1000)}"
                    initial_files = set(getattr(browser, "downloaded_files", []))

                    # Create a task for the download
                    download_task = asyncio.create_task(
                        self._perform_download_click(browser, element)
                    )

                    # Track the download
                    self.active_downloads[download_id] = {
                        "status": "started",
                        "started_at": asyncio.get_event_loop().time(),
                        "element_info": {
                            "tagName": element_name.upper(),
                            "href": href,
                            "hasDownloadAttr": has_download_attr,
                            "isLink": is_link,
                            "attributes": element_attrs,
                        },
                    }

                    # Start background task to handle download completion
                    completion_task = asyncio.create_task(
                        self._handle_download_async(download_task, download_id, initial_files)
                    )
                    self.active_downloads[download_id]["_task"] = completion_task
                    completion_task.add_done_callback(
                        lambda task: self.active_downloads.get(download_id, {}).pop("_task", None)
                    )

                    return BrowserOpsResult(
                        output=f"Clicked element with index {index} - Download initiated (ID: {download_id})"
                    )
                else:
                    # Regular click without download
                    downloads_before = _download_snapshot(browser)
                    click_event = ClickElementEvent(node=element)
                    await browser.event_bus.dispatch(click_event)
                    try:
                        result = await click_event.event_result(raise_if_any=True, raise_if_none=False)
                    except TimeoutError:
                        # browser-use 0.11 can finish a link download without waking the
                        # click handler, which then times out; the click still worked.
                        new_files = _new_downloads(browser, downloads_before)
                        if not new_files:
                            raise
                        return BrowserOpsResult(
                            output=f"Clicked element with index {index} - Downloaded file to {new_files[0]}"
                        )

                    output = f"Clicked element with index {index}"
                    # Check if the event result indicates a download occurred anyway
                    if result and isinstance(result, dict) and result.get("path"):
                        output += f" - Downloaded file to {result['path']}"

                    return BrowserOpsResult(output=output)
            except Exception as e:
                logger.error(f"Error clicking element: {e}")
                return BrowserOpsResult(error=str(e))

    async def _perform_download_click(self, browser, element):
        """Perform the actual download click operation."""
        try:
            # Use ClickElementEvent for browser-use 0.7.0
            click_event = ClickElementEvent(node=element)
            await browser.event_bus.dispatch(click_event)
            result = await click_event.event_result(raise_if_any=True, raise_if_none=False)
            return result.get("path") if result and isinstance(result, dict) else None
        except Exception as e:
            logger.error(f"Download click failed: {e}")
            raise

    async def get_download_status(self, download_id: str) -> BrowserOpsResult:
        """Get status of a specific download from browser session."""
        try:
            browser = await self._ensure_browser()

            # Check active downloads from watchdog first
            if browser._downloads_watchdog and hasattr(
                browser._downloads_watchdog, "_active_downloads"
            ):
                active_downloads = browser._downloads_watchdog._active_downloads
                if download_id in active_downloads:
                    download_obj = active_downloads[download_id]
                    return BrowserOpsResult(
                        output={
                            "id": download_id,
                            "status": "in_progress",
                            "url": getattr(download_obj, "url", "unknown"),
                            "suggested_filename": getattr(
                                download_obj, "suggested_filename", "unknown"
                            ),
                            "automatic": True,
                        }
                    )

            # Check completed downloads
            downloads = getattr(browser, "downloaded_files", [])

            # Parse download_id to get index for completed downloads
            if download_id.startswith("session_download_"):
                try:
                    index = int(download_id.replace("session_download_", ""))
                    if 0 <= index < len(downloads):
                        download_path = downloads[index]
                        return BrowserOpsResult(
                            output={
                                "id": download_id,
                                "path": str(download_path),
                                "status": "completed",
                                "automatic": True,
                                "file_name": Path(download_path).name
                                if download_path
                                else "unknown",
                            }
                        )
                    else:
                        return BrowserOpsResult(
                            error=f"Download {download_id} not found", status_code=404
                        )
                except ValueError:
                    return BrowserOpsResult(
                        error=f"Invalid download ID format: {download_id}"
                    )

            # Check by filename in completed downloads
            for i, download_path in enumerate(downloads):
                file_name = Path(download_path).name
                if download_id == file_name or download_id == f"session_download_{i}":
                    return BrowserOpsResult(
                        output={
                            "id": f"session_download_{i}",
                            "path": str(download_path),
                            "status": "completed",
                            "automatic": True,
                            "file_name": file_name,
                        }
                    )

            # Check legacy active_downloads for backward compatibility
            download_info = self.active_downloads.get(download_id)
            if download_info:
                return BrowserOpsResult(
                    output={key: value for key, value in download_info.items() if key != "_task"}
                )

            return BrowserOpsResult(error=f"Download {download_id} not found", status_code=404)
        except Exception as e:
            logger.error(f"Error getting download status: {e}")
            return BrowserOpsResult(error=str(e))

    async def get_all_downloads(self) -> BrowserOpsResult:
        """Get all downloads tracked by the browser session."""
        try:
            browser = await self._ensure_browser()
            all_downloads = []
            seen_paths = set()

            # Get active downloads from watchdog
            if browser._downloads_watchdog and hasattr(
                browser._downloads_watchdog, "_active_downloads"
            ):
                active_downloads = browser._downloads_watchdog._active_downloads
                for download_id, download_obj in active_downloads.items():
                    all_downloads.append(
                        {
                            "id": download_id,
                            "status": "in_progress",
                            "url": getattr(download_obj, "url", "unknown"),
                            "suggested_filename": getattr(
                                download_obj, "suggested_filename", "unknown"
                            ),
                            "automatic": True,
                        }
                    )

            # Get completed downloads from browser session (prefer legacy if more detailed)
            downloads = getattr(browser, "downloaded_files", [])
            for i, download_path in enumerate(downloads):
                str_path = str(download_path)
                seen_paths.add(str_path)

                # Check if this download has more detailed info in legacy tracking
                legacy_match = None
                for download_id, download_info in self.active_downloads.items():
                    if download_info.get("path") == str_path:
                        legacy_match = (download_id, download_info)
                        break

                if legacy_match:
                    # Use legacy tracking with more details
                    download_id, download_info = legacy_match
                    all_downloads.append({
                        "id": download_id,
                        **{key: value for key, value in download_info.items() if key != "_task"},
                    })
                else:
                    # Use basic browser session tracking
                    all_downloads.append(
                        {
                            "id": f"session_download_{i}",
                            "path": str_path,
                            "status": "completed",
                            "automatic": True,
                            "file_name": Path(download_path).name
                            if download_path
                            else "unknown",
                        }
                    )

            # Include remaining legacy downloads not already included
            for download_id, download_info in self.active_downloads.items():
                download_path = download_info.get("path")
                if download_path not in seen_paths:
                    all_downloads.append({
                        "id": download_id,
                        **{key: value for key, value in download_info.items() if key != "_task"},
                    })

            return BrowserOpsResult(output=all_downloads)
        except Exception as e:
            logger.error(f"Error getting all downloads: {e}")
            return BrowserOpsResult(error=str(e))

    async def input_text(self, index: int, text: str) -> BrowserOpsResult:
        async with self.lock:
            try:
                browser = await self._ensure_browser()
                element = await browser.get_dom_element_by_index(index)

                if not element:
                    return BrowserOpsResult(
                        status_code=404,
                        error=f"Element with index {index} not found"
                    )

                # Use TypeTextEvent for browser-use 0.7.0
                type_event = TypeTextEvent(node=element, text=text)

                await browser.event_bus.dispatch(type_event)
                await type_event.event_result(raise_if_any=True, raise_if_none=False)
                return BrowserOpsResult(
                    output=f"Inputted {text} to element with index {index}"
                )

            except Exception as e:
                return BrowserOpsResult(error=str(e))

    async def _clipboard_evaluate(self, browser, expression):
        """Focus the owned tab and propagate JavaScript clipboard failures."""
        # browser-use 0.9 exposes the focused tab's session as agent_focus;
        # 0.11 (Linux) only hands it out through get_or_create_cdp_session().
        focus = getattr(browser, "agent_focus", None)
        if focus is None and hasattr(browser, "get_or_create_cdp_session"):
            focus = await browser.get_or_create_cdp_session()
        if not focus or not hasattr(focus, "cdp_client"):
            raise RuntimeError("CDP client not available for clipboard operation")
        client, session_id = focus.cdp_client, getattr(focus, "session_id", None)
        await client.send.Page.bringToFront(session_id=session_id)

        async def evaluate(code):
            result = await client.send.Runtime.evaluate(params={
                "expression": code, "awaitPromise": True,
                "returnByValue": True, "userGesture": True,
            }, session_id=session_id)
            if result.get("exceptionDetails"):
                detail = result["exceptionDetails"]
                message = detail.get("exception", {}).get("description") or detail.get("text", "JavaScript failed")
                raise RuntimeError(message)
            return result.get("result", {}).get("value")

        origin = await evaluate("location.origin")
        if isinstance(origin, str) and origin.startswith(("https://", "http://")):
            await client.send.Browser.grantPermissions(params={
                "origin": origin, "permissions": ["clipboardReadWrite", "clipboardSanitizedWrite"],
            })
        # Native window activation can finish after Page.bringToFront returns.
        for _ in range(20):
            if await evaluate("document.hasFocus()"):
                return await evaluate(expression)
            await asyncio.sleep(0.05)
        raise RuntimeError("Browser tab did not receive focus for clipboard operation")

    async def copy_element_text(self, index: int) -> BrowserOpsResult:
        async with self.lock:
            try:
                browser = await self._ensure_browser()
                element = await browser.get_dom_element_by_index(index)
                if not element:
                    return BrowserOpsResult(status_code=404, error=f"Element with index {index} not found")
                text = element.get_all_children_text()
                if not text:
                    return BrowserOpsResult(status_code=422, error=f"No text content found in element with index {index}")
                import json
                actual = await self._clipboard_evaluate(browser,
                    f"(async () => {{ await navigator.clipboard.writeText({json.dumps(text)}); return await navigator.clipboard.readText(); }})()")
                if actual != text:
                    return BrowserOpsResult(error="Clipboard verification did not match copied text")
                return BrowserOpsResult(output=f"Copied text from element {index}: {text[:100]}")
            except Exception as error:
                return BrowserOpsResult(error=f"Failed to copy text to clipboard: {error}")

    async def paste_text(self, index: int) -> BrowserOpsResult:
        async with self.lock:
            try:
                browser = await self._ensure_browser()
                element = await browser.get_dom_element_by_index(index)
                if not element:
                    return BrowserOpsResult(status_code=404, error=f"Element with index {index} not found")
                click = ClickElementEvent(node=element)
                await browser.event_bus.dispatch(click)
                await click.event_result(raise_if_any=True, raise_if_none=False)
                result = await self._clipboard_evaluate(browser, """
                    (async () => {
                        const el = document.activeElement;
                        if (!el || !['INPUT', 'TEXTAREA'].includes(el.tagName))
                            throw new Error('No active input element');
                        const text = await navigator.clipboard.readText();
                        el.value = text;
                        el.dispatchEvent(new Event('input', {bubbles: true}));
                        el.dispatchEvent(new Event('change', {bubbles: true}));
                        if (el.value !== text) throw new Error('Paste verification failed');
                        return text;
                    })()
                """)
                return BrowserOpsResult(output=f"Pasted to element {index}: {str(result)[:100]}")
            except Exception as error:
                return BrowserOpsResult(error=f"Failed to paste: {error}")

    async def get_clipboard(self) -> BrowserOpsResult:
        async with self.lock:
            try:
                text = await self._clipboard_evaluate(await self._ensure_browser(), "navigator.clipboard.readText()")
                return BrowserOpsResult(output=f"Clipboard content: '{text}'" if text else "Clipboard is empty")
            except Exception as error:
                return BrowserOpsResult(error=f"Failed to read clipboard: {error}")

    async def clear_clipboard(self) -> BrowserOpsResult:
        async with self.lock:
            try:
                actual = await self._clipboard_evaluate(await self._ensure_browser(),
                    "(async () => { await navigator.clipboard.writeText(''); return await navigator.clipboard.readText(); })()")
                if actual != "":
                    return BrowserOpsResult(error="Clipboard verification failed after clear")
                return BrowserOpsResult(output="Clipboard cleared")
            except Exception as error:
                return BrowserOpsResult(error=f"Failed to clear clipboard: {error}")

    async def scroll(
        self,
        scroll_x: Optional[int] = None,
        scroll_y: Optional[int] = None,
    ) -> BrowserOpsResult:
        async with self.lock:
            try:
                browser = await self._ensure_browser()
                horizontal_direction = "right" if scroll_x > 0 else "left"
                vertical_direction = "down" if scroll_y > 0 else "up"

                # For page-level scrolling, set node=None to scroll the entire page
                scroll_event = ScrollEvent(
                    direction=vertical_direction.lower(),
                    amount=scroll_y or 500,
                    node=None,  # None means scroll the entire page
                )

                await browser.event_bus.dispatch(scroll_event)
                await scroll_event.event_result(raise_if_any=True, raise_if_none=False)

                scroll_event = ScrollEvent(
                    direction=horizontal_direction.lower(),
                    amount=scroll_x or 0,
                    node=None,  # None means scroll the entire page
                )

                await browser.event_bus.dispatch(scroll_event)
                await scroll_event.event_result(raise_if_any=True, raise_if_none=False)

                return BrowserOpsResult(
                    output=f"Scrolled {horizontal_direction} by {scroll_x or 0} and {vertical_direction} by {scroll_y or 500}"
                )
            except Exception as e:
                return BrowserOpsResult(error=str(e))

    async def get_page_content(self) -> BrowserOpsResult:
        async with self.lock:
            try:
                browser = await self._ensure_browser()

                # Get the browser state which contains DOM information by default
                state = await browser.get_browser_state_summary()

                # Get the DOM content from the state
                if hasattr(state, "dom_state") and state.dom_state:
                    # Use the LLM representation which is already formatted for readability
                    content = state.dom_state.llm_representation()
                    content = BeautifulSoup(clean(content), "lxml").text

                    return BrowserOpsResult(output=content)
                else:
                    return BrowserOpsResult(output="No content available")

            except Exception as e:
                logger.error(f"Error getting page content: {e}")
                return BrowserOpsResult(error=str(e))

    async def screenshot(self) -> BrowserOpsResult:
        async with self.lock:
            try:
                browser = await self._ensure_browser()
                # Get screenshot via browser state summary
                state = await browser.get_browser_state_summary(include_screenshot=True)
                screenshot_base64 = (
                    state.screenshot
                    if hasattr(state, "screenshot") and state.screenshot
                    else None
                )

                return BrowserOpsResult(
                    output="Screenshot captured", screenshot=screenshot_base64
                )
            except Exception as e:
                logger.error(f"Error taking screenshot: {e}")
                return BrowserOpsResult(error=str(e))

    async def get_current_state(self) -> BrowserOpsResult:
        async with self.lock:
            try:
                browser = await self._ensure_browser()

                # Use the direct method instead of event - include screenshot in state
                state = await browser.get_browser_state_summary(include_screenshot=True)

                # Screenshot is already included in the state
                screenshot = (
                    state.screenshot
                    if hasattr(state, "screenshot") and state.screenshot
                    else None
                )

                # Get current target ID
                agent_focus = getattr(browser, "agent_focus", None)
                current_target_id = agent_focus.target_id if agent_focus else None

                # Create a viewport_info dictionary if it doesn't exist
                viewport_height = 0
                if hasattr(state, "page_info") and state.page_info:
                    viewport_height = state.page_info.viewport_height

                state_info = {
                    "url": state.url,
                    "title": state.title,
                    "tabs": [tab.model_dump() for tab in state.tabs],
                    "current_target_id": current_target_id,
                    "help": "[0], [1], [2], etc., represent clickable indices corresponding to the elements listed. Clicking on these indices will navigate to or interact with the respective content behind them.",
                    "interactive_elements": (
                        state.dom_state.llm_representation()
                        if hasattr(state, "dom_state") and state.dom_state
                        else ""
                    ),
                    "scroll_info": {
                        "pixels_above": state.pixels_above,
                        "pixels_below": state.pixels_below,
                        "total_height": state.pixels_above
                        + state.pixels_below
                        + viewport_height,
                    },
                    "viewport_height": viewport_height,
                    "tab_count": len(state.tabs) if state.tabs else 0,
                }
                logger.info(f"State: {state_info}")

                return BrowserOpsResult(
                    output=state_info,  # Return as dict for JSON serialization
                    screenshot=screenshot,
                )
            except Exception as e:
                logger.error(f"Error getting current state: {e}")
                return BrowserOpsResult(error=f"Failed to get current state: {str(e)}")

    async def get_dropdown_options(self, index: int) -> BrowserOpsResult:
        async with self.lock:
            try:
                browser = await self._ensure_browser()
                element = await browser.get_dom_element_by_index(index)
                if not element:
                    return BrowserOpsResult(
                        status_code=404,
                        error=f"Element with index {index} not found"
                    )

                # Use GetDropdownOptionsEvent for browser-use 0.7.0
                dropdown_event = GetDropdownOptionsEvent(node=element)
                await browser.event_bus.dispatch(dropdown_event)
                options = await dropdown_event.event_result(raise_if_any=True)
                return BrowserOpsResult(output=options)
            except Exception as e:
                return BrowserOpsResult(
                    error=f"Failed to get dropdown options: {str(e)}"
                )

    async def select_dropdown_option(
        self, index: int, option_index: str
    ) -> BrowserOpsResult:
        async with self.lock:
            try:
                browser = await self._ensure_browser()
                element = await browser.get_dom_element_by_index(index)
                if not element:
                    return BrowserOpsResult(
                        status_code=404,
                        error=f"Element with index {index} not found"
                    )

                options_event = GetDropdownOptionsEvent(node=element)
                await browser.event_bus.dispatch(options_event)
                data = await options_event.event_result(raise_if_any=True)
                if isinstance(data, str):
                    try:
                        data = json.loads(data)
                    except (TypeError, json.JSONDecodeError):
                        data = None
                if not isinstance(data, dict):
                    return BrowserOpsResult(
                        error="Invalid dropdown options response", status_code=422
                    )

                options = data.get("options")
                if isinstance(options, str):
                    try:
                        options = json.loads(options)
                    except (TypeError, json.JSONDecodeError):
                        options = None
                if not isinstance(options, list):
                    return BrowserOpsResult(
                        error="Invalid dropdown options response", status_code=422
                    )

                option_text = next(
                    (
                        option.get("text")
                        for option in options
                        if isinstance(option, dict)
                        and option.get("index") is not None
                        and str(option.get("index")) == option_index
                        and isinstance(option.get("text"), str)
                    ),
                    None,
                )
                if option_text is None:
                    return BrowserOpsResult(error="Dropdown option index not found", status_code=422)
                select_event = SelectDropdownOptionEvent(
                    node=element, text=option_text
                )
                await browser.event_bus.dispatch(select_event)
                result = await select_event.event_result(raise_if_any=True)

                return BrowserOpsResult(
                    output=result
                )
            except Exception as e:
                return BrowserOpsResult(
                    error=f"Failed to select dropdown option: {str(e)}"
                )

    async def scroll_to_text(self, text: str) -> BrowserOpsResult:
        async with self.lock:
            try:
                browser = await self._ensure_browser()

                scroll_event = ScrollToTextEvent(text=text)
                await browser.event_bus.dispatch(scroll_event)
                await scroll_event.event_result(raise_if_any=True, raise_if_none=False)
                return BrowserOpsResult(output=f"Scrolled to text: {text}")

            except Exception as e:
                if "text not found" in str(e).lower():
                    return BrowserOpsResult(output=f"Text not found on this page: {text}")
                return BrowserOpsResult(error=str(e))

    async def create_new_tab(self, url: Optional[str] = None) -> BrowserOpsResult:
        """Create a new tab within the current browser session using CDP."""
        async with self.lock:
            try:
                browser = await self._ensure_browser()

                # Get initial state
                initial_state = await browser.get_browser_state_summary()
                initial_tab_count = (
                    len(initial_state.tabs) if hasattr(initial_state, "tabs") else 1
                )

                # Create new tab using CDP
                target_url = url or "about:blank"

                # Get CDP session
                cdp_session = await browser.get_or_create_cdp_session()
                cdp_client = cdp_session.cdp_client

                # Create new target (tab) using CDP createTarget
                new_target_result = await cdp_client.send_raw(
                    "Target.createTarget", {"url": target_url}
                )

                new_target_id = new_target_result.get("targetId")

                if new_target_id:
                    logger.info(f"Created new tab with target_id: {new_target_id}")
                    if self._is_linux_shared_cdp_mode():
                        async with _get_global_cdp_tab_lock():
                            await browser.get_or_create_cdp_session(
                                target_id=new_target_id, focus=True
                            )
                            self.session_target_id = new_target_id

                    # Wait for tab to load
                    await asyncio.sleep(2)

                    # Get updated state
                    updated_state = await browser.get_browser_state_summary()
                    updated_tab_count = (
                        len(updated_state.tabs) if hasattr(updated_state, "tabs") else 1
                    )

                    return BrowserOpsResult(
                        output={
                            "message": f"Successfully created new tab and navigated to {target_url}",
                            "initial_tab_count": initial_tab_count,
                            "current_tab_count": updated_tab_count,
                            "new_tab_url": target_url,
                            "target_id": new_target_id,
                            "all_tabs": [
                                {
                                    "target_id": tab.target_id,
                                    "url": tab.url,
                                    "title": tab.title,
                                }
                                for tab in updated_state.tabs
                            ]
                            if hasattr(updated_state, "tabs")
                            else [],
                            "success": True,
                        }
                    )
                else:
                    return BrowserOpsResult(
                        error="Failed to create new tab - no target ID returned"
                    )

            except Exception as e:
                logger.error(f"Error creating new tab: {e}")
                return BrowserOpsResult(error=str(e))

    async def switch_tab(self, target_id: str) -> BrowserOpsResult:
        """Switch to a specific tab by target ID using SwitchTabEvent."""
        async with self.lock:
            try:
                browser = await self._ensure_browser()

                # Get current state to verify target exists
                state = await browser.get_browser_state_summary()
                available_tabs = state.tabs if hasattr(state, "tabs") else []

                # Find exact match or partial match for target_id
                full_target_id = target_id
                target_found = False
                for tab in available_tabs:
                    if target_id in tab.target_id or tab.target_id == target_id:
                        full_target_id = tab.target_id
                        target_found = True
                        break

                if not target_found:
                    return BrowserOpsResult(
                        status_code=404,
                        error=f"Tab with target_id {target_id} not found. Available tabs: {[tab.target_id for tab in available_tabs]}"
                    )

                # Update agent_focus to switch to the target tab
                async with _get_global_cdp_tab_lock():
                    await browser.get_or_create_cdp_session(
                        target_id=full_target_id, focus=True
                    )
                    if self._is_linux_shared_cdp_mode():
                        self.session_target_id = full_target_id
                logger.info(f"Switched to Tab with ID {full_target_id[-4:]}")

                # Get updated state to confirm switch
                updated_state = await browser.get_browser_state_summary()
                current_tab = next(
                    (
                        tab
                        for tab in updated_state.tabs
                        if tab.target_id == full_target_id
                    ),
                    None,
                )

                return BrowserOpsResult(
                    output={
                        "message": f"Successfully switched to tab {target_id}",
                        "switched_to_target_id": full_target_id,
                        "current_tab": {
                            "target_id": full_target_id,
                            "url": current_tab.url if current_tab else "unknown",
                            "title": current_tab.title if current_tab else "unknown",
                        },
                        "available_tabs": [
                            {
                                "target_id": tab.target_id,
                                "url": tab.url,
                                "title": tab.title,
                            }
                            for tab in available_tabs
                        ],
                    }
                )

            except Exception as e:
                logger.error(f"Error switching tab: {e}")
                return BrowserOpsResult(error=str(e))

    async def close_tab(self, target_id: str) -> BrowserOpsResult:
        """Close a specific tab by target ID using CloseTabEvent."""
        async with self.lock:
            try:
                browser = await self._ensure_browser()

                # Get current state to verify target exists
                state = await browser.get_browser_state_summary()
                available_tabs = state.tabs if hasattr(state, "tabs") else []

                # Find exact match or partial match for target_id
                target_exists = any(
                    tab.target_id == target_id or target_id in tab.target_id
                    for tab in available_tabs
                )
                if not target_exists:
                    return BrowserOpsResult(
                        status_code=404,
                        error=f"Tab with target_id {target_id} not found. Available tabs: {[tab.target_id for tab in available_tabs]}"
                    )

                # Get the full target_id if partial match was provided
                full_target_id = target_id
                for tab in available_tabs:
                    if target_id in tab.target_id or tab.target_id == target_id:
                        full_target_id = tab.target_id
                        break

                # Get tab info before closing
                tab_to_close = next(
                    (tab for tab in available_tabs if tab.target_id == full_target_id),
                    None,
                )

                # Use CloseTabEvent - following the pattern from user's example
                if self._is_linux_shared_cdp_mode():
                    async with _get_global_cdp_tab_lock():
                        close_event = CloseTabEvent(target_id=full_target_id)
                        event_dispatch = browser.event_bus.dispatch(close_event)
                        await event_dispatch
                        await event_dispatch.event_result(
                            raise_if_any=True, raise_if_none=False
                        )
                else:
                    close_event = CloseTabEvent(target_id=full_target_id)
                    event_dispatch = browser.event_bus.dispatch(close_event)
                    await event_dispatch
                    await event_dispatch.event_result(
                        raise_if_any=True, raise_if_none=False
                    )

                tab_url = tab_to_close.url if tab_to_close else "unknown"
                logger.info(f"Closed tab {target_id[-4:]} ({tab_url})")
                if self._is_linux_shared_cdp_mode() and self.session_target_id == full_target_id:
                    self.session_target_id = None

                # Get updated state
                updated_state = await browser.get_browser_state_summary()
                remaining_tabs = (
                    updated_state.tabs if hasattr(updated_state, "tabs") else []
                )

                return BrowserOpsResult(
                    output={
                        "message": f"Successfully closed tab {target_id}",
                        "closed_tab": {
                            "target_id": target_id,
                            "url": tab_to_close.url if tab_to_close else "unknown",
                            "title": tab_to_close.title if tab_to_close else "unknown",
                        },
                        "remaining_tabs": [
                            {
                                "target_id": tab.target_id,
                                "url": tab.url,
                                "title": tab.title,
                            }
                            for tab in remaining_tabs
                        ],
                        "remaining_tab_count": len(remaining_tabs),
                    }
                )

            except Exception as e:
                logger.error(f"Error closing tab: {e}")
                return BrowserOpsResult(error=str(e))

    async def cleanup(self):
        """Clean up browser resources."""
        async with self.lock:
            linux_shared_cdp_mode = self._is_linux_shared_cdp_mode()
            if self.browser is not None:
                try:
                    if linux_shared_cdp_mode:
                        if self.session_target_id:
                            try:
                                async with _get_global_cdp_tab_lock():
                                    cdp_session = await self.browser.get_or_create_cdp_session()
                                    cdp_client = cdp_session.cdp_client
                                    await cdp_client.send_raw(
                                        "Target.closeTarget",
                                        {"targetId": self.session_target_id},
                                    )
                                logger.info(
                                    f"Session {self.session_id}: closed owned tab {self.session_target_id[-6:]}"
                                )
                            except Exception as e:
                                logger.warning(
                                    f"Session {self.session_id}: failed to close owned tab: {e}"
                                )
                        # Do not stop shared persistent Chromium in Linux CDP mode.
                        logger.info(
                            "Linux shared-CDP mode: keeping persistent Chromium process running"
                        )
                    else:
                        await self.browser.stop()
                        logger.info("Browser session stopped successfully")
                except Exception as e:
                    logger.warning(f"Error stopping browser session: {e}")
                self.browser = None
                self.session_target_id = None

            # Clean up active downloads tracking
            self.active_downloads.clear()

            # Profile is persistent - do NOT delete
            # The profile directory contains saved passwords, cookies, extensions, etc.
            # that should be reused across browser launches
            logger.info("Browser profile persists for future sessions")

    def __del__(self):
        """Ensure cleanup when object is destroyed."""
        if self.browser is not None:
            try:
                asyncio.run(self.cleanup())
            except RuntimeError:
                loop = asyncio.new_event_loop()
                loop.run_until_complete(self.cleanup())
                loop.close()

    async def get_download_progress(self, download_id: str) -> BrowserOpsResult:
        """Get detailed progress information for a download."""
        try:
            browser = await self._ensure_browser()

            # Check active downloads from watchdog first
            if browser._downloads_watchdog and hasattr(
                browser._downloads_watchdog, "_active_downloads"
            ):
                active_downloads = browser._downloads_watchdog._active_downloads
                if download_id in active_downloads:
                    download_obj = active_downloads[download_id]
                    return BrowserOpsResult(
                        output={
                            "id": download_id,
                            "status": "in_progress",
                            "progress_percent": "unknown",
                            "url": getattr(download_obj, "url", "unknown"),
                            "suggested_filename": getattr(
                                download_obj, "suggested_filename", "unknown"
                            ),
                            "automatic": True,
                        }
                    )

            # Check completed downloads
            downloads = getattr(browser, "downloaded_files", [])

            # Parse download_id to get index for completed downloads
            if download_id.startswith("session_download_"):
                try:
                    index = int(download_id.replace("session_download_", ""))
                    if 0 <= index < len(downloads):
                        download_path = downloads[index]
                        file_path = Path(download_path)

                        progress_info = {
                            "id": download_id,
                            "path": str(download_path),
                            "status": "completed",
                            "progress_percent": 100,
                            "automatic": True,
                            "file_name": file_path.name if download_path else "unknown",
                            "file_size": file_path.stat().st_size
                            if file_path.exists()
                            else 0,
                            "file_exists": file_path.exists(),
                        }
                        return BrowserOpsResult(output=progress_info)
                    else:
                        return BrowserOpsResult(
                            error=f"Download {download_id} not found", status_code=404
                        )
                except ValueError:
                    return BrowserOpsResult(
                        error=f"Invalid download ID format: {download_id}"
                    )

            # Check legacy active_downloads for backward compatibility
            if download_id in self.active_downloads:
                download_info = self.active_downloads[download_id]

                if download_info["status"] in ["started", "in_progress"]:
                    # Calculate time elapsed
                    elapsed_time = (
                        asyncio.get_event_loop().time() - download_info["started_at"]
                    )
                    progress_info = {
                        "download_id": download_id,
                        "status": download_info["status"],
                        "elapsed_time_seconds": round(elapsed_time, 2),
                        "started_at": download_info["started_at"],
                        "element_info": download_info.get("element_info", {}),
                    }
                elif download_info["status"] == "completed":
                    total_time = (
                        download_info["completed_at"] - download_info["started_at"]
                    )
                    progress_info = {
                        "download_id": download_id,
                        "status": "completed",
                        "total_time_seconds": round(total_time, 2),
                        "file_path": download_info["path"],
                        "completed_at": download_info["completed_at"],
                    }
                elif download_info["status"] == "failed":
                    total_time = (
                        download_info["failed_at"] - download_info["started_at"]
                    )
                    progress_info = {
                        "download_id": download_id,
                        "status": "failed",
                        "total_time_seconds": round(total_time, 2),
                        "error": download_info["error"],
                        "failed_at": download_info["failed_at"],
                    }
                else:
                    progress_info = download_info

                return BrowserOpsResult(output=progress_info)

            return BrowserOpsResult(error=f"Download ID {download_id} not found", status_code=404)
        except Exception as e:
            logger.error(f"Error getting download progress: {e}")
            return BrowserOpsResult(error=str(e))
