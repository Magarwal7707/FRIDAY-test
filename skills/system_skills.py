"""
skills/system_skills.py – Deterministic Desktop Skills
======================================================
Defines basic skills for Phase 2 executor.

Team: Skills Team
Phase: 2 (Executor)
"""

from __future__ import annotations

import platform
import datetime
import os
import subprocess
from typing import Any

from intelligence.task import Task
from skills.base import Skill


import urllib.parse
import webbrowser

class ApplicationSkill(Skill):
    name = "ApplicationSkill"
    description = "Opens or closes desktop applications."
    version = "1.0.0"
    enabled = True

    # Application alias registry.
    # Maps spoken/typed names to a canonical, platform-agnostic application ID.
    # Add new aliases here as a single dictionary entry.
    APP_ALIASES = {
        # Browsers
        "chrome": "chrome",
        "google chrome": "chrome",
        "edge": "edge",
        "microsoft edge": "edge",
        "firefox": "firefox",
        "brave": "brave",

        # Editors / IDEs
        "code": "vscode",
        "vs code": "vscode",
        "visual studio code": "vscode",
        "vscode": "vscode",
        "pycharm": "pycharm",
        "android studio": "android_studio",

        # Windows Utilities
        "terminal": "terminal",
        "command prompt": "terminal",
        "cmd": "terminal",
        "powershell": "powershell",
        "file explorer": "explorer",
        "explorer": "explorer",
        "settings": "settings",
        "camera": "camera",
        "calculator": "calculator",
        "calc": "calculator",
        "paint": "paint",
        "notepad": "notepad",
        "task manager": "task_manager",

        # Communication
        "discord": "discord",
        "spotify": "spotify",
        "telegram": "telegram",
        "whatsapp": "whatsapp",
        "zoom": "zoom",

        # Office
        "word": "word",
        "excel": "excel",
        "powerpoint": "powerpoint",
    }

    # Canonical ID -> macOS application name.
    MACOS_APPS = {
        "chrome": "Google Chrome",
        "vscode": "Visual Studio Code",
        "terminal": "Terminal",
        "finder": "Finder",
        "safari": "Safari",
        "notes": "Notes",
        "calendar": "Calendar",
        "mail": "Mail",
        "messages": "Messages",
        "facetime": "FaceTime",
        "photos": "Photos",
        "music": "Music",
        "podcasts": "Podcasts",
        "spotify": "Spotify",
        "discord": "Discord",
        "slack": "Slack",
        "zoom": "zoom.us",
        "telegram": "Telegram",
        "whatsapp": "WhatsApp",
        "word": "Microsoft Word",
        "excel": "Microsoft Excel",
        "powerpoint": "Microsoft PowerPoint",
        "edge": "Microsoft Edge",
        "firefox": "Firefox",
        "brave": "Brave Browser",
        "figma": "Figma",
        "postman": "Postman",
        "docker": "Docker Desktop",
        "android studio": "Android Studio",
        "xcode": "Xcode",
        "pycharm": "PyCharm",
        "intellij": "IntelliJ IDEA",
    }

    # Canonical ID -> Windows executable / URI.
    WINDOWS_APPS = {

        "chrome": {
            "open": "chrome.exe",
            "close": "chrome.exe",
            "type": "exe",
        },

        "edge": {
            "open": "msedge.exe",
            "close": "msedge.exe",
            "type": "exe",
        },

        "firefox": {
            "open": "firefox.exe",
            "close": "firefox.exe",
            "type": "exe",
        },

        "brave": {
            "open": "brave.exe",
            "close": "brave.exe",
            "type": "exe",
        },

        "vscode": {
            "open": "Code.exe",
            "close": "Code.exe",
            "type": "exe",
        },

        "pycharm": {
           "open": "pycharm64.exe",
            "close": "pycharm64.exe",
            "type": "exe",
        },

        "android_studio": {
            "open": "studio64.exe",
            "close": "studio64.exe",
            "type": "exe",
        },

        "terminal": {
            "open": "cmd.exe",
            "close": "cmd.exe",
            "type": "exe",
        },

        "powershell": {
            "open": "powershell.exe",
            "close": "powershell.exe",
            "type": "exe",
        },

        "explorer": {
            "open": "explorer.exe",
            "close": "explorer.exe",
            "type": "exe",
        },

        "notepad": {
            "open": "notepad.exe",
            "close": "notepad.exe",
            "type": "exe",
        },

        "paint": {
            "open": "mspaint.exe",
            "close": "mspaint.exe",
            "type": "exe",
        },

        "calculator": {
            "open": "calc.exe",
            "close": "CalculatorApp.exe",
            "type": "exe",
        },

        "settings": {
            "open": "ms-settings:",
            "close": "SystemSettings.exe",
            "type": "uri",
        },

        "camera": {
            "open": "microsoft.windows.camera:",
            "close": "WindowsCamera.exe",
            "type": "uri",
        },

        "task_manager": {
            "open": "taskmgr.exe",
            "close": "Taskmgr.exe",
            "type": "exe",
        },

        "spotify": {
            "open": "Spotify.exe",
            "close": "Spotify.exe",
            "type": "exe",
        },

        "discord": {
            "open": "Discord.exe",
            "close": "Discord.exe",
            "type": "exe",
        },

        "telegram": {
            "open": "Telegram.exe",
            "close": "Telegram.exe",
            "type": "exe",
        },

        "whatsapp": {
            "open": "WhatsApp.exe",
            "close": "WhatsApp.exe",
            "type": "exe",
        },

        "zoom": {
            "open": "Zoom.exe",
            "close": "Zoom.exe",
            "type": "exe",
        },
    }

    def _normalize_name(self, name: str) -> str:
        """Normalize the spoken application name by lowering, trimming, and collapsing whitespace."""
        import re
        return re.sub(r'\s+', ' ', name.lower().strip())

    def _resolve_alias(self, normalized_name: str, original_name: str) -> str:
        """Resolve the normalized name to a canonical application ID.

        Falls back to the normalized original name if no alias is registered.
        """
        return self.APP_ALIASES.get(normalized_name, normalized_name)

    def _execute_windows(self, intent, canonical_id, display_name):

        app = self.WINDOWS_APPS.get(canonical_id)

        if app is None:
           return f'❌ Unknown application "{display_name}".'

        if intent == "open_application":

            try:

                if app["type"] == "uri":
                    os.startfile(app["open"])
                else:
                    subprocess.Popen(app["open"])

                return f"{display_name} opened successfully."

            except Exception as e:
                return f'❌ Failed to open "{display_name}". ({e})'

        elif intent == "close_application":

            try:

                subprocess.run(
                    ["taskkill", "/IM", app["close"], "/F"],
                    check=True,
                    capture_output=True,
                    text=True,
                )

                return f"{display_name} closed successfully."

            except subprocess.CalledProcessError:
                return f'❌ "{display_name}" is not running.'

            except Exception as e:
                return f'❌ Failed to close "{display_name}". ({e})'

        return f"❌ Unsupported intent: {intent}"

    def _execute_macos(self, intent: str, canonical_id: str, display_name: str) -> str:
        """Isolate macOS-specific logic for opening/closing applications."""
        # Resolve the canonical ID to a macOS application name, falling back
        # to the canonical ID itself if there is no explicit mapping.
        resolved_name = self.MACOS_APPS.get(canonical_id, canonical_id)

        if intent == "open_application":
            try:
                subprocess.run(
                    ["open", "-a", resolved_name],
                    check=True,
                    capture_output=True,
                    text=True
                )
                return f"{display_name} opened successfully."
            except subprocess.CalledProcessError:
                return f"❌ I couldn't find an application named \"{display_name}\"."
            except Exception:
                return f"❌ Failed to open application \"{display_name}\"."
                
        elif intent == "close_application":
            try:
                subprocess.run(
                    ["pkill", "-i", resolved_name],
                    check=True,
                    capture_output=True,
                    text=True
                )
                return f"{display_name} closed successfully."
            except subprocess.CalledProcessError:
                return f"❌ Application \"{display_name}\" is not currently running."
            except Exception:
                return f"❌ Failed to close application \"{display_name}\"."
                
        return f"❌ Unsupported intent: {intent}"

    async def execute(self, task: Task) -> str:
        app_name = task.parameters.get("application")
        if not app_name:
            return "❌ Missing 'application' parameter."
            
        normalized = self._normalize_name(app_name)
        canonical_id = self._resolve_alias(normalized, app_name)
        display_name = app_name.strip()
        
        # Dispatch to platform-specific execution
        system = platform.system()

        if system == "Windows":
            return self._execute_windows(task.intent, canonical_id, display_name)

        elif system == "Darwin":
            return self._execute_macos(task.intent, canonical_id, display_name)

        else:
            return f"❌ Unsupported operating system: {system}"

class BrowserSkill(Skill):
    name = "BrowserSkill"
    description = "Opens websites in the default browser."
    version = "1.0.0"
    enabled = True

    async def execute(self, task: Task) -> str:
        url = task.parameters.get("website")

        if not url:
            query = task.parameters.get("search_query")

            if not query:
                raise ValueError(
                    "Missing 'website' or 'search_query' parameter."
                )

            url = (
                "https://www.google.com/search?q="
                f"{urllib.parse.quote(query)}"
            )

        else:
            if not (
                url.startswith("http://")
                or url.startswith("https://")
            ):
                url = f"https://{url}"

        success = webbrowser.open(url)

        if success:
            return "Website opened successfully."
        else:
            return "❌ Failed to open the website."
        

class ClockSkill(Skill):
    name = "ClockSkill"
    description = "Returns the current time or date."
    version = "1.0.0"
    enabled = True

    async def execute(self, task: Task) -> str:
        now = datetime.datetime.now()
        if task.intent == "time":
            return f"The current time is {now.strftime('%I:%M %p')}."
        elif task.intent == "date":
            return f"Today's date is {now.strftime('%B %d, %Y')}."
        raise ValueError(f"Unsupported intent: {task.intent}")

class MathSkill(Skill):
    name = "MathSkill"
    description = "Evaluates basic mathematical expressions."
    version = "1.0.0"
    enabled = True

    async def execute(self, task: Task) -> str:
        expr = task.parameters.get("expression", "")
        if not expr:
            raise ValueError("Missing 'expression' parameter.")
        
        try:
            result = eval(expr, {"__builtins__": None}, {})
            return f"The result is {result}."
        except Exception:
            raise ValueError(f"Could not calculate expression: {expr}")

class WeatherSkill(Skill):
    name = "WeatherSkill"
    description = "Stub for weather retrieval."
    version = "1.0.0"
    enabled = True

    async def execute(self, task: Task) -> str:
        return "Weather retrieval is not yet implemented (Stub)."

class ScreenshotSkill(Skill):
    name = "ScreenshotSkill"
    description = "Takes a screenshot."
    version = "1.0.0"
    enabled = True

    async def execute(self, task: Task) -> str:
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d_at_%H.%M.%S")
        desktop = os.path.expanduser("~/Desktop")
        filepath = os.path.join(desktop, f"Screenshot_{timestamp}.png")
        subprocess.run(["screencapture", filepath], check=True)
        return "Screenshot saved."

class FolderSkill(Skill):
    name = "FolderSkill"
    description = "Opens a local folder/directory."
    version = "1.0.0"
    enabled = True

    async def execute(self, task: Task) -> str:
        folder_name = task.parameters.get("file_name", "Desktop")
        path = os.path.expanduser(f"~/{folder_name.capitalize()}")
        if not os.path.exists(path):
            path = os.path.expanduser("~/Desktop")
            
        subprocess.run(["open", path], check=True)
        return "Folder opened successfully."

class VolumeSkill(Skill):
    name = "VolumeSkill"
    description = "Adjusts system volume."
    version = "1.0.0"
    enabled = True

    async def execute(self, task: Task) -> str:
        subprocess.run(["osascript", "-e", "set volume output volume (output volume of (get volume settings) + 10)"], check=True)
        return "Volume increased."
    
class DefaultSkill(Skill):
    name = "DefaultSkill"
    description = "Default fallback skill."
    version = "1.0.0"
    enabled = True

    async def execute(self, task: Task) -> str:
        return f"No execution logic implemented for {task.intent}."