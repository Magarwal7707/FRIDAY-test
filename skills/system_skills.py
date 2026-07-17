"""
skills/system_skills.py – Deterministic Desktop Skills
======================================================
Defines basic skills for Phase 2 executor.

Team: Skills Team
Phase: 2 (Executor)
"""

from __future__ import annotations

import datetime
import os
import subprocess
from typing import Any

from intelligence.task import Task
from skills.base import Skill

class ApplicationSkill(Skill):
    name = "ApplicationSkill"
    description = "Opens or closes desktop applications."
    version = "1.0.0"
    enabled = True

    # Application alias registry.
    # Add new aliases here as a single dictionary entry.
    APP_ALIASES = {
        "chrome": "Google Chrome",
        "google chrome": "Google Chrome",
        "code": "Visual Studio Code",
        "vs code": "Visual Studio Code",
        "visual studio": "Visual Studio Code",
        "visual studio code": "Visual Studio Code",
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

    def _normalize_name(self, name: str) -> str:
        """Normalize the spoken application name by lowering, trimming, and collapsing whitespace."""
        import re
        return re.sub(r'\s+', ' ', name.lower().strip())

    def _resolve_alias(self, normalized_name: str, original_name: str) -> str:
        """Resolve aliases, falling back to the provided name if not found."""
        return self.APP_ALIASES.get(normalized_name, original_name.strip())

    def _execute_macos(self, intent: str, resolved_name: str) -> str:
        """Isolate macOS-specific logic for opening/closing applications."""
        if intent == "open_application":
            try:
                subprocess.run(
                    ["open", "-a", resolved_name],
                    check=True,
                    capture_output=True,
                    text=True
                )
                return f"{resolved_name} opened successfully."
            except subprocess.CalledProcessError:
                return f"❌ I couldn't find an application named \"{resolved_name}\"."
            except Exception:
                return f"❌ Failed to open application \"{resolved_name}\"."
                
        elif intent == "close_application":
            try:
                subprocess.run(
                    ["pkill", "-i", resolved_name],
                    check=True,
                    capture_output=True,
                    text=True
                )
                return f"{resolved_name} closed successfully."
            except subprocess.CalledProcessError:
                return f"❌ Application \"{resolved_name}\" is not currently running."
            except Exception:
                return f"❌ Failed to close application \"{resolved_name}\"."
                
        return f"❌ Unsupported intent: {intent}"

    async def execute(self, task: Task) -> str:
        app_name = task.parameters.get("application")
        if not app_name:
            return "❌ Missing 'application' parameter."
            
        normalized = self._normalize_name(app_name)
        resolved = self._resolve_alias(normalized, app_name)
        
        # Dispatch to platform-specific execution
        return self._execute_macos(task.intent, resolved)

class BrowserSkill(Skill):
    name = "BrowserSkill"
    description = "Opens websites in the default browser."
    version = "1.0.0"
    enabled = True

    async def execute(self, task: Task) -> str:
        url = task.parameters.get("website")
        if not url:
            query = task.parameters.get("search_query")
            if query:
                import urllib.parse
                url = f"https://www.google.com/search?q={urllib.parse.quote(query)}"
            else:
                raise ValueError("Missing 'website' or 'search_query' parameter.")
        else:
            if not url.startswith("http"):
                url = f"https://{url}"
                
        subprocess.run(["open", url], check=True)
        return "Website opened successfully."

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
