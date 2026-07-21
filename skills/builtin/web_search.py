"""
skills/builtin/web_search.py – Web Search Skill
=================================================
Live-internet access for FRIDAY.  Performs a web search via DuckDuckGo and
returns clean, LLM-friendly text snippets injected into the conversation
context.  This is what gives the assistant "current info" without needing
a newer model — same pattern ChatGPT/Gemini use internally.

Design notes
------------
- Zero dependencies beyond ``httpx`` (already in ``pyproject.toml``).
- No API key required; uses the public DuckDuckGo HTML endpoint.
- Network calls run in a worker thread via ``anyio.to_thread`` so the
  asyncio event loop is never blocked.
- Returns a single formatted string the LLM can ingest directly.

Team: Skills Team
Phase: 3 (Implementation)
"""

from __future__ import annotations

import re
from typing import Any

import anyio
import httpx

from skills.base import Skill


class WebSearchSkill(Skill):
    """
    Search the live web for current information.

    Parameters accepted (matches ``Planner.SKILL_SCHEMAS["web_search"]``):
        - ``query``        (str) : The search query.
        - ``num_results``  (int) : Optional, default 5. Max 10 enforced.
    """

    name = "web_search"
    description = "Search the live web for current/real-time information."
    version = "0.1.0"
    enabled = True

    _ENDPOINT = "https://lite.duckduckgo.com/lite/"
    _HEADERS = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0 Safari/537.36"
        ),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    }
    _MAX_RESULTS = 10
    _DEFAULT_RESULTS = 5
    _TIMEOUT_S = 8.0

    def validate_parameters(self, parameters: dict[str, Any]) -> bool:
        query = parameters.get("query")
        if query is None:
            raise ValueError("WebSearchSkill requires a 'query' parameter")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("WebSearchSkill 'query' must be a non-empty string")
        num = parameters.get("num_results", self._DEFAULT_RESULTS)
        if not isinstance(num, int) or num < 1:
            raise ValueError("WebSearchSkill 'num_results' must be a positive int")
        return True

    async def execute(self, parameters: dict[str, Any]) -> str:
        query: str = parameters["query"].strip()
        num_results = min(
            int(parameters.get("num_results", self._DEFAULT_RESULTS)),
            self._MAX_RESULTS,
        )

        html = await self._fetch(query)
        results = self._parse(html, num_results)

        if not results:
            return f"No web results found for: {query!r}"

        lines = [f"Web search results for '{query}' ({len(results)} results):"]
        for i, r in enumerate(results, 1):
            lines.append(
                f"\n[{i}] {r['title']}\n"
                f"    {r['snippet']}\n"
                f"    Source: {r['url']}"
            )
        lines.append(
            "\nThese results are real-time from the public web. "
            "Cite sources when relevant; avoid claiming knowledge older than the results."
        )
        return "\n".join(lines)

    async def _fetch(self, query: str) -> str:
        """POST to DuckDuckGo Lite and return raw HTML (runs in worker thread)."""
        data = {"q": query, "kl": "us-en"}

        def _do_request() -> str:
            with httpx.Client(
                headers=self._HEADERS,
                timeout=self._TIMEOUT_S,
                follow_redirects=True,
            ) as client:
                resp = client.post(self._ENDPOINT, data=data)
                resp.raise_for_status()
                return resp.text

        return await anyio.to_thread.run_sync(_do_request)

    def _parse(self, html: str, limit: int) -> list[dict[str, str]]:
        """
        DuckDuckGo Lite returns a simple table layout.  Each result row has:
            - <a ... href="..." class='result-link'>Title</a>
            - a snippet in a subsequent <td class='result-snippet'>...</td>.

        Note: DDG Lite uses *single* quotes on the class attribute and emits
        the real URL directly in ``href`` (no redirect wrapper for organic
        results).  We tolerate both single/double quotes and either a direct
        URL or a ``//duckduckgo.com/l/?uddg=...`` redirect.
        """
        results: list[dict[str, str]] = []
        # Match the link first, then the next result-snippet that follows it.
        link_pattern = re.compile(
            r"<a[^>]*href=['\"]([^'\"]+)['\"][^>]*class=['\"]result-link['\"][^>]*>(.*?)</a>",
            re.DOTALL | re.IGNORECASE,
        )
        snippet_pattern = re.compile(
            r"<td[^>]*class=['\"]result-snippet['\"][^>]*>(.*?)</td>",
            re.DOTALL | re.IGNORECASE,
        )

        for m in link_pattern.finditer(html):
            if len(results) >= limit:
                break
            url = self._decode_ddg_redirect(m.group(1))
            title = re.sub("<[^>]+>", "", m.group(2)).strip()
            # Find the NEXT result-snippet after this link's position.
            tail = html[m.end():]
            snip_match = snippet_pattern.search(tail)
            snippet = ""
            if snip_match:
                snippet = re.sub("<[^>]+>", "", snip_match.group(1)).strip()
            if not title or not url:
                continue
            results.append(
                {"title": title, "snippet": snippet or "(no preview)", "url": url}
            )
        return results

    @staticmethod
    def _decode_ddg_redirect(href: str) -> str:
        """
        DuckDuckGo wraps external links as ``//duckduckgo.com/l/?uddg=<url>&rut=...``.
        Pull the original URL out of the ``uddg`` query param.
        """
        if href.startswith("//"):
            href = "https:" + href
        if "uddg=" in href:
            from urllib.parse import parse_qs, urlsplit

            qs = parse_qs(urlsplit(href).query)
            decoded = qs.get("uddg", [href])[0]
            return decoded
        return href
