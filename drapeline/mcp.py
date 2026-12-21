"""A minimal stdio MCP client for `fashioncraft-cli mcp`.

`fashioncraft-cli mcp` connects to an open FashionCraft window (or, with `--headless`, runs its
own CPU session). One JSON-RPC message per line, both ways.
"""
from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Result:
    """One tool call's answer: its text parts, its images, and whether FashionCraft refused it."""

    text: str = ""
    images: list[dict] = field(default_factory=list)
    is_error: bool = False

    def json(self) -> dict:
        """The text as JSON (many FashionCraft tools answer with a JSON object); {} if it isn't."""
        try:
            value = json.loads(self.text)
        except ValueError:
            return {}
        return value if isinstance(value, dict) else {}


class Client:
    def __init__(self, cli: Path, *, headless: bool = False, env: dict | None = None, stderr=None):
        args = [str(cli), "mcp"] + (["--headless"] if headless else [])
        self.proc = subprocess.Popen(
            args,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=stderr if stderr is not None else subprocess.DEVNULL,
            env={**os.environ, **(env or {})},
        )
        self._id = 0
        self._request("initialize", {
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": {"name": "drapeline", "version": "0.1.0"},
        })
        self._send({"jsonrpc": "2.0", "method": "notifications/initialized"})

    def _send(self, message: dict) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write((json.dumps(message) + "\n").encode())
        self.proc.stdin.flush()

    def _request(self, method: str, params: dict) -> dict:
        self._id += 1
        self._send({"jsonrpc": "2.0", "id": self._id, "method": method, "params": params})
        assert self.proc.stdout is not None
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise ConnectionError("fashioncraft-cli closed the connection")
            message = json.loads(line)
            if message.get("id") == self._id:
                return message

    def call(self, tool: str, **arguments) -> Result:
        """Call a FashionCraft tool. A JSON-RPC error or a refusal both come back as is_error."""
        message = self._request("tools/call", {"name": tool, "arguments": arguments})
        if "error" in message:
            return Result(text=json.dumps(message["error"]), is_error=True)
        result = message.get("result", {})
        content = result.get("content", [])
        return Result(
            text="\n".join(c.get("text", "") for c in content if c.get("type") == "text"),
            images=[c for c in content if c.get("type") == "image"],
            is_error=bool(result.get("isError")),
        )

    def close(self) -> None:
        try:
            if self.proc.stdin:
                self.proc.stdin.close()
            self.proc.wait(10)
        except Exception:
            self.proc.kill()
