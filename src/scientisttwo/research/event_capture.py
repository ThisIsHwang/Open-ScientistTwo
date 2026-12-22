"""Bound the event log independently of the staged output and tool payloads."""

import json
import os

from ..backends import strict_json_loads
from ..process import BoundedOutputCapture


class ToolEventCapture(BoundedOutputCapture):
    """Drain the full stream, preserving one audit event per original record.

    Tool arguments and results have already reached the CLI. They need not be
    copied into the observer spool. Never elide a tool name, server, status,
    malformed record, error, usage report or final agent message.
    """

    COMPACT_LIMIT = 14 * 1024**2
    RECORD_LIMIT = 16 * 1024**2

    def __init__(self, limit):
        super().__init__(max(limit, self.COMPACT_LIMIT))
        self._raw_bytes = 0
        self.records = 0
        self.usage = None
        self.clean = True
        self.workspace_calls = 0

    @property
    def raw_bytes(self):
        return self._raw_bytes

    def project(self, record):
        from .paper_tools import admitted

        self.records += 1
        if self.usage is not None:
            self.clean = False  # Nothing may follow the sole terminal event.
        try:
            event = strict_json_loads(record.decode("utf-8"))
        except ValueError:
            self.clean = False
            return record
        kind = event.get("type") if isinstance(event, dict) else None
        if kind == "turn.completed":
            usage = event.get("usage")
            names = ("input_tokens", "output_tokens")
            if isinstance(usage, dict) and all(type(usage.get(k)) is int and usage[k] >= 0 for k in names):
                self.usage = {k: usage[k] for k in names}
            else:
                self.clean = False
            return record
        if kind not in ("item.started", "item.updated", "item.completed"):
            if kind not in ("thread.started", "turn.started") or "item" in event:
                self.clean = False
            return record
        item = event.get("item")
        if not isinstance(item, dict) or item.get("type") != "mcp_tool_call":
            if not isinstance(item, dict) or item.get("type") not in ("agent_message", "reasoning", "todo_list"):
                self.clean = False
            return record
        if not admitted(item):
            self.clean = False  # Never retry execution or an unrecognized tool.
        elif kind == "item.completed":
            self.workspace_calls += 1
        # Same allowlist as safe_events. It still validates each record.
        keep = {k: item[k] for k in ("type", "server", "tool", "status") if k in item}
        return json.dumps({"type": kind, "item": keep}, separators=(",", ":")).encode()

    def overflow(self):
        if (self.error or self.total <= self.limit or not self.clean or not self.workspace_calls
                or not self.usage or not sum(self.usage.values())):
            return None
        return {"records": self.records, "workspace_calls": self.workspace_calls,
                "usage": self.usage, "projected_bytes": self.total, "limit": self.limit}

    def drain(self, pipe):
        pending = bytearray()
        oversized = False
        try:
            while block := os.read(pipe.fileno(), 64 * 1024):
                self._raw_bytes += len(block)
                parts = block.split(b"\n")
                for index, part in enumerate(parts):
                    if not oversized and len(pending) + len(part) <= self.RECORD_LIMIT:
                        pending.extend(part)
                    else:
                        # Preserve the oversize record verbatim. The bounded
                        # spool flags truncation and no fragment can be used.
                        if not oversized:
                            self.clean = False
                            self.append(pending)
                            pending.clear()
                        oversized = True
                        self.append(part)
                    if index < len(parts) - 1:
                        if not oversized:
                            self.append(self.project(pending))
                            pending.clear()
                        self.append(b"\n")
                        oversized = False
            if pending:
                self.append(self.project(pending))
        except (OSError, ValueError, TypeError, RecursionError) as error:
            self.error = type(error).__name__
