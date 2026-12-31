import os
import json
import asyncio
import logging
from pathlib import Path
from typing import Dict, Any

logger = logging.getLogger("ObsidianMCP")

class ObsidianVaultMCP:
    """Read-only Model Context Protocol (MCP) Server for JuniorCoach-Vault context ingestion."""

    def __init__(self, vault_path: str, create_if_missing: bool = False):
        self.vault_path = Path(vault_path)
        self.read_only = True
        if not self.vault_path.exists():
            if create_if_missing:
                logger.warning("Vault path %s does not exist. Creating local sandbox vault.", self.vault_path)
                self.vault_path.mkdir(parents=True, exist_ok=True)
            else:
                logger.info("Vault path %s absent; operating read-only with empty index.", self.vault_path)

    def _scan_vault(self) -> Dict[str, str]:
        """Maps all markdown files in the vault (read-only)."""
        if not self.vault_path.exists():
            return {}
        root_resolved = self.vault_path.resolve()
        index = {}
        for root, _, files in os.walk(root_resolved):
            for file in files:
                if file.endswith(".md"):
                    full_path = (Path(root) / file).resolve()
                    try:
                        rel = str(full_path.relative_to(root_resolved))
                    except ValueError:
                        continue
                    index[rel] = str(full_path)
        return index

    def list_tool_schemas(self):
        return [
            {
                "name": "read_vault_note",
                "description": "Reads a specific markdown note from the JuniorCoach Obsidian Vault (read-only).",
                "annotations": {"readOnlyHint": True},
                "inputSchema": {
                    "type": "object",
                    "properties": {"note_name": {"type": "string", "description": "The exact name of the .md file."}},
                    "required": ["note_name"],
                },
            },
            {
                "name": "search_vault",
                "description": "Returns a list of all available notes in the vault (read-only).",
                "annotations": {"readOnlyHint": True},
                "inputSchema": {"type": "object", "properties": {}},
            },
        ]

    async def handle_request(self, payload: Dict[str, Any]) -> str:
        """Processes JSON-RPC 2.0 MCP requests (read-only)."""
        method = payload.get("method")
        params = payload.get("params") or {}
        req_id = payload.get("id")

        if method == "initialize":
            return json.dumps({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": "bitnet-mlx-obsidian-vault", "version": "1.2.0", "readOnly": True},
                },
            })

        if method in ("notifications/initialized", "initialized"):
            return ""

        if method == "ping":
            return json.dumps({"jsonrpc": "2.0", "id": req_id, "result": {"status": "ok", "read_only": True}})

        if method in ("list_tools", "tools/list"):
            return json.dumps({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"tools": self.list_tool_schemas()},
            })

        if method in ("call_tool", "tools/call"):
            tool_name = params.get("name")
            args = params.get("arguments") or {}

            if tool_name == "search_vault":
                files = sorted(self._scan_vault().keys())
                content = "\n".join(files) if files else "Vault is empty."
                return json.dumps({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"content": [{"type": "text", "text": content}]},
                })

            if tool_name == "read_vault_note":
                note_name = str(args.get("note_name", ""))
                index = self._scan_vault()
                if note_name in index:
                    with open(index[note_name], "r", encoding="utf-8") as f:
                        text = f.read()
                    return json.dumps({
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {"content": [{"type": "text", "text": text}]},
                    })
                return json.dumps({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": "Note not found"},
                })

            return json.dumps({
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": "Unknown tool"},
            })

        return json.dumps({"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": "Method not found"}})

    async def run_stdio(self):
        """Standard IO event loop for Google Antigravity and MCP stdio client integration."""
        logger.info("Obsidian MCP Server listening on STDIO...")
        import sys
        loop = asyncio.get_running_loop()
        while True:
            line = await loop.run_in_executor(None, sys.stdin.readline)
            if not line:
                break
            try:
                payload = json.loads(line.strip())
                response = await self.handle_request(payload)
                if response:
                    sys.stdout.write(response + "\n")
                    sys.stdout.flush()
            except json.JSONDecodeError:
                continue
