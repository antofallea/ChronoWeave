from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path

from chronoweave.mcp_server import ChronoWeaveMCPServer, hash_text_embedding


class ChronoWeaveMCPServerTests(unittest.TestCase):
    def test_hash_text_embedding_is_deterministic_and_unit_norm(self) -> None:
        v1 = hash_text_embedding("API rate limit is 600 requests per minute", dimension=128)
        v2 = hash_text_embedding("API rate limit is 600 requests per minute", dimension=128)
        self.assertEqual(v1, v2)
        self.assertEqual(len(v1), 128)
        norm = sum(x * x for x in v1) ** 0.5
        self.assertAlmostEqual(norm, 1.0, places=6)

    def test_mcp_protocol_handshake_and_tools_list(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            server = ChronoWeaveMCPServer(storage_path=tmp, dimension=64)
            init_resp = server.handle_message(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {"protocolVersion": "2024-11-05"},
                }
            )
            assert init_resp is not None
            self.assertEqual(init_resp["result"]["serverInfo"]["name"], "chronoweave-mcp")
            self.assertIn("tools", init_resp["result"]["capabilities"])

            # Notification must return None
            self.assertIsNone(
                server.handle_message({"jsonrpc": "2.0", "method": "notifications/initialized"})
            )

            list_resp = server.handle_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
            assert list_resp is not None
            tool_names = {t["name"] for t in list_resp["result"]["tools"]}
            self.assertEqual(tool_names, {"remember", "recall", "corroborate", "inspect", "checkpoint"})

    def test_remember_corroborate_recall_and_persistence_across_restart(self) -> None:
        now = 1_750_000_000.0
        with tempfile.TemporaryDirectory() as tmp:
            server = ChronoWeaveMCPServer(storage_path=tmp, dimension=128, half_life_days=7.0)

            # 1. Stale contradicted claim syndicated across 3 mirrors in the same source_group
            for mirror in ("mirror-1", "mirror-2", "mirror-3"):
                server.call_tool(
                    "remember",
                    {
                        "key": "claim:stale",
                        "text": "Production API rate limit is 100 requests per minute",
                        "timestamp": now - 60 * 86400,
                        "source_id": mirror,
                        "source_group": "syndicated-blogs",
                        "source_weight": 0.8,
                        "support": 1.0,
                        "contradiction": 2.0,
                    },
                )

            # 2. Fresh claim corroborated by two independent source groups
            server.call_tool(
                "remember",
                {
                    "key": "claim:fresh",
                    "text": "Production API rate limit updated to 600 requests per minute",
                    "timestamp": now - 3600,
                    "source_id": "changelog",
                    "source_group": "vendor-docs",
                    "support": 2.0,
                },
            )
            corrob = server.call_tool(
                "corroborate",
                {
                    "key": "claim:fresh",
                    "source_id": "release-notes",
                    "source_group": "github-releases",
                    "support": 1.5,
                    "timestamp": now - 1800,
                },
            )
            self.assertEqual(corrob["status"], "corroborated")
            self.assertEqual(corrob["sources_count"], 2)

            ckpt = server.call_tool("checkpoint", {})
            self.assertTrue(Path(ckpt["snapshot_path"]).exists())

            # Restart server from the same storage_path to verify WAL/snapshot recovery
            recovered = ChronoWeaveMCPServer(storage_path=tmp, dimension=128, half_life_days=7.0)
            result = recovered.call_tool(
                "recall",
                {"query": "What is the production API rate limit?", "now": now, "k": 2},
            )
            self.assertEqual(len(result["hits"]), 2)
            self.assertEqual(result["hits"][0]["key"], "claim:fresh")
            self.assertGreater(result["hits"][0]["score"], result["hits"][1]["score"])

            inspected = recovered.call_tool("inspect", {"key": "claim:stale"})
            self.assertTrue(inspected["found"])
            self.assertEqual(len(inspected["sources"]), 3)
            # Capped to strongest single source in 'syndicated-blogs' (1.0 * 0.8 = 0.8)
            self.assertAlmostEqual(inspected["support"], 0.8, places=4)

    def test_stdio_loop_handles_calls_and_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            server = ChronoWeaveMCPServer(storage_path=tmp, dimension=64)
            requests = "\n".join(
                [
                    json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"}),
                    json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": 2,
                            "method": "tools/call",
                            "params": {
                                "name": "remember",
                                "arguments": {"key": "k1", "text": "hello world"},
                            },
                        }
                    ),
                    json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": 3,
                            "method": "tools/call",
                            "params": {"name": "unknown_tool", "arguments": {}},
                        }
                    ),
                ]
            ) + "\n"

            out = io.StringIO()
            server.serve_stdio(stdin=io.StringIO(requests), stdout=out)
            lines = [json.loads(line) for line in out.getvalue().strip().splitlines()]
            self.assertEqual(len(lines), 3)
            self.assertEqual(lines[0]["result"], {})
            self.assertFalse(lines[1]["result"]["isError"])
            self.assertTrue(lines[2]["result"]["isError"])


if __name__ == "__main__":
    unittest.main()
