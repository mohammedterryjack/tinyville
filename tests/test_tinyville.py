"""Unit and multi-day simulation tests for Tinyville."""
import json
import os
import threading
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

from app.embeddings import LocalEmbedder
from app.llm import LocalLLMClient, parse_json_robust
from app.maze import Maze
from app.memory import MemoryStream, score_importance
from app.server import TinyvilleHandler
from app.simulation import TinyvilleSimulation

DATA_DIR = Path(__file__).resolve().parent.parent / "app" / "data"


class TestMazeAndMemory(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.maze = Maze(DATA_DIR / "maze")

    def test_maze_dimensions_and_sectors(self):
        self.assertEqual(self.maze.width, 140)
        self.assertEqual(self.maze.height, 100)
        self.assertIn("Hobbs Cafe", self.maze.all_sectors)
        self.assertIn("Johnson Park", self.maze.all_sectors)

    def test_astar_pathfinding(self):
        start = self.maze.pick_tile("Hobbs Cafe")
        goal = self.maze.pick_tile("Johnson Park")
        path = self.maze.find_path(start, goal)
        self.assertGreater(len(path), 5)
        self.assertEqual(path[0], start)
        self.assertEqual(path[-1], goal)
        for x, y in path:
            self.assertTrue(self.maze.is_walkable(x, y))

    def test_importance_heuristics(self):
        hi = score_importance("Isabella invited Maria to the Valentine's Day party at Hobbs Cafe at 5pm", "chat")
        lo = score_importance("sleeping in bed", "event")
        self.assertGreaterEqual(hi, 8)
        self.assertLessEqual(lo, 3)

    def test_memory_retrieval_and_embedder(self):
        emb = LocalEmbedder(os.environ.get("EMBED_MODEL_DIR", "/tmp/models/minilm"))
        ms = MemoryStream(emb)
        ms.add("Isabella is hosting a Valentine's Day party at Hobbs Cafe on Feb 14 at 5pm", "event", 0)
        ms.add("John brushed his teeth in the bathroom", "event", 5)
        ms.add("Sam Moore is thinking about running for mayor", "event", 10)
        top = ms.retrieve("Valentine's Day party at Hobbs Cafe", sim_min=20, top_k=1)
        self.assertEqual(len(top), 1)
        self.assertIn("Valentine", top[0].description)

    def test_json_parser_strips_think_and_fences(self):
        raw = "<think>reasoning here</think>```json\n{\"reply\": \"Hello!\"}\n```"
        parsed = parse_json_robust(raw)
        self.assertEqual(parsed, {"reply": "Hello!"})


class TestMultiDaySimulation(unittest.TestCase):
    def test_two_day_run_spreads_information_without_crash(self):
        llm = LocalLLMClient(enabled=False)
        emb = LocalEmbedder("/nonexistent-fallback")
        sim = TinyvilleSimulation(DATA_DIR, agent_count=12, llm_client=llm, embedder=emb, seed=7)

        initial_spread = {s["id"]: s["count"] for s in sim.spread_metrics()}
        self.assertEqual(initial_spread["valentines_party"], 1)

        # Simulate 36 hours (2160 sim-minutes: Day 1 06:00 -> Day 2 18:00)
        sim.step_sim(2160)

        snap = sim.snapshot()
        self.assertEqual(snap["day"], 2)
        final_spread = {s["id"]: s["count"] for s in snap["spread"]}
        self.assertGreater(final_spread["valentines_party"], initial_spread["valentines_party"])
        # Confirm at least 3 agents learned about the party and feed logged conversations
        self.assertGreaterEqual(final_spread["valentines_party"], 3)
        self.assertGreater(len(snap["feed"]), 5)

    def test_http_endpoints(self):
        llm = LocalLLMClient(enabled=False)
        emb = LocalEmbedder("/nonexistent-fallback")
        sim = TinyvilleSimulation(DATA_DIR, agent_count=8, llm_client=llm, embedder=emb, seed=3)
        TinyvilleHandler.sim = sim
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), TinyvilleHandler)
        port = httpd.server_address[1]
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
                h = json.loads(r.read().decode())
                self.assertEqual(h["status"], "ok")
                self.assertEqual(h["app"], "tinyville")
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/state", timeout=5) as r:
                st = json.loads(r.read().decode())
                self.assertEqual(st["agent_count"], 8)
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/agent/Isabella%20Rodriguez", timeout=5) as r:
                ag = json.loads(r.read().decode())
                self.assertEqual(ag["name"], "Isabella Rodriguez")
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/whisper",
                data=json.dumps({"agent": "Maria Lopez", "text": "A jazz band is playing at Johnson Park tonight!"}).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=5) as r:
                w = json.loads(r.read().decode())
                self.assertTrue(w["ok"])
        finally:
            httpd.shutdown()
            httpd.server_close()


if __name__ == "__main__":
    unittest.main()
